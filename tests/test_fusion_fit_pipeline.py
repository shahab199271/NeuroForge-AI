"""Smoke and provenance tests for Phase 4.7. Maintainer: Shahab Baloochi."""
import hashlib
import io
import json

import pytest
import torch

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_fit_cli import main
from neuroforge.fusion_fit_pipeline import fit_and_freeze
from neuroforge.fusion_freeze import verify_fusion_freeze
from neuroforge.fusion_verify_cli import verify_bundle


def sample(tmp_path):
    rows = []
    embeddings = {}
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(rows)
            rows.append({"utterance_id": str(i), "speaker_id": split,
                         "audio_path": f"{i}.wav", "emotion": emotion, "split": split,
                         "source_waveform_sha256": f"{i:064x}",
                         "standardized_waveform_sha256": f"{i + 10:064x}"})
            embeddings[str(i)] = (
                torch.tensor([float(i % 2), 0.1]),
                torch.tensor([0.0, 0.0, float(i % 2)]),
                torch.tensor([True, True]))
    manifest = {"schema_version": 1, "seed": 42, "labels": ["happy", "sad"],
                "records": rows}
    model_root = tmp_path / "model"
    model_root.mkdir()
    (model_root / "weights.bin").write_bytes(b"frozen-local-encoder")
    digest = hashlib.sha256(b"frozen-local-encoder").hexdigest()
    encoders = {"speech": {"family": "test-offline",
                           "artifacts": {"weights.bin": digest}}}
    return (manifest, {key: embeddings[key] for key in ("0", "1")},
            {key: embeddings[key] for key in ("2", "3")}, encoders,
            {"speech": model_root})


def test_fit_and_freeze_roundtrip_and_checkpoint(tmp_path):
    manifest, train, validation, encoders, roots = sample(tmp_path)
    old_precision = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    result = fit_and_freeze(
        manifest, train, validation, encoders=encoders, artifact_roots=roots,
        dependencies={"torch": str(torch.__version__)}, source_revision="a" * 40,
        epochs=2, batch_size=1, hidden=4, seed=42)
    assert torch.get_float32_matmul_precision() == old_precision
    assert torch.backends.cuda.matmul.allow_tf32 == old_matmul
    assert torch.backends.cudnn.allow_tf32 == old_cudnn
    assert result["fit"]["selected_epoch"] in (1, 2)
    assert result["fit"]["validation"]["scope"] == "validation-only fusion embeddings"
    assert result["record"]["checkpoint_sha256"] == hashlib.sha256(
        result["checkpoint"]).hexdigest()
    assert result["digest"] == canonical_digest(result["record"])
    checkpoint = torch.load(io.BytesIO(result["checkpoint"]), weights_only=True)
    assert checkpoint["architecture"] == result["config"]["architecture"]
    verify_fusion_freeze(
        result["record"], result["digest"], checkpoint=result["checkpoint"],
        manifest=manifest, validation=result["fit"]["validation"],
        config=result["config"], source_revision="a" * 40,
        dependencies=result["dependencies"])
    with pytest.raises(ValueError, match="evidence"):
        verify_fusion_freeze(
            result["record"], result["digest"], checkpoint=b"altered",
            manifest=manifest, validation=result["fit"]["validation"],
            config=result["config"], source_revision="a" * 40,
            dependencies=result["dependencies"])


def test_wrong_encoder_hash_is_rejected_before_training(tmp_path):
    manifest, train, validation, encoders, roots = sample(tmp_path)
    (roots["speech"] / "weights.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        fit_and_freeze(
            manifest, train, validation, encoders=encoders, artifact_roots=roots,
            dependencies={"torch": "test"}, source_revision="a" * 40)


def test_train_test_embedding_leak_is_rejected(tmp_path):
    manifest, train, validation, encoders, roots = sample(tmp_path)
    train["4"] = train["0"]
    with pytest.raises(ValueError, match="IDs"):
        fit_and_freeze(
            manifest, train, validation, encoders=encoders, artifact_roots=roots,
            dependencies={"torch": "test"}, source_revision="a" * 40)


def test_cli_creates_complete_evidence_without_overwrite(tmp_path):
    manifest, train, validation, encoders, roots = sample(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    encoder_path = tmp_path / "encoders.json"
    encoder_path.write_text(json.dumps(encoders), encoding="utf-8")
    train_path = tmp_path / "train.pt"
    validation_path = tmp_path / "validation.pt"
    torch.save(train, train_path)
    torch.save(validation, validation_path)
    output = tmp_path / "output"
    args = [
        "--manifest", str(manifest_path),
        "--train-embeddings", str(train_path),
        "--validation-embeddings", str(validation_path),
        "--encoders-json", str(encoder_path),
        "--artifact-root", f"speech={roots['speech']}",
        "--source-revision", "a" * 40, "--output-dir", str(output),
        "--epochs", "2", "--batch-size", "1", "--hidden", "4",
    ]
    main(args)
    assert (output / "checkpoint.pt").is_file()
    record = json.loads((output / "freeze.json").read_text())
    assert (output / "freeze.sha256").read_text().strip() == canonical_digest(record)
    assert json.loads((output / "validation.json").read_text())["samples"] == 2
    assert not (output / "test.json").exists()
    assert verify_bundle(output, source_revision="a" * 40,
                         artifact_roots=roots) == canonical_digest(record)
    with pytest.raises(ValueError, match="Source revision"):
        verify_bundle(output, source_revision="b" * 40,
                      artifact_roots=roots)
    with pytest.raises(ValueError, match="already exists"):
        main(args)
    (output / "checkpoint.pt").write_bytes(b"tampered-checkpoint")
    with pytest.raises(ValueError, match="Frozen evidence mismatch"):
        verify_bundle(output, source_revision="a" * 40,
                      artifact_roots=roots)
