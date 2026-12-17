# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Regression tests for frozen corpus orchestration."""
import pytest

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_corpus_eval import evaluate_frozen_corpus
from neuroforge.fusion_freeze import freeze_fusion



def manifest_fixture():
    rows = []
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(rows)
            rows.append(dict(utterance_id=str(i), speaker_id=split,
                             audio_path=f"{i}.wav", emotion=emotion, split=split,
                             source_waveform_sha256=f"{i:064x}",
                             standardized_waveform_sha256=f"{i + 10:064x}"))
    return dict(schema_version=1, seed=42, labels=["happy", "sad"], records=rows)


def test_changed_checkpoint_rejected_before_callbacks():
    evidence = dict(checkpoint=b"original", manifest=manifest_fixture(),
                    validation={"scope": "validation-only fusion embeddings", "samples": 2,
                                "accuracy": 0.5, "macro_f1": 0.5, "uar": 0.5},
                    config={"seed": 42, "representation": "speech-text embeddings",
                            "selection_rule": "validation macro_f1", "encoders": {"speech": {"artifacts": {"weights.bin": "a" * 64}}}},
                    source_revision="a" * 40, dependencies={"torch": "test"})
    record = freeze_fusion(**evidence)
    evidence["checkpoint"] = b"changed"

    def forbidden(*args):
        pytest.fail("Callback invoked before evidence verification")

    with pytest.raises(ValueError, match="Frozen evidence mismatch"):
        evaluate_frozen_corpus(record, canonical_digest(record),
                               evidence=evidence, load_model=forbidden,
                               extract_embeddings=forbidden)


def test_invalid_manifest_rejected_before_callbacks():
    evidence = dict(checkpoint=b"original", manifest=manifest_fixture(),
                    validation={"scope": "validation-only fusion embeddings", "samples": 2,
                                "accuracy": 0.5, "macro_f1": 0.5, "uar": 0.5},
                    config={"seed": 42, "representation": "speech-text embeddings",
                            "selection_rule": "validation macro_f1", "encoders": {"speech": {"artifacts": {"weights.bin": "a" * 64}}}},
                    source_revision="a" * 40, dependencies={"torch": "test"})
    record = freeze_fusion(**evidence)
    evidence["manifest"]["schema_version"] = 0

    def forbidden(*args):
        pytest.fail("Callback invoked before manifest verification")

    with pytest.raises(ValueError, match="Unsupported manifest schema"):
        evaluate_frozen_corpus(record, canonical_digest(record),
                               evidence=evidence, load_model=forbidden,
                               extract_embeddings=forbidden)


@pytest.mark.parametrize("valid", [False, True])
def test_artifact_gate_before_model_loading(tmp_path, monkeypatch, valid):
    import hashlib
    import neuroforge.fusion_corpus_eval as module

    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights" if valid else b"other").hexdigest()
    evidence = dict(checkpoint=b"original", manifest=manifest_fixture(),
                    validation={"scope": "validation-only fusion embeddings", "samples": 2,
                                "accuracy": 0.5, "macro_f1": 0.5, "uar": 0.5},
                    config={"seed": 42, "representation": "speech-text embeddings",
                            "selection_rule": "validation macro_f1", "encoders": {"speech": {"artifacts": {
                        "weights.bin": digest}}}},
                    source_revision="a" * 40, dependencies={"torch": "test"})
    record = freeze_fusion(**evidence)
    monkeypatch.setattr(module, "partition_rows", lambda *args: ())
    calls = []

    def load_model(checkpoint):
        calls.append("model")
        return object()

    class ExtractionReached(Exception):
        pass

    def extract(rows, encoders, verified, waveforms):
        assert waveforms == {}
        assert verified["speech"]["weights.bin"] == weights.resolve()
        calls.append("extract")
        raise ExtractionReached

    error = ExtractionReached if valid else ValueError
    with pytest.raises(error):
        evaluate_frozen_corpus(
            record, canonical_digest(record), evidence=evidence,
            load_model=load_model, extract_embeddings=extract,
            artifact_roots={"speech": tmp_path}, dataset_root=tmp_path)
    assert calls == (["model", "extract"] if valid else [])


def test_changed_audio_rejected_before_model_loading(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    import neuroforge.fusion_corpus_eval as module

    (tmp_path / "weights.bin").write_bytes(b"weights")
    manifest = manifest_fixture()
    row = manifest["records"][4]
    evidence = dict(checkpoint=b"original", manifest=manifest,
                    validation={"scope": "validation-only fusion embeddings", "samples": 2,
                                "accuracy": .5, "macro_f1": .5, "uar": .5},
                    config={"seed": 42, "representation": "speech-text embeddings",
                            "selection_rule": "validation macro_f1", "encoders": {"speech": {"artifacts": {
                        "weights.bin": hashlib.sha256(b"weights").hexdigest()}}}},
                    source_revision="a" * 40, dependencies={"torch": "test"})
    record = freeze_fusion(**evidence)
    monkeypatch.setattr(module, "partition_rows",
                        lambda *args: (SimpleNamespace(utterance_id=row["utterance_id"]),))

    def reject_audio(metadata, root):
        assert metadata == row
        assert root == tmp_path
        raise ValueError("Source waveform changed")

    def forbidden(*args):
        pytest.fail("Inference callback invoked before waveform verification")

    monkeypatch.setattr(module, "load_prepared_audio", reject_audio)
    with pytest.raises(ValueError, match="Source waveform changed"):
        evaluate_frozen_corpus(
            record, canonical_digest(record), evidence=evidence,
            load_model=forbidden, extract_embeddings=forbidden,
            artifact_roots={"speech": tmp_path}, dataset_root=tmp_path)
