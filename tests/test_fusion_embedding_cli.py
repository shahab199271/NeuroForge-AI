"""Offline corpus extraction tests. Maintainer: Shahab Baloochi."""
import hashlib
import json

import numpy as np
import pytest
import torch

from neuroforge.frozen_speech import SNAPSHOT_FILES
from neuroforge.fusion_embedding_cli import extract_development_embeddings, main


def _fixture(tmp_path):
    rows = []
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(rows)
            rows.append({"utterance_id": str(i), "speaker_id": split,
                         "audio_path": f"{i}.wav", "emotion": emotion, "split": split,
                         "source_waveform_sha256": f"{i:064x}",
                         "standardized_waveform_sha256": f"{i + 10:064x}"})
    manifest = {"schema_version": 1, "seed": 42, "labels": ["happy", "sad"],
                "records": rows}
    model = tmp_path / "model"
    model.mkdir()
    for name in SNAPSHOT_FILES:
        (model / name).write_bytes(name.encode())
    return manifest, model


def test_extraction_never_reads_test_and_records_encoder(monkeypatch, tmp_path):
    manifest, directory = _fixture(tmp_path)
    visited = []

    class Encoder:
        def __init__(self, path, device):
            assert path == directory
            self.family = "wavlm"
            self.fingerprint = "a" * 64

        def describe(self):
            return {"snapshot_sha256": self.fingerprint}

        def encode(self, samples):
            return {"last": np.array([1.0, 2.0]),
                    "last4": np.array([3.0, 4.0])}

    def load(row, root):
        assert root == tmp_path
        assert row["split"] != "test"
        visited.append(row["utterance_id"])
        return np.ones(512, dtype=np.float64)

    monkeypatch.setattr("neuroforge.fusion_embedding_cli.FrozenSpeechEncoder", Encoder)
    monkeypatch.setattr("neuroforge.fusion_embedding_cli.load_prepared_audio", load)
    mapped, inventory = extract_development_embeddings(
        manifest, tmp_path, directory)
    assert sorted(visited) == ["0", "1", "2", "3"]
    assert set(mapped) == {"train", "validation"}
    assert sorted(mapped["train"]) == ["0", "1"]
    speech, text, mask = mapped["train"]["0"]
    torch.testing.assert_close(speech, torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(text, torch.zeros(1))
    assert mask.tolist() == [True, False]
    for name in SNAPSHOT_FILES:
        assert inventory["speech"]["artifacts"][name] == hashlib.sha256(
            name.encode()).hexdigest()


def test_extractor_rejects_artifact_changed_during_encoding(monkeypatch, tmp_path):
    manifest, directory = _fixture(tmp_path)

    class ChangingEncoder:
        def __init__(self, path, device):
            self.family = "hubert"
            self.fingerprint = "a" * 64

        def describe(self):
            return {"snapshot_sha256": self.fingerprint}

        def encode(self, samples):
            (directory / "config.json").write_bytes(b"modified")
            return {"last": np.array([1.0]), "last4": np.array([1.0])}

    monkeypatch.setattr(
        "neuroforge.fusion_embedding_cli.FrozenSpeechEncoder", ChangingEncoder)
    monkeypatch.setattr(
        "neuroforge.fusion_embedding_cli.load_prepared_audio",
        lambda row, root: np.ones(512))
    with pytest.raises(ValueError, match="changed during extraction"):
        extract_development_embeddings(manifest, tmp_path, directory)


def test_cli_writes_train_and_validation_only(monkeypatch, tmp_path):
    manifest, directory = _fixture(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    mapped = {"train": {"0": (torch.zeros(2), torch.zeros(1),
                                torch.tensor([True, False]))},
              "validation": {"2": (torch.ones(2), torch.zeros(1),
                                     torch.tensor([True, False]))}}
    monkeypatch.setattr(
        "neuroforge.fusion_embedding_cli.extract_development_embeddings",
        lambda *args, **kwargs: (mapped, {"speech": {"artifacts": {}}}))
    out = tmp_path / "extracted"
    argv = ["--manifest", str(path), "--dataset-root", str(tmp_path),
            "--encoder-dir", str(directory), "--output-dir", str(out)]
    main(argv)
    assert (out / "train.pt").exists()
    assert (out / "validation.pt").exists()
    assert (out / "encoders.json").exists()
    assert not (out / "test.pt").exists()
    with pytest.raises(ValueError, match="already exists"):
        main(argv)
