"""End-to-end offline multimodal protocol regression. Maintainer: Shahab Baloochi."""
import json

import numpy as np
import pytest
import torch

from neuroforge.frozen_speech import SNAPSHOT_FILES, snapshot_digest
from neuroforge.frozen_text import FILES, inventory
from neuroforge.fusion_embedding_cli import main as extract
from neuroforge.fusion_fit_cli import main as fit
from neuroforge.fusion_heldout_cli import evaluate_heldout_bundle
from neuroforge.fusion_transcripts import transcript_digest


def test_multimodal_cli_freeze_and_holdout(monkeypatch, tmp_path):
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
        return str(path)

    records, transcripts = [], {}
    for split in ("train", "validation", "test"):
        entries = {}
        for label in ("happy", "sad"):
            i = len(records)
            records.append({
                "utterance_id": str(i), "speaker_id": split, "audio_path": f"{i}.wav",
                "emotion": label, "split": split,
                "source_waveform_sha256": f"{i:064x}",
                "standardized_waveform_sha256": f"{i + 10:064x}"})
            entries[str(i)] = "Neutral words" if i % 2 == 0 else None
        transcripts[split] = entries
        write(tmp_path / f"{split}.json", entries)
    manifest = write(tmp_path / "manifest.json", {
        "schema_version": 1, "seed": 42, "labels": ["happy", "sad"], "records": records})
    pins = {split: transcript_digest(entries) for split, entries in transcripts.items()}
    pins_path = write(tmp_path / "pins.json", pins)
    speech, text = tmp_path / "speech", tmp_path / "text"
    for root, filenames in ((speech, SNAPSHOT_FILES), (text, FILES)):
        root.mkdir()
        for filename in filenames:
            (root / filename).write_bytes(filename.encode())
    artifacts = write(tmp_path / "text-artifacts.json", inventory(text))
    visited = []

    class Speech:
        def __init__(self, path, device):
            self.family = "wavlm"
            self.fingerprint = snapshot_digest(path)

        def describe(self):
            return {"snapshot_sha256": self.fingerprint}

        def encode(self, samples):
            return {"last4": np.array([1.0, samples[0]])}

    class Text:
        def __init__(self, path, **kwargs):
            self.hidden_size = 3

        def encode(self, transcript):
            assert transcript == "Neutral words"
            return torch.tensor([1., 2., 3.])

    def audio(row, root):
        visited.append(row["utterance_id"])
        return np.full(512, float(int(row["utterance_id"]) % 2))

    for module in ("fusion_embedding_cli", "fusion_heldout_cli"):
        prefix = "neuroforge." + module
        monkeypatch.setattr(prefix + ".FrozenSpeechEncoder", Speech)
        monkeypatch.setattr(prefix + ".FrozenTextEncoder", Text)
        monkeypatch.setattr(prefix + ".load_prepared_audio", audio)
    output = tmp_path / "embeddings"
    evidence = tmp_path / "evidence"
    extract([
        "--manifest", manifest, "--dataset-root", str(tmp_path),
        "--encoder-dir", str(speech), "--text-encoder-dir", str(text),
        "--text-artifacts-json", artifacts, "--transcript-pins-json", pins_path,
        "--train-transcripts", str(tmp_path / "train.json"),
        "--validation-transcripts", str(tmp_path / "validation.json"),
        "--output-dir", str(output)])
    assert visited == ["0", "1", "2", "3"]
    assert not (output / "test.pt").exists()
    train = torch.load(output / "train.pt", weights_only=True)
    assert train["0"][2].tolist() == [True, True]
    assert train["1"][2].tolist() == [True, False]
    args = [
        "--manifest", manifest, "--train-embeddings", str(output / "train.pt"),
        "--validation-embeddings", str(output / "validation.pt"),
        "--encoders-json", str(output / "encoders.json"),
        "--artifact-root", f"speech={speech}", "--artifact-root", f"text={text}",
        "--source-revision", "a" * 40, "--output-dir", str(evidence),
        "--hidden", "4", "--epochs", "1", "--batch-size", "1",
        "--measure-performance"]
    with pytest.raises(ValueError, match="Independent transcript pins"):
        fit(args)
    fit(args + ["--transcript-pins-json", pins_path])
    assert json.loads((evidence / "config.json").read_text())["transcript_sha256"] == pins
    assert (evidence / "performance.json").exists()
    anchor = (evidence / "freeze.sha256").read_text().strip()
    options = dict(
        source_revision="a" * 40, encoder_dir=speech, dataset_root=tmp_path,
        text_encoder_dir=text, test_transcripts=tmp_path / "test.json",
        expected_freeze_sha256=anchor, measure_performance=True)
    visited.clear()
    report = evaluate_heldout_bundle(evidence, **options)
    assert visited == ["4", "5"]
    assert report["text_samples"] == 1
    assert report["scope"] == "held-out speech-text fusion-head evaluation"
    assert 0 <= report["macro_f1"] <= 1
    assert report["performance"]["mean_seconds_per_utterance"] >= 0
    visited.clear()
    write(tmp_path / "test.json", {"4": "changed", "5": None})
    with pytest.raises(ValueError, match="Transcript digest mismatch"):
        evaluate_heldout_bundle(evidence, **options)
    assert visited == []


def test_duplicate_transcript_id_rejected(tmp_path):
    from neuroforge.fusion_transcripts import load_pinned_transcripts

    path = tmp_path / "duplicate.json"
    path.write_text('{"same":"first","same":"second"}')
    with pytest.raises(ValueError, match="Duplicate transcript ID"):
        load_pinned_transcripts(path, {}, "train", {})
