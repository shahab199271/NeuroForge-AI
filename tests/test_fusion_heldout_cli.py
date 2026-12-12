"""Held-out gating regression tests. Maintainer: Shahab Baloochi."""
import hashlib
import json

import numpy as np
import pytest
import torch

from neuroforge.frozen_speech import SNAPSHOT_FILES, snapshot_digest
from neuroforge.fusion_fit_pipeline import fit_and_freeze
from neuroforge.fusion_heldout_cli import evaluate_heldout_bundle


def _bundle(tmp_path):
    records, embeddings = [], {}
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(records)
            records.append({
                "utterance_id": str(i), "speaker_id": split, "audio_path": f"{i}.wav",
                "emotion": emotion, "split": split,
                "source_waveform_sha256": f"{i:064x}",
                "standardized_waveform_sha256": f"{i + 10:064x}"})
            embeddings[str(i)] = (
                torch.tensor([float(i % 2), 1.0]),
                torch.zeros(1), torch.tensor([True, False]))
    manifest = {"schema_version": 1, "seed": 42, "labels": ["happy", "sad"],
                "records": records}
    model_dir = tmp_path / "encoder"
    model_dir.mkdir()
    for name in SNAPSHOT_FILES:
        (model_dir / name).write_bytes(name.encode())
    snapshot = snapshot_digest(model_dir)
    encoders = {
        "speech": {"family": "wavlm", "snapshot_sha256": snapshot,
                   "representation": "last4",
                   "artifacts": {
                       name: hashlib.sha256(name.encode()).hexdigest()
                       for name in SNAPSHOT_FILES}}}
    result = fit_and_freeze(
        manifest, {k: embeddings[k] for k in ("0", "1")},
        {k: embeddings[k] for k in ("2", "3")},
        encoders=encoders, artifact_roots={"speech": model_dir},
        dependencies={"torch": str(torch.__version__)},
        source_revision="a" * 40, hidden=4, epochs=2, batch_size=1)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "checkpoint.pt").write_bytes(result["checkpoint"])
    (evidence / "freeze.sha256").write_text(result["digest"] + "\n")
    for filename, value in {
        "manifest.json": manifest, "encoders.json": encoders,
        "freeze.json": result["record"], "config.json": result["config"],
        "dependencies.json": result["dependencies"],
        "validation.json": result["fit"]["validation"],
        "fit_history.json": result["fit"],
    }.items():
        (evidence / filename).write_text(json.dumps(value))
    return evidence, model_dir, snapshot


def test_heldout_evaluator_loads_test_only_after_freeze(monkeypatch, tmp_path):
    evidence, model_dir, snapshot = _bundle(tmp_path)
    visited = []

    class Encoder:
        def __init__(self, path, device):
            assert path == model_dir
            self.fingerprint = snapshot

        def encode(self, signal):
            return {"last4": np.array([1.0, 1.0])}

    def load(row, root):
        assert root == tmp_path
        assert row["split"] == "test"
        visited.append(row["utterance_id"])
        return np.ones(512, dtype=np.float64)

    monkeypatch.setattr("neuroforge.fusion_heldout_cli.FrozenSpeechEncoder", Encoder)
    monkeypatch.setattr("neuroforge.fusion_heldout_cli.load_prepared_audio", load)
    output = evaluate_heldout_bundle(
        evidence, source_revision="a" * 40,
        encoder_dir=model_dir, dataset_root=tmp_path)
    assert visited == ["4", "5"]
    assert output["scope"] == "held-out speech-only fusion-head evaluation"
    assert output["samples"] == 2
    assert output["speakers"] == 1
    assert set(output) == {
        "scope", "freeze_sha256", "source_revision", "samples", "speakers",
        "labels", "accuracy", "macro_f1", "uar"}
    visited.clear()
    (evidence / "checkpoint.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Frozen evidence mismatch"):
        evaluate_heldout_bundle(
            evidence, source_revision="a" * 40,
            encoder_dir=model_dir, dataset_root=tmp_path)
    assert visited == []


def test_heldout_rejects_mismatched_source_before_test(monkeypatch, tmp_path):
    evidence, model_dir, _ = _bundle(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Held-out audio decoded despite failed provenance")

    monkeypatch.setattr("neuroforge.fusion_heldout_cli.load_prepared_audio", forbidden)
    with pytest.raises(ValueError, match="Source revision"):
        evaluate_heldout_bundle(
            evidence, source_revision="b" * 40,
            encoder_dir=model_dir, dataset_root=tmp_path)


def test_independent_anchor_rejects_replaced_local_digest(monkeypatch, tmp_path):
    evidence, model_dir, _ = _bundle(tmp_path)
    anchor = (evidence / "freeze.sha256").read_text().strip()
    (evidence / "freeze.sha256").write_text("0" * 64)

    def forbidden(*args, **kwargs):
        pytest.fail("Held-out audio accessed despite anchor mismatch")

    monkeypatch.setattr("neuroforge.fusion_heldout_cli.load_prepared_audio", forbidden)
    with pytest.raises(ValueError, match="Independent freeze SHA-256 mismatch"):
        evaluate_heldout_bundle(
            evidence, source_revision="a" * 40, encoder_dir=model_dir,
            dataset_root=tmp_path, expected_freeze_sha256=anchor)
