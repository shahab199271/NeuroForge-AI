# NeuroForge AI
# Maintainer: Shahab Baloochi
import numpy as np
import pytest

from neuroforge import heldout_evaluation as evaluator
from neuroforge.experiment_freeze import build_freeze, SELECTION
from neuroforge.experiment_provenance import canonical_digest


def inputs():
    rows = [
        {"utterance_id": str(i), "split": split, "emotion": label}
        for i, (split, label) in enumerate([
            ("train", "a"), ("train", "b"), ("validation", "a"),
            ("test", "a"), ("test", "b")])
    ]
    manifest = {"records": rows}
    report = {
        "schema_version": 1, "scope": "validation-only frozen-encoder comparison",
        "test": None, "selection": SELECTION, "seed": 42,
        "manifest_sha256": canonical_digest(manifest), "labels": ["a", "b"],
        "regularization_candidates": [1.0], "selected_candidate": "acoustic",
        "candidates": [{"candidate": "acoustic", "encoder": None,
                        "representation": "acoustic", "selected_C": 1.0,
                        "dimension": 1, "validation": {"macro_f1": .5, "uar": .5}}],
        **evaluator._dependencies(),
    }
    revision = "a" * 40
    record = build_freeze(manifest, report, revision)
    return manifest, report, record, canonical_digest(record), revision


def test_invalid_digest_prevents_audio(monkeypatch):
    args = inputs()
    def forbidden(*args, **kwargs):
        pytest.fail("Audio accessed before freeze verification")
    monkeypatch.setattr(evaluator, "load_prepared_audio", forbidden)
    with pytest.raises(ValueError, match="digest mismatch"):
        evaluator.evaluate_frozen(*args[:3], "0" * 64, args[4], ".")


def test_only_train_and_test_decoded(monkeypatch):
    args = inputs()
    seen = []
    monkeypatch.setattr(evaluator, "validate_prepared", lambda manifest: ["a", "b"])
    def load(row, root):
        seen.append(row["split"])
        return np.array([0.0 if row["emotion"] == "a" else 1.0])
    monkeypatch.setattr(evaluator, "load_prepared_audio", load)
    monkeypatch.setattr(evaluator, "acoustic_vector", lambda samples: samples)
    monkeypatch.setattr(evaluator, "evaluate", lambda labels, y, p: {"count": len(y)})
    result = evaluator.evaluate_frozen(*args, ".")
    assert seen == ["train", "train", "test", "test"]
    assert result["candidate"] == "acoustic"
    assert result["test"] == {"count": 2}
