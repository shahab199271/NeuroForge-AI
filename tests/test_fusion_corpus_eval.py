"""Regression tests for frozen corpus orchestration."""
import pytest

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_corpus_eval import evaluate_frozen_corpus
from neuroforge.fusion_freeze import freeze_fusion


def test_changed_checkpoint_rejected_before_callbacks():
    evidence = dict(checkpoint=b"original", manifest={"records": []},
                    validation={"scope": "validation-only fusion embeddings",
                                "accuracy": 0.5, "macro_f1": 0.5, "uar": 0.5},
                    config={"encoders": {"speech": "local"}},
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
    evidence = dict(checkpoint=b"original", manifest={"schema_version": 0},
                    validation={"scope": "validation-only fusion embeddings",
                                "accuracy": 0.5, "macro_f1": 0.5, "uar": 0.5},
                    config={"encoders": {"speech": "local"}},
                    source_revision="a" * 40, dependencies={"torch": "test"})
    record = freeze_fusion(**evidence)

    def forbidden(*args):
        pytest.fail("Callback invoked before manifest verification")

    with pytest.raises(ValueError, match="Unsupported manifest schema"):
        evaluate_frozen_corpus(record, canonical_digest(record),
                               evidence=evidence, load_model=forbidden,
                               extract_embeddings=forbidden)
