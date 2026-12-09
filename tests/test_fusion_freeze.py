import pytest

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_freeze import freeze_fusion, verify_fusion_freeze


def inputs():
    return dict(checkpoint=b"weights", manifest={"id": "manifest"},
                validation={"scope": "validation-only fusion embeddings",
                            "accuracy": .8, "macro_f1": .8, "uar": .8},
                config={"seed": 42}, source_revision="a" * 40,
                dependencies={"torch": "2.5"})


def test_freeze_roundtrip_and_tampering():
    data = inputs()
    record = freeze_fusion(**data)
    digest = canonical_digest(record)
    verify_fusion_freeze(record, digest, **data)
    with pytest.raises(ValueError, match="digest"):
        verify_fusion_freeze(record, "0" * 64, **data)
    data["checkpoint"] = b"changed"
    with pytest.raises(ValueError, match="evidence"):
        verify_fusion_freeze(record, digest, **data)


def test_reject_test_evidence():
    data = inputs()
    data["validation"]["test"] = {}
    with pytest.raises(ValueError, match="Held-out"):
        freeze_fusion(**data)
