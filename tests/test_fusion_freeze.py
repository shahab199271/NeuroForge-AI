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


@pytest.mark.parametrize("value", [None, True, "0.8", float("nan"), -0.1, 1.1])
def test_invalid_metric_rejected(value):
    data = inputs()
    data["validation"]["accuracy"] = value
    with pytest.raises(ValueError, match="Invalid validation metric"):
        freeze_fusion(**data)


@pytest.mark.parametrize("seed", [True, -1, "42", 1.5])
def test_invalid_seed_rejected(seed):
    data = inputs()
    data["config"]["seed"] = seed
    with pytest.raises(ValueError, match="Invalid random seed"):
        freeze_fusion(**data)


@pytest.mark.parametrize("dependencies", [{"torch": ""}, {"torch": None}, {"": "2.5"}])
def test_invalid_dependency_evidence_rejected(dependencies):
    data = inputs()
    data["dependencies"] = dependencies
    with pytest.raises(ValueError, match="Invalid dependency"):
        freeze_fusion(**data)


def test_missing_seed_rejected():
    data = inputs()
    data["config"] = {"representation": "embedding"}
    with pytest.raises(ValueError, match="Invalid random seed"):
        freeze_fusion(**data)
