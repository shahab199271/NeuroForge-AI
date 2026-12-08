# NeuroForge AI
# Maintainer: Shahab Baloochi
import pytest

from neuroforge.experiment_freeze import DEPENDENCIES, SELECTION, build_freeze, verify_freeze
from neuroforge.experiment_provenance import canonical_digest


def fixture():
    manifest = {"records": [{"split": "train"}]}
    report = {
        "schema_version": 1,
        "scope": "validation-only frozen-encoder comparison",
        "test": None,
        "selection": SELECTION,
        "manifest_sha256": canonical_digest(manifest),
        "seed": 42,
        "regularization_candidates": [0.1, 1.0],
        "selected_candidate": "acoustic",
        "candidates": [{
            "candidate": "acoustic", "encoder": None,
            "representation": "acoustic", "selected_C": 0.1,
            "dimension": 12, "validation": {"macro_f1": 0.5, "uar": 0.6},
        }],
        **{key: "1.0" for key in DEPENDENCIES},
    }
    return manifest, report


def test_freeze_round_trip_and_tampering():
    manifest, report = fixture()
    revision = "a" * 40
    record = build_freeze(manifest, report, revision)
    digest = canonical_digest(record)
    verify_freeze(record, digest, manifest, report, revision,
                  record["dependencies"], None)
    record["C"] = 1.0
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_freeze(record, digest, manifest, report, revision,
                      record["dependencies"], None)


@pytest.mark.parametrize("field,value", [
    ("test", {"macro_f1": 1.0}),
    ("seed", -1),
    ("selected_candidate", "other"),
    ("selection", "test accuracy"),
])
def test_invalid_report(field, value):
    manifest, report = fixture()
    report[field] = value
    with pytest.raises(ValueError):
        build_freeze(manifest, report, "a" * 40)


def test_changed_environment_and_manifest():
    manifest, report = fixture()
    revision = "a" * 40
    record = build_freeze(manifest, report, revision)
    digest = canonical_digest(record)
    with pytest.raises(ValueError, match="Dependency"):
        verify_freeze(record, digest, manifest, report, revision, {}, None)
    with pytest.raises(ValueError, match="Encoder"):
        verify_freeze(record, digest, manifest, report, revision,
                      record["dependencies"], "b" * 64)
    manifest["records"][0]["split"] = "test"
    with pytest.raises(ValueError, match="digest mismatch"):
        build_freeze(manifest, report, revision)
