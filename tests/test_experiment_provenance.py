# NeuroForge AI
# Maintainer: Shahab Baloochi
import hashlib

import pytest

from neuroforge.experiment_provenance import canonical_digest, verify_digest


def test_digest_matches_manifest_convention():
    expected = hashlib.sha256(b'{"a": 1, "b": 2}').hexdigest()
    assert canonical_digest({"b": 2, "a": 1}) == expected
    verify_digest({"a": 1, "b": 2}, expected)


def test_changed_nested_value_is_rejected():
    expected = canonical_digest({"records": [{"split": "train"}]})
    with pytest.raises(ValueError, match="mismatch"):
        verify_digest({"records": [{"split": "test"}]}, expected)


@pytest.mark.parametrize("expected", [None, "", 42])
def test_invalid_expected_digest(expected):
    with pytest.raises(ValueError, match="SHA-256"):
        verify_digest({}, expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_values_are_rejected(value):
    with pytest.raises(ValueError):
        canonical_digest({"score": value})
