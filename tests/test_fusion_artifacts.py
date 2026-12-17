# NeuroForge AI
# Maintainer: Shahab Baloochi

import hashlib

import pytest

from neuroforge.fusion_artifacts import verify_encoder_artifacts


def test_artifact_verification(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"weights")
    inventory = {path.name: hashlib.sha256(b"weights").hexdigest()}
    assert verify_encoder_artifacts(tmp_path, inventory) == {path.name: path}
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_encoder_artifacts(tmp_path, inventory)


def test_artifact_path_confinement(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    with pytest.raises(ValueError, match="outside root"):
        verify_encoder_artifacts(root, {"../outside": digest})
    with pytest.raises(ValueError, match="Relative"):
        verify_encoder_artifacts(root, {str(outside): digest})
    with pytest.raises(ValueError, match="inventory"):
        verify_encoder_artifacts(root, {})
    with pytest.raises(ValueError, match="SHA-256"):
        verify_encoder_artifacts(root, {"weights.bin": "invalid"})
