# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.frozen_text import FILES, FrozenTextEncoder, inventory, masked_mean, verify_inventory


def test_masked_mean_ignores_padding():
    hidden = torch.tensor([[[1., 3.], [3., 5.], [float("nan"), 99.]]])
    torch.testing.assert_close(masked_mean(hidden, torch.tensor([[1, 1, 0]])),
                               torch.tensor([[2., 4.]]))


@pytest.mark.parametrize("mask", [[[0, 0]], [[1, 2]]])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        masked_mean(torch.ones(1, 2, 3), torch.tensor(mask))


def test_inventory_changes(tmp_path):
    for name in FILES:
        (tmp_path / name).write_bytes(name.encode())
    before = inventory(tmp_path)
    (tmp_path / FILES[0]).write_bytes(b"changed")
    assert inventory(tmp_path)[FILES[0]] != before[FILES[0]]


def test_pinned_inventory(tmp_path):
    for name in FILES:
        (tmp_path / name).write_bytes(name.encode())
    pinned = inventory(tmp_path)
    assert verify_inventory(tmp_path, pinned) == pinned
    (tmp_path / FILES[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FrozenTextEncoder(tmp_path, expected_artifacts=pinned)


@pytest.mark.parametrize("pinned", [{}, None, dict.fromkeys(FILES, "bad")])
def test_invalid_pinned_inventory(tmp_path, pinned):
    with pytest.raises(ValueError):
        verify_inventory(tmp_path, pinned)
