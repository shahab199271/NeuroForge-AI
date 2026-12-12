import pytest
import torch

from neuroforge.frozen_text import FILES, inventory, masked_mean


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
