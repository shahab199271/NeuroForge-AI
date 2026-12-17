# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.fusion_validation import evaluate_validation, validate_partitions


def test_speaker_isolation():
    validate_partitions(["a", "a"], ["b"])
    with pytest.raises(ValueError, match="leakage"):
        validate_partitions(["a"], ["a"])
    with pytest.raises(ValueError):
        validate_partitions([], ["b"])


class FixedModel(torch.nn.Module):
    def forward(self, speech, text, available):
        return speech


def test_validation_metrics():
    speech = torch.tensor([[2., 0.], [2., 0.], [0., 2.], [2., 0.]])
    text = torch.zeros(4, 1)
    mask = torch.ones(4, 2, dtype=torch.bool)
    labels = torch.tensor([0, 0, 1, 1])
    report = evaluate_validation(FixedModel(), speech, text, mask, labels, classes=2)
    assert report["accuracy"] == pytest.approx(0.75)
    assert report["uar"] == pytest.approx(0.75)
    assert report["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    with pytest.raises(ValueError):
        evaluate_validation(FixedModel(), speech, text, mask,
                            torch.zeros(4, dtype=torch.long), classes=2)
