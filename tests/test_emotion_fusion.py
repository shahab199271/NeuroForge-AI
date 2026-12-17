# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion, distillation_loss


def test_missing_modality_is_ignored():
    model = EmotionFusion(4, 3, 8, 2)
    speech = torch.randn(2, 4)
    text = torch.randn(2, 3)
    mask = torch.tensor([[True, False], [False, True]])
    expected = model(speech, text, mask)
    speech[1] = float("nan")
    text[0] = float("nan")
    torch.testing.assert_close(model(speech, text, mask), expected)


def test_all_missing_rejected():
    model = EmotionFusion(4, 3, 8, 2)
    with pytest.raises(ValueError):
        model(torch.zeros(1, 4), torch.zeros(1, 3), torch.zeros(1, 2, dtype=torch.bool))


def test_distillation_gradients():
    student = torch.randn(3, 2, requires_grad=True)
    teacher = torch.randn(3, 2, requires_grad=True)
    loss = distillation_loss(student, teacher, torch.tensor([0, 1, 0]))
    loss.backward()
    assert torch.isfinite(student.grad).all()
    assert teacher.grad is None


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan")])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError):
        distillation_loss(torch.zeros(1, 2), torch.zeros(1, 2),
                          torch.zeros(1, dtype=torch.long), temperature=temperature)
