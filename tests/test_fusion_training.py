# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.fusion_training import predict_fusion, train_fusion_step


def test_student_training_and_teacher_preservation():
    torch.manual_seed(42)
    student = EmotionFusion(4, 3, 4, 2)
    teacher = EmotionFusion(4, 3, 8, 2)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    speech, text = torch.randn(4, 4), torch.randn(4, 3)
    mask = torch.ones(4, 2, dtype=torch.bool)
    labels = torch.tensor([0, 1, 0, 1])
    before = [p.detach().clone() for p in student.parameters()]
    teacher_before = [p.detach().clone() for p in teacher.parameters()]
    loss = train_fusion_step(student, optimizer, speech, text, mask,
                             labels, teacher=teacher)
    assert loss >= 0
    assert any(not torch.equal(p, old) for p, old in zip(student.parameters(), before))
    for p, old in zip(teacher.parameters(), teacher_before):
        torch.testing.assert_close(p, old)
        assert p.grad is None
    probabilities = predict_fusion(student, speech, text, mask)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(4))
    assert student.training


def test_teacher_optimizer_overlap_rejected_before_update():
    student = EmotionFusion(4, 3, 4, 2)
    teacher = EmotionFusion(4, 3, 8, 2)
    optimizer = torch.optim.SGD(
        list(student.parameters()) + list(teacher.parameters()), lr=0.1)
    speech, text = torch.randn(4, 4), torch.randn(4, 3)
    mask = torch.ones(4, 2, dtype=torch.bool)
    labels = torch.tensor([0, 1, 0, 1])
    with pytest.raises(ValueError, match="Optimizer must not contain teacher"):
        train_fusion_step(student, optimizer, speech, text, mask,
                          labels, teacher=teacher)


def test_teacher_mixed_module_modes_restored():
    student = EmotionFusion(4, 3, 4, 2)
    teacher = EmotionFusion(4, 3, 8, 2)
    teacher.train()
    next(iter(teacher.children())).eval()
    modes = [module.training for module in teacher.modules()]
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    train_fusion_step(student, optimizer, torch.randn(4, 4),
                      torch.randn(4, 3), torch.ones(4, 2, dtype=torch.bool),
                      torch.tensor([0, 1, 0, 1]), teacher=teacher)
    assert [module.training for module in teacher.modules()] == modes


@pytest.mark.parametrize("fail", [False, True])
def test_prediction_restores_mixed_modes(fail):
    class MixedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.child = torch.nn.Dropout()

        def forward(self, speech, text, available):
            assert not self.training and not self.child.training
            if fail:
                raise RuntimeError("inference failed")
            return speech

    model = MixedModel()
    model.train()
    model.child.eval()
    modes = [module.training for module in model.modules()]
    args = (model, torch.randn(4, 2), None, None)
    if fail:
        with pytest.raises(RuntimeError, match="inference failed"):
            predict_fusion(*args)
    else:
        probabilities = predict_fusion(*args)
        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(4))
    assert [module.training for module in model.modules()] == modes


def test_nonfinite_gradient_does_not_update_student():
    student = EmotionFusion(4, 3, 4, 2)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1, momentum=0.9)
    before = [p.detach().clone() for p in student.parameters()]
    parameter = next(student.parameters())
    handle = parameter.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    try:
        with pytest.raises(ValueError, match="Non-finite training gradient"):
            train_fusion_step(student, optimizer, torch.randn(4, 4),
                              torch.randn(4, 3), torch.ones(4, 2, dtype=torch.bool),
                              torch.tensor([0, 1, 0, 1]))
    finally:
        handle.remove()
    for p, original in zip(student.parameters(), before):
        torch.testing.assert_close(p, original)
        assert p.grad is None
    assert not optimizer.state


def test_foreign_optimizer_parameter_rejected_before_forward():
    student = EmotionFusion(4, 3, 4, 2)
    foreign = torch.nn.Parameter(torch.ones(1))
    foreign.grad = torch.ones_like(foreign)
    optimizer = torch.optim.SGD(
        list(student.parameters()) + [foreign], lr=0.1)
    student.eval()
    with pytest.raises(ValueError, match="only student parameters"):
        train_fusion_step(student, optimizer, torch.randn(4, 4),
                          torch.randn(4, 3), torch.ones(4, 2, dtype=torch.bool),
                          torch.tensor([0, 1, 0, 1]))
    assert not student.training
    torch.testing.assert_close(foreign, torch.ones(1))
    torch.testing.assert_close(foreign.grad, torch.ones(1))
    assert not optimizer.state
