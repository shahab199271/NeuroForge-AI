# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Distillation tests run entirely offline with tiny random models; no GPU required."""
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neuroforge.distillation import DistillationModule, distillation_loss, main


class TinyLM(nn.Module):
    def __init__(self, vocab=13, hidden=12):
        super().__init__()
        self.embedding = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.head(self.embedding(input_ids)))


def test_distillation_masks_prompt_and_padding_and_updates_only_student():
    torch.manual_seed(5)
    student = TinyLM()
    teacher = TinyLM()
    module = DistillationModule(student, teacher, alpha=0.7, temperature=2.0)
    module.train()
    assert not module.teacher.training
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    mask = torch.ones_like(input_ids)
    labels = torch.tensor([[-100, -100, 3, 4], [-100, -100, 7, -100]])
    loss, metrics = module(input_ids, mask, labels)
    assert torch.isfinite(loss) and loss.item() > 0
    assert metrics["kd"] >= 0 and metrics["ce"] > 0
    loss.backward()
    assert student.head.weight.grad is not None
    assert torch.count_nonzero(student.head.weight.grad) > 0
    assert all(param.grad is None for param in teacher.parameters())
    before = student.head.weight.detach().clone()
    torch.optim.SGD(student.parameters(), lr=0.01).step()
    assert not torch.equal(before, student.head.weight.detach())


def test_masked_positions_do_not_change_loss():
    torch.manual_seed(7)
    student = torch.randn(1, 5, 11)
    teacher = torch.randn(1, 5, 11)
    labels = torch.tensor([[-100, -100, -100, 5, 6]])
    original, _ = distillation_loss(student, teacher, labels)
    student[:, :2] += 100
    teacher[:, :2] -= 100
    modified, _ = distillation_loss(student, teacher, labels)
    assert torch.allclose(original, modified, atol=1e-6)


@pytest.mark.parametrize("temp,alpha", [(0, 0.5), (-1, 0.5), (1, -0.1), (2, 1.1)])
def test_invalid_hyperparameters(temp, alpha):
    with pytest.raises(ValueError):
        distillation_loss(torch.ones(1, 3, 4), torch.ones(1, 3, 4),
                          torch.tensor([[-100, 2, 3]]), temp, alpha)


def test_no_supervised_positions_is_an_error():
    with pytest.raises(ValueError, match="No supervised"):
        distillation_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4),
                          torch.full((1, 3), -100))


@pytest.mark.parametrize('temperature,alpha', [
    (float('nan'), 0.5), (float('inf'), 0.5), (1e-200, 0.5), (1e200, 0.5),
    (2., float('nan')), (2., float('inf')), (True, 0.5), (2., False),
])
def test_distillation_rejects_nonfinite_or_unrepresentable_parameters(temperature, alpha):
    with pytest.raises(ValueError, match='temperature'):
        distillation_loss(torch.ones(1, 3, 4), torch.ones(1, 3, 4),
                          torch.tensor([[-100, 2, 3]]), temperature, alpha)


@pytest.mark.parametrize('fault', [
    'rank', 'empty', 'single_time', 'mismatched', 'labels_shape',
    'integer_student', 'integer_teacher', 'float_labels', 'device',
    'negative_label', 'large_label', 'nan_student', 'inf_teacher', 'float64_overflow',
])
def test_distillation_input_contract(fault):
    student = torch.ones(1, 3, 4)
    teacher = student.clone()
    labels = torch.tensor([[-100, 2, 3]])
    if fault == 'rank':
        student = teacher = student[0]
    elif fault == 'empty':
        student = teacher = student[:0]
    elif fault == 'single_time':
        student = teacher = student[:, :1]
    elif fault == 'mismatched':
        teacher = teacher[..., :2]
    elif fault == 'labels_shape':
        labels = labels[:, :2]
    elif fault == 'integer_student':
        student = student.long()
    elif fault == 'integer_teacher':
        teacher = teacher.long()
    elif fault == 'float_labels':
        labels = labels.float()
    elif fault == 'device':
        teacher = teacher.to('meta')
    elif fault == 'negative_label':
        labels[0, 1] = -1
    elif fault == 'large_label':
        labels[0, 1] = 4
    elif fault == 'nan_student':
        student[0, 0, 0] = float('nan')
    elif fault == 'inf_teacher':
        teacher[0, 1, 0] = float('inf')
    else:
        student = student.double()
        student[0, 0, 0] = 1e300
    with pytest.raises(ValueError):
        distillation_loss(student, teacher, labels)


def test_distillation_rejects_overflow_from_finite_logits():
    maximum = torch.finfo(torch.float32).max
    student = torch.tensor([[[maximum, -maximum], [0., 0.]]])
    teacher = torch.zeros_like(student)
    with pytest.raises(ValueError, match='finite FP32 range'):
        distillation_loss(student, teacher, torch.tensor([[-100, 1]]), temperature=1.)


@pytest.mark.parametrize('alpha', [0., 0.3, 1.])
def test_distillation_matches_independent_fp64_oracle_and_gradient(alpha):
    s = torch.tensor([[[1., -2., 0.5], [0., 2., -1.], [3., 1., 0.]]],
                     requires_grad=True)
    t = torch.tensor([[[0., 2., -1.], [3., -2., 1.], [-1., 1., 0.]]],
                     requires_grad=True)
    labels = torch.tensor([[-100, 2, -100]])
    temperature = 2.
    loss, parts = distillation_loss(s, t, labels, temperature, alpha)
    loss.backward()
    ref = s.detach().double().requires_grad_()
    a, b = ref[0, 0], t.detach().double()[0, 0]
    ce = torch.logsumexp(a, dim=0) - a[2]
    p = torch.exp(b / temperature - torch.logsumexp(b / temperature, dim=0))
    log_p = b / temperature - torch.logsumexp(b / temperature, dim=0)
    log_q = a / temperature - torch.logsumexp(a / temperature, dim=0)
    kd = (p * (log_p - log_q)).sum() * temperature**2
    expected = (1 - alpha) * ce + alpha * kd
    expected.backward()
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    assert parts['ce'] == pytest.approx(ce.item(), rel=1e-6)
    assert parts['kd'] == pytest.approx(kd.item(), rel=1e-6)
    torch.testing.assert_close(s.grad, ref.grad.float(), rtol=2e-6, atol=1e-7)
    assert t.grad is None


def test_distillation_ignores_nonfinite_unsupervised_positions():
    student = torch.zeros(1, 3, 4)
    teacher = torch.zeros_like(student)
    labels = torch.tensor([[-100, 1, -100]])
    reference, _ = distillation_loss(student, teacher, labels)
    student[:, 1:] = float('nan')
    teacher[:, 1:] = float('inf')
    actual, _ = distillation_loss(student, teacher, labels)
    torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("flag,value,message", [
    ("--epochs", "nan", "epochs"),
    ("--epochs", "inf", "epochs"),
    ("--learning-rate", "0", "learning rate"),
    ("--learning-rate", "nan", "learning rate"),
    ("--learning-rate", "inf", "learning rate"),
    ("--seed", "-1", "seed"),
    ("--seed", "4294967296", "seed"),
    ("--temperature", "nan", "temperature"),
    ("--temperature", "inf", "temperature"),
    ("--temperature", "1e-200", "temperature"),
    ("--temperature", "1e200", "temperature"),
    ("--alpha", "nan", "alpha"),
])
def test_distillation_cli_rejects_invalid_values_before_loading(
    monkeypatch, capsys, flag, value, message
):
    monkeypatch.setattr(sys, "argv", ["distillation", flag, value])
    # Invalid arguments must fail even when training dependencies are unavailable.
    for dependency in ("datasets", "peft", "transformers"):
        monkeypatch.setitem(sys.modules, dependency, None)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
