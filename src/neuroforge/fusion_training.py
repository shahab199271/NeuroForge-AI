"""Fusion training utilities. Maintainer: Shahab Baloochi."""
import torch
from torch.nn import functional as F

from neuroforge.emotion_fusion import distillation_loss


def train_fusion_step(model, optimizer, speech, text, available, labels,
                      *, teacher=None, temperature=2.0, alpha=0.5):
    """Update student on a training batch; teacher stays frozen."""
    student_ids = {id(p) for p in model.parameters()}
    if teacher is not None:
        if teacher is model:
            raise ValueError("Teacher and student must be distinct")
        teacher_ids = {id(p) for p in teacher.parameters()}
        if any(id(p) in teacher_ids for p in model.parameters()):
            raise ValueError("Teacher and student must not share parameters")
        if any(id(p) in teacher_ids for group in optimizer.param_groups
               for p in group["params"]):
            raise ValueError("Optimizer must not contain teacher parameters")
    if any(id(p) not in student_ids for group in optimizer.param_groups
           for p in group["params"]):
        raise ValueError("Optimizer must contain only student parameters")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(speech, text, available)
    if teacher is None:
        loss = F.cross_entropy(logits.float(), labels)
    else:
        modes = [(module, module.training) for module in teacher.modules()]
        try:
            teacher.eval()
            with torch.no_grad():
                targets = teacher(speech, text, available)
        finally:
            for module, training in modes:
                module.training = training
        loss = distillation_loss(logits, targets, labels,
                                 temperature=temperature, alpha=alpha)
    if not torch.isfinite(loss):
        optimizer.zero_grad(set_to_none=True)
        raise ValueError("Non-finite training loss")
    loss.backward()
    # A finite scalar loss does not guarantee finite gradients.
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                optimizer.zero_grad(set_to_none=True)
                raise ValueError("Non-finite training gradient")
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def predict_fusion(model, speech, text, available):
    """Return class probabilities without modifying model parameters."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        return model(speech, text, available).float().softmax(dim=-1)
    finally:
        for module, training in modes:
            module.training = training
