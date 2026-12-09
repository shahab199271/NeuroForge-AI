"""Fusion training utilities. Maintainer: Shahab Baloochi."""
import torch
from torch.nn import functional as F

from neuroforge.emotion_fusion import distillation_loss


def train_fusion_step(model, optimizer, speech, text, available, labels,
                      *, teacher=None, temperature=2.0, alpha=0.5):
    """Update student on a training batch; teacher stays frozen."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(speech, text, available)
    if teacher is None:
        loss = F.cross_entropy(logits.float(), labels)
    else:
        if teacher is model:
            raise ValueError("Teacher and student must be distinct")
        teacher.eval()
        with torch.no_grad():
            targets = teacher(speech, text, available)
        loss = distillation_loss(logits, targets, labels,
                                 temperature=temperature, alpha=alpha)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def predict_fusion(model, speech, text, available):
    """Return class probabilities without modifying model parameters."""
    was_training = model.training
    try:
        model.eval()
        return model(speech, text, available).float().softmax(dim=-1)
    finally:
        model.train(was_training)
