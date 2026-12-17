# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Speech/text embedding fusion and quality-constrained student training."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class EmotionFusion(nn.Module):
    """Fuse aligned utterance embeddings, including missing text or speech."""

    def __init__(self, speech_dim: int, text_dim: int, hidden: int, classes: int):
        super().__init__()
        if min(speech_dim, text_dim, hidden, classes) <= 0:
            raise ValueError("Dimensions must be positive")
        self.speech = nn.Linear(speech_dim, hidden)
        self.text = nn.Linear(text_dim, hidden)
        self.gate = nn.Linear(2 * hidden, 2)
        self.classifier = nn.Linear(hidden, classes)

    def forward(self, speech, text, available):
        if speech.ndim != 2 or text.ndim != 2 or speech.shape[0] != text.shape[0]:
            raise ValueError("Expected aligned rank-two embeddings")
        if available.dtype != torch.bool or available.shape != (speech.shape[0], 2):
            raise ValueError("Expected boolean modality mask [batch, 2]")
        if not available.any(dim=1).all():
            raise ValueError("Every sample needs at least one modality")
        speech = torch.where(available[:, :1], speech, 0.0)
        text = torch.where(available[:, 1:], text, 0.0)
        a = F.gelu(self.speech(speech))
        b = F.gelu(self.text(text))
        a = torch.where(available[:, :1], a, 0.0)
        b = torch.where(available[:, 1:], b, 0.0)
        weights = self.gate(torch.cat((a, b), dim=-1))
        weights = weights.masked_fill(~available, -torch.inf).softmax(dim=-1)
        return self.classifier(a * weights[:, :1] + b * weights[:, 1:])


def distillation_loss(student, teacher, labels, *, temperature=2.0, alpha=0.5):
    """Combine hard-label cross entropy and detached teacher KL divergence."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Alpha must be in [0, 1]")
    if student.ndim != 2 or student.shape != teacher.shape:
        raise ValueError("Teacher and student logits must align")
    hard = F.cross_entropy(student.float(), labels)
    soft = F.kl_div(
        F.log_softmax(student.float() / temperature, dim=-1),
        F.softmax(teacher.detach().float() / temperature, dim=-1),
        reduction="batchmean",
    ) * temperature ** 2
    return (1 - alpha) * hard + alpha * soft
