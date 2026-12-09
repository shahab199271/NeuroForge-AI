"""Validation-only fusion evaluation. Maintainer: Shahab Baloochi."""
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score

from neuroforge.fusion_training import predict_fusion


def validate_partitions(train_speakers, validation_speakers):
    """Reject speaker leakage before fitting or selecting candidates."""
    train = set(train_speakers)
    validation = set(validation_speakers)
    if not train or not validation or any(not isinstance(s, str) or not s.strip()
                                          for s in train | validation):
        raise ValueError("Both partitions require valid speaker identifiers")
    if train & validation:
        raise ValueError("Speaker leakage between train and validation")


def evaluate_validation(model, speech, text, available, labels, *, classes):
    """Evaluate aligned validation embeddings against a fixed class inventory."""
    if classes < 2 or labels.ndim != 1 or labels.numel() != speech.shape[0]:
        raise ValueError("Invalid validation labels or class inventory")
    if labels.dtype != torch.long or set(labels.cpu().tolist()) != set(range(classes)):
        raise ValueError("Validation must contain every declared class")
    probabilities = predict_fusion(model, speech, text, available)
    if probabilities.shape != (labels.numel(), classes) or not torch.isfinite(probabilities).all():
        raise ValueError("Invalid model predictions")
    truth = labels.cpu().numpy()
    predicted = probabilities.argmax(dim=-1).cpu().numpy()
    inventory = list(range(classes))
    return {
        "scope": "validation-only fusion embeddings",
        "samples": labels.numel(),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=inventory,
                                   average="macro", zero_division=0)),
        "uar": float(recall_score(truth, predicted, labels=inventory,
                                  average="macro", zero_division=0)),
    }
