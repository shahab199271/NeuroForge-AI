"""Validation-selected embedding fusion fitting. Maintainer: Shahab Baloochi."""
import copy
import math

import torch

from neuroforge.fusion_manifest import align_embeddings
from neuroforge.fusion_training import train_fusion_step
from neuroforge.fusion_validation import evaluate_validation


def fit_fusion(model, optimizer, manifest, train_embeddings, validation_embeddings,
               *, epochs=10, batch_size=32, seed=42, teacher=None):
    """Fit on train only; restore best validation checkpoint.

    Model initialization is the caller's responsibility. No test embeddings
    are accepted. Seed controls batch ordering, not model initialization.
    """
    if any(type(x) is not int or x < 1 for x in (epochs, batch_size)):
        raise ValueError("Positive integer epochs and batch size required")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid seed")
    train = align_embeddings(manifest, "train", train_embeddings)
    validation = align_embeddings(manifest, "validation", validation_embeddings)
    classes = len(manifest["labels"])
    if set(train[-1].cpu().tolist()) != set(range(classes)):
        raise ValueError("Training must contain every declared class")
    device = next(model.parameters()).device
    train = tuple(t.to(device) for t in train)
    validation = tuple(t.to(device) for t in validation)
    generator = torch.Generator().manual_seed(seed)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        order = torch.randperm(train[-1].numel(), generator=generator)
        total = 0.0
        for indices in order.split(batch_size):
            batch = tuple(t.index_select(0, indices.to(device)) for t in train)
            loss = train_fusion_step(model, optimizer, *batch, teacher=teacher)
            if not math.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            total += loss * indices.numel()
        report = evaluate_validation(model, *validation, classes=classes)
        history.append({"epoch": epoch, "train_loss": total / order.numel(),
                        "validation": report})
        rank = (report["macro_f1"], report["uar"], -epoch)
        if best is None or rank > best[0]:
            best = (rank, epoch, copy.deepcopy(model.state_dict()),
                    copy.deepcopy(optimizer.state_dict()), copy.deepcopy(report))
    model.load_state_dict(best[2])
    optimizer.load_state_dict(best[3])
    return {"selected_epoch": best[1], "validation": best[4], "history": history,
            "seed": seed, "selection_rule": "validation macro-F1, then UAR, earliest epoch"}
