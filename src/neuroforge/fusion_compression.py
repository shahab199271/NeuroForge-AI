"""CPU INT8 deployment baseline. Maintainer: Shahab Baloochi."""
import copy

import torch
from torch import nn


def quantize_fusion_cpu(model: nn.Module) -> nn.Module:
    """Return a separate CPU inference model with dynamically quantized linear layers.

    This baseline is not a CUDA kernel and does not quantize upstream encoders.
    """
    if not any(isinstance(layer, nn.Linear) for layer in model.modules()):
        raise ValueError("Expected at least one floating-point linear layer")
    candidate = copy.deepcopy(model).cpu().float().eval()
    return torch.ao.quantization.quantize_dynamic(
        candidate, {nn.Linear}, dtype=torch.qint8, inplace=True
    )


def quality_gate(reference: dict, candidate: dict, *, max_drop: float) -> bool:
    """Require both validation macro-F1 and UAR to remain within tolerance."""
    import math

    if not math.isfinite(max_drop) or not 0 <= max_drop <= 1:
        raise ValueError("Invalid quality tolerance")
    for metric in ("macro_f1", "uar"):
        for report in (reference, candidate):
            value = report[metric]
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid validation metric")
    return all(reference[m] - candidate[m] <= max_drop
               for m in ("macro_f1", "uar"))
