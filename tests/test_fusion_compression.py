# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.fusion_compression import quality_gate, quantize_fusion_cpu


def test_dynamic_int8_preserves_source():
    torch.manual_seed(42)
    model = EmotionFusion(4, 3, 8, 2)
    if not any(x in torch.backends.quantized.supported_engines
               for x in ("x86", "fbgemm", "qnnpack", "onednn")):
        pytest.skip("No CPU quantization backend")
    candidate = quantize_fusion_cpu(model)
    assert model.training
    assert isinstance(model.speech, torch.nn.Linear)
    assert not isinstance(candidate.speech, torch.nn.Linear)
    assert not candidate.training
    with torch.no_grad():
        output = candidate(torch.randn(3, 4), torch.randn(3, 3),
                           torch.tensor([[True, True], [True, False], [False, True]]))
    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()


def test_quality_gate():
    reference = {"macro_f1": 0.9, "uar": 0.9}
    assert quality_gate(reference, {"macro_f1": 0.89, "uar": 0.91}, max_drop=0.02)
    assert not quality_gate(reference, {"macro_f1": 0.91, "uar": 0.85}, max_drop=0.02)
    with pytest.raises(ValueError):
        quality_gate(reference, {"macro_f1": float("nan"), "uar": 0.9}, max_drop=0.02)
