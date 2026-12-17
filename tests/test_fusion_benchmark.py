# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.fusion_benchmark import benchmark_fusion


def test_benchmark_reports_model_only():
    model = EmotionFusion(4, 3, 8, 2)
    inputs = (torch.randn(2, 4), torch.randn(2, 3),
              torch.ones(2, 2, dtype=torch.bool))
    report = benchmark_fusion(model, *inputs, warmup=1, iterations=3)
    assert report["scope"] == "fusion head only"
    assert report["batch_size"] == 2
    assert report["iterations"] == 3
    assert report["mean_latency_ms"] > 0
    assert report["serialized_state_bytes"] > 0
    assert report["samples_per_second"] == pytest.approx(
        2000 / report["mean_latency_ms"])
    assert model.training
    with pytest.raises(ValueError):
        benchmark_fusion(model, *inputs, iterations=0)
