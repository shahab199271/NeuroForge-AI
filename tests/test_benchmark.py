# NeuroForge AI
# Maintainer: Shahab Baloochi

from types import SimpleNamespace

import pytest
import torch

from neuroforge.benchmark import (
    gpu_memory_peaks, latency_summary, model_cuda_devices, synchronize_devices,
)


def test_nearest_rank_percentiles():
    result = latency_summary([4.0, 2.0, 1.0, 3.0, 5.0])
    assert result["p50_ms"] == 3.0
    assert result["p95_ms"] == 5.0
    assert result["requests_per_sec_sequential"] == pytest.approx(333.333, abs=0.001)


@pytest.mark.parametrize("data", [[], [0], [-1], [float("nan")], [float("inf")]])
def test_latency_summary_rejects_invalid_data(data):
    with pytest.raises(ValueError):
        latency_summary(data)


def test_multi_device_benchmark_accounting(monkeypatch):
    cuda0, cuda2 = torch.device("cuda:0"), torch.device("cuda:2")
    model = SimpleNamespace(
        parameters=lambda: iter([SimpleNamespace(device=cuda2),
                                 SimpleNamespace(device=torch.device("cpu"))]),
        buffers=lambda: iter([SimpleNamespace(device=cuda0),
                              SimpleNamespace(device=cuda2)]),
    )
    devices = model_cuda_devices(model)
    assert devices == [cuda0, cuda2]
    synchronized = []
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized.append)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated",
                        lambda device: {cuda0: 2_000_000, cuda2: 5_000_000}[device])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved",
                        lambda device: {cuda0: 3_000_000, cuda2: 8_000_000}[device])
    synchronize_devices(devices)
    assert synchronized == devices
    assert gpu_memory_peaks(devices) == [
        {"device": "cuda:0", "peak_allocated_mb": 2.0, "peak_reserved_mb": 3.0},
        {"device": "cuda:2", "peak_allocated_mb": 5.0, "peak_reserved_mb": 8.0},
    ]
    assert gpu_memory_peaks([]) == []
