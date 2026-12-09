"""Embedding-level inference benchmark. Maintainer: Shahab Baloochi."""
import io
import statistics
import time

import torch


@torch.inference_mode()
def benchmark_fusion(model, speech, text, available, *, warmup=10, iterations=50):
    """Measure model-only inference; exclude encoders and host transfers."""
    if warmup < 0 or iterations < 1 or speech.shape[0] < 1:
        raise ValueError("Invalid benchmark configuration")
    device = speech.device
    if text.device != device or available.device != device:
        raise ValueError("Inputs must share a device")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    was_training = model.training
    try:
        model.eval()
        for _ in range(warmup):
            model(speech, text, available)
        sync()
        durations = []
        for _ in range(iterations):
            start = time.perf_counter()
            model(speech, text, available)
            sync()
            durations.append(time.perf_counter() - start)
        elapsed = statistics.mean(durations)
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        return {
            "scope": "fusion head only",
            "device": str(device),
            "dtype": str(speech.dtype),
            "batch_size": speech.shape[0],
            "warmup": warmup,
            "iterations": iterations,
            "mean_latency_ms": elapsed * 1000,
            "median_latency_ms": statistics.median(durations) * 1000,
            "samples_per_second": speech.shape[0] / elapsed,
            "serialized_state_bytes": buffer.tell(),
        }
    finally:
        model.train(was_training)
