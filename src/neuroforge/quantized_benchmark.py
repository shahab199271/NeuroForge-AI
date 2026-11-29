# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Matched, correctness-gated GEMM benchmarks; no simulated GPU timings."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
from pathlib import Path
import platform
import statistics
import time

import torch

from .kernels.error_analysis import error_metrics
from .kernels.group_quantization import dequantize_grouped, quantize_grouped
from .kernels.int4 import dequantize_int4, quantize_int4
from .kernels.int4_autotune import Int4Autotuner
from .kernels.int4_gemm import int4_matmul


DTYPES = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}


@dataclass(frozen=True)
class Workload:
    m: int
    n: int
    k: int
    group: int
    precision: str
    seed: int = 42

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.m, self.n, self.k, self.group)):
            raise ValueError('Dimensions and group must be positive integers')
        if self.precision not in DTYPES:
            raise ValueError('Unknown operand precision')
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('Seed must be a nonnegative signed 64-bit integer')


def summarize(samples: list[float]) -> dict:
    """Percentiles use linear interpolation between ordered observations."""
    if not samples or any(not math.isfinite(v) or v <= 0 for v in samples):
        raise ValueError('Timing samples must be finite and positive')
    ordered = sorted(samples)

    def percentile(q):
        index = (len(ordered) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)

    return {'samples_ms': list(samples), 'median_ms': percentile(0.5),
            'p95_ms': percentile(0.95), 'min_ms': ordered[0],
            'max_ms': ordered[-1], 'mean_ms': statistics.fmean(samples)}


def storage_bytes(*tensors: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _wall_call(fn, device):
    _sync(device)
    start = time.perf_counter_ns()
    y = fn()
    _sync(device)
    return y, (time.perf_counter_ns() - start) / 1e6


def _validate_output(y, reference, device):
    if y.device != device or y.dtype != torch.float32 or y.shape != reference.shape:
        raise RuntimeError('Incorrect benchmark output device, dtype or shape')
    torch.testing.assert_close(y.cpu().double(), reference, rtol=2e-4, atol=2e-4)


def _measure(fn, reference, original, device, warmup, iterations, m, n, k):
    # First call includes allocation, checks, any JIT or tuning. Inputs and
    # prepared weights already exist; this is not process startup latency.
    y, first_ms = _wall_call(fn, device)
    _validate_output(y, reference, device)
    first_error = asdict(error_metrics(reference, y))
    total_error = asdict(error_metrics(original, y))
    del y
    for _ in range(warmup):
        fn()
    _sync(device)
    wall = []
    for _ in range(iterations):
        y, elapsed = _wall_call(fn, device)
        wall.append(elapsed)
        del y
    wall_stats = summarize(wall)
    events = None
    memory = None
    if device.type == 'cuda':
        # Separate event pass from wall-clock timing. Host gaps and API
        # synchronizations may be included in the elapsed stream interval.
        stream = torch.cuda.current_stream(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        raw = []
        for _ in range(iterations):
            start.record(stream)
            y = fn()
            end.record(stream)
            end.synchronize()
            raw.append(start.elapsed_time(end))
            del y
        events = summarize(raw)
        _sync(device)
        # One warmed invocation, with its output still live at the peak.
        # Reserved growth is allocator state dependent; not a VRAM saving.
        alloc = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        y = fn()
        _sync(device)
        memory = {
            'allocated_before_bytes': alloc,
            'reserved_before_bytes': reserved,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
        }
        memory['incremental_peak_allocated_bytes'] = memory['peak_allocated_bytes'] - alloc
        memory['incremental_peak_reserved_bytes'] = memory['peak_reserved_bytes'] - reserved
    else:
        y = fn()
    _validate_output(y, reference, device)
    median_ms = wall_stats['median_ms']
    return {'first_call_wall_ms': first_ms, 'wall': wall_stats,
            'cuda_events': events, 'cuda_allocator': memory,
            'matrix_products_per_second': 1000 / median_ms,
            'logical_gemm_gflops': 2 * m * n * k / (median_ms * 1e6),
            'execution_error': first_error, 'total_error': total_error}


def _reference(a, w):
    return a.cpu().double() @ w.cpu().double().T


def _product(a, w):
    # Same rounded operand contract as the packed INT4 path. PyTorch
    # performs FP32 GEMM, not native low-precision tensor-core GEMM.
    with torch.autocast(device_type=a.device.type, enabled=False):
        return a.float() @ w.float().T


def _reconstructed_product(a, p, s, group, limit, dtype, decode):
    return _product(a, decode(p, s, group).clamp(-limit, limit).to(dtype))


def _case(workload, device, warmup, iterations, include_tuned):
    m, n, k, group = workload.m, workload.n, workload.k, workload.group
    dtype = DTYPES[workload.precision]
    rng = torch.Generator(device='cpu').manual_seed(workload.seed)
    a0 = torch.randn(m, k, generator=rng)
    w0 = torch.randn(n, k, generator=rng)
    a = a0.to(device=device, dtype=dtype)
    original = _reference(a0, w0)
    limit = torch.finfo(dtype).max
    dense = w0.clamp(-limit, limit).to(dtype)
    results = []

    def record(name, bits, fn, reference, resident, encoded, preparation_ms, tuner=None):
        row = _measure(fn, reference, original, device, warmup, iterations, m, n, k)
        row.update(method=name, bits=bits, resident_weight_bytes=resident,
                   encoded_weight_bytes=encoded, preparation_wall_ms=preparation_ms,
                   fp32_weight_bytes=4*n*k,
                   effective_encoded_bits_per_weight=8*encoded/(n*k),
                   tuning=[] if tuner is None else [asdict(r) for r in tuner.reports()])
        results.append(row)

    start = time.perf_counter_ns()
    wd = dense.to(device)
    _sync(device)
    prep = (time.perf_counter_ns() - start) / 1e6
    record('dense_rounded_cached', 32 if dtype == torch.float32 else 16,
           partial(_product, a, wd), _reference(a, dense),
           storage_bytes(wd), storage_bytes(wd), prep)
    del wd

    for bits, quantize, decode in (
        (8, quantize_grouped, lambda p, s, g: dequantize_grouped(p, s, g, backend='torch')),
        (4, quantize_int4, lambda p, s, g: dequantize_int4(p, s, k, g, backend='torch')),
    ):
        # Prepare codes on CPU consistently across compared execution paths.
        start = time.perf_counter_ns()
        pc, sc = quantize(w0, group, backend='torch')
        encoded = storage_bytes(pc, sc)
        rounded = decode(pc, sc, group).clamp(-limit, limit).to(dtype)
        ref = _reference(a, rounded)
        quant_ms = (time.perf_counter_ns() - start) / 1e6

        start = time.perf_counter_ns()
        cached = rounded.to(device)
        _sync(device)
        prep = (time.perf_counter_ns() - start) / 1e6
        record(f'int{bits}_decoded_cached', bits, partial(_product, a, cached),
               ref, storage_bytes(cached), encoded, prep)
        del cached

        start = time.perf_counter_ns()
        p, s = pc.to(device), sc.to(device)
        _sync(device)
        prep = (time.perf_counter_ns() - start) / 1e6

        record(f'int{bits}_reconstruct_each_call', bits,
               partial(_reconstructed_product, a, p, s, group, limit, dtype, decode),
               ref, encoded, encoded, prep)
        if bits == 4:
            record('int4_checked_torch', 4,
                   partial(int4_matmul, a, p, s, group, backend='torch'),
                   ref, encoded, encoded, prep)
            if device.type == 'cuda':
                record('int4_fixed_triton', 4,
                       partial(int4_matmul, a, p, s, group, backend='triton'),
                       ref, encoded, encoded, prep)
                if include_tuned:
                    tuner = Int4Autotuner()
                    record('int4_autotuned_triton', 4,
                           partial(int4_matmul, a, p, s, group, backend='triton', autotuner=tuner),
                           ref, encoded, encoded, prep, tuner)
        for row in results:
            if row['method'].startswith(f'int{bits}_'):
                # CPU preparation includes quantization, reference decode and
                # reference GEMM; deliberately not labeled quantization-only.
                row['cpu_quantized_reference_preparation_ms'] = quant_ms
        del p, s
    return {'workload': asdict(workload), 'methods': results}


def benchmark(workloads, *, device='cpu', warmup=3, iterations=10, include_tuned=False):
    if type(warmup) is not int or warmup < 1 or type(iterations) is not int or iterations < 1:
        raise ValueError('Positive integer warmup and iterations required')
    if not workloads:
        raise ValueError('At least one workload required')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda'):
        raise ValueError('Only CPU and NVIDIA CUDA are supported')
    if include_tuned and dev.type != 'cuda':
        raise ValueError('Autotuned benchmarking requires CUDA')
    gpu = None
    if dev.type == 'cpu':
        dev = torch.device('cpu')
    if dev.type == 'cuda':
        if not torch.cuda.is_available() or torch.version.cuda is None:
            raise RuntimeError('NVIDIA CUDA required; no CPU fallback')
        dev = torch.device('cuda', torch.cuda.current_device() if dev.index is None else dev.index)
        if torch.cuda.get_device_capability(dev)[0] < 8:
            raise RuntimeError('NVIDIA Ampere or newer required')
        import triton
        with torch.cuda.device(dev):
            if any(w.precision == 'bf16' for w in workloads) and not torch.cuda.is_bf16_supported():
                raise RuntimeError('BF16 unsupported on selected GPU')
        gpu = {'name': torch.cuda.get_device_name(dev),
               'capability': list(torch.cuda.get_device_capability(dev)),
               'triton': triton.__version__, 'cuda_runtime': torch.version.cuda}

    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.inference_mode():
            rows = [_case(w, dev, warmup, iterations, include_tuned) for w in workloads]
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    return {'schema_version': 1, 'device': str(dev), 'gpu': gpu,
            'torch': str(torch.__version__), 'python': platform.python_version(),
            'platform': platform.platform(), 'cpu_threads': torch.get_num_threads(),
            'warmup': warmup, 'iterations': iterations,
            'scope': 'synthetic checked GEMM wrappers; not end-to-end LLM inference',
            'fp32_matmul_precision': 'highest', 'tf32': False,
            'measurement_order': 'dense, int8 cached/reconstruct, int4 cached/reconstruct/checked/fused/tuned',
            'results': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--m', type=int, nargs='+', default=[1, 16])
    parser.add_argument('--n', type=int, default=64)
    parser.add_argument('--k', type=int, default=129)
    parser.add_argument('--groups', type=int, nargs='+', default=[32, 128])
    parser.add_argument('--precisions', nargs='+', choices=DTYPES, default=['fp32', 'fp16', 'bf16'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--autotune', action='store_true')
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    workloads = [Workload(m, args.n, args.k, g, p, args.seed)
                 for m in args.m for g in args.groups for p in args.precisions]
    report = benchmark(workloads, device=args.device, warmup=args.warmup,
                       iterations=args.iterations, include_tuned=args.autotune)
    data = json.dumps(report, indent=2, allow_nan=False)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(data + '\n', encoding='utf-8')
    print(f'Wrote {len(report["results"])} measured workloads to {args.output_json}')


if __name__ == '__main__':
    main()
