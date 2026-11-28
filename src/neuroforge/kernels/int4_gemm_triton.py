# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Tiled fused INT4 decode, scale and GEMM; no full decoded weight buffer."""
import torch
import triton
import triton.language as tl

from .int4 import dequantize_int4
from .int4_autotune import BASELINE, Int4Autotuner, KernelConfig, Trial, TuningKey


@triton.jit
def _gemm(A, P, S, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          W: tl.constexpr, G: tl.constexpr, SIZE: tl.constexpr, LIMIT: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    n = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK).to(tl.int64)
    acc = tl.zeros((BM, BN), tl.float32)
    for t in range(tl.cdiv(K, BK)):
        q = t * BK + k
        a = tl.load(A + m[:, None] * K + q[None, :],
                    (m[:, None] < M) & (q[None, :] < K), other=0)
        mask = (q[:, None] < K) & (n[None, :] < N)
        byte = tl.load(P + n[None, :] * W + q[:, None] // 2,
                       mask, other=0).to(tl.int32)
        nibble = (byte >> ((q[:, None] % 2) * 4).to(tl.int32)) & 15
        code = tl.where(nibble >= 8, nibble - 16, nibble).to(tl.float32)
        scale = tl.load(S + n[None, :] * G + q[:, None] // SIZE,
                        mask, other=0).to(tl.float32)
        weight = tl.minimum(tl.maximum(code * scale, -LIMIT), LIMIT)
        b = weight.to(A.dtype.element_ty)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(C + m[:, None] * N + n[None, :], acc,
             (m[:, None] < M) & (n[None, :] < N))


def _launch(a, packed, scales, c, size, limit, config: KernelConfig) -> None:
    m, k = a.shape
    n, w = packed.shape
    bm, bn, bk = config.block_m, config.block_n, config.block_k
    _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        a, packed, scales, c, m, n, k, w, scales.shape[1], size, limit,
        bm, bn, bk, num_warps=config.num_warps, num_stages=config.num_stages,
    )


def _key(a, packed, scales, size) -> TuningKey:
    props = torch.cuda.get_device_properties(a.device)
    m, k = a.shape
    return TuningKey(
        device_index=torch.cuda.current_device(), device_name=props.name,
        capability=(props.major, props.minor), multiprocessors=props.multi_processor_count,
        torch_version=str(torch.__version__), cuda_version=str(torch.version.cuda),
        triton_version=str(triton.__version__), dtype=str(a.dtype),
        m=m, n=packed.shape[0], k=k, group_size=size,
        alignment=(a.data_ptr() % 16, packed.data_ptr() % 16, scales.data_ptr() % 16),
    )


def _measure_factory(a, packed, scales, c, size, limit):
    """Cold CPU oracle and warmed CUDA-stream timing (including launch gaps)."""
    from triton.runtime.errors import OutOfResources
    # Decode on CPU independently of the fused Triton implementation and use
    # FP64 products of the rounded operands. This is intentionally expensive
    # and only used on a cache miss, not on ordinary inference.
    weights = dequantize_int4(packed.cpu(), scales.cpu(), a.shape[1], size,
                             backend='torch').clamp(-limit, limit).to(a.dtype)
    reference = (a.cpu().double() @ weights.double().T).float()
    if not bool(torch.isfinite(reference).all()):
        raise ValueError('Autotuning requires a finite FP32 reference output')
    stream = torch.cuda.current_stream(a.device)

    def measure(config: KernelConfig) -> Trial:
        try:
            # Poison output outside timing: a partial write must not inherit
            # a valid element from an earlier candidate or uninitialized memory.
            c.fill_(float('nan'))
            _launch(a, packed, scales, c, size, limit, config)
            stream.synchronize()
            actual = c.cpu()
            try:
                torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-4)
            except AssertionError:
                return Trial(config, 'numerical_mismatch', reason='FP64 operand oracle mismatch')
            # Exclude first launch/JIT and CPU transfers. Reuse output storage
            # and time ten launches per sample, five samples per candidate.
            for _ in range(3):
                _launch(a, packed, scales, c, size, limit, config)
            stream.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            samples = []
            for _ in range(5):
                start.record(stream)
                for _ in range(10):
                    _launch(a, packed, scales, c, size, limit, config)
                stop.record(stream)
                stop.synchronize()
                samples.append(start.elapsed_time(stop) / 10)
            # Recheck the final timed output. Do not retain timings for a
            # candidate whose result changed during repeated execution.
            try:
                torch.testing.assert_close(c.cpu(), reference, rtol=2e-4, atol=2e-4)
            except AssertionError:
                return Trial(config, 'numerical_mismatch', reason='Post-timing oracle mismatch')
            return Trial(config, 'accepted', tuple(samples))
        except OutOfResources as exc:
            # Compilation/launch resource limits may reject a tile. Never
            # swallow arbitrary CUDA errors, illegal accesses or OOM failures.
            return Trial(config, 'resource_limit', reason=str(exc))

    return measure


def run_matmul(a: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor,
               size: int, limit: float, *,
               autotuner: Int4Autotuner | None = None) -> torch.Tensor:
    a, packed, scales = a.contiguous(), packed.contiguous(), scales.contiguous()
    m, _ = a.shape
    n = packed.shape[0]
    c = torch.empty((m, n), dtype=torch.float32, device=a.device)
    with torch.cuda.device(a.device):
        config = BASELINE
        if autotuner is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('INT4 autotuning is not supported during CUDA graph capture')
            key = _key(a, packed, scales, size)
            # Delay constructing the CPU oracle until resolve actually misses.
            measure = None

            def trial(candidate: KernelConfig) -> Trial:
                nonlocal measure
                if measure is None:
                    measure = _measure_factory(a, packed, scales, c, size, limit)
                return measure(candidate)

            config = autotuner.resolve(key, trial).selected
        _launch(a, packed, scales, c, size, limit, config)
    return c
