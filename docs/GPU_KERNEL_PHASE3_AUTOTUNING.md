# Phase 3.7 — Packed INT4 kernel autotuning

Maintainer: Shahab Baloochi.

## Design

The phase 3.4 fixed launch remains the default: (BM, BN, BK) = (16, 32, 32),
4 warps and 2 pipeline stages. No automatic tuning occurs unless the caller
passes an Int4Autotuner session and explicitly requests the Triton backend.
CPU fallback is not a tuning result.

The bounded candidate set explores the following launch configurations:

| BM | BN | BK | Warps | Stages |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 32 | 32 | 4 | 2 (baseline) |
| 16 | 32 | 32 | 4 | 1 |
| 16 | 64 | 32 | 4 | 2 |
| 32 | 64 | 32 | 4 | 2 |
| 32 | 64 | 64 | 4 | 2 |
| 32 | 64 | 32 | 8 | 2 |
| 16 | 32 | 32 | 4 | 3 |

The fused kernel still decodes nibbles inside the tile, applies group scales,
rounds weights to the operand dtype and accumulates FP32. Masks protect
partial tiles. No native INT4 dot operation or changed packed format is
introduced.

## Selection and validation

1. Validate inputs using the existing public GEMM contract.
2. On a cache miss, reconstruct weights on CPU using the independent
   unpack/dequantize reference, round to the activation dtype, and calculate
   the reference product in FP64, then cast to FP32. Reject nonfinite reference
   output.
3. Launch each candidate and synchronize. Compare with the reference using
   rtol=2e-4 and atol=2e-4, matching existing INT4 GEMM tests.
4. Only valid candidates receive timing samples. Warm up three launches
   after the initial JIT launch, then take five CUDA-event samples, each
   averaging ten launches into reusable output storage.
5. Choose the smallest median among accepted configurations only if it is
   more than 3% faster than the fixed baseline. Otherwise keep the baseline.
   This margin is a simple noise guard, not a significance test.
6. Cache the selected configuration and immutable trial records. Re-launch
   the selected configuration to produce the returned tensor.

Resource-limit rejections from Triton are recorded. Numerical mismatches are
rejected. If the baseline fails, or if an unexpected CUDA/compilation error
occurs, tuning stops with an exception; it does not silently fall back.
Tuning is unsupported during CUDA graph capture. The CPU reference may use
substantial memory for large matrices; opt in for representative workloads
only. A cache hit skips reference generation and timing, but still goes
through normal input validation and layout handling.

## Use on an NVIDIA GPU

```python
import torch
from neuroforge.kernels.int4 import quantize_int4
from neuroforge.kernels.int4_autotune import Int4Autotuner
from neuroforge.kernels.mixed_precision import mixed_int4_matmul

a = torch.randn(17, 257, device="cuda", dtype=torch.float16)
w = torch.randn(65, 257, device="cuda")
p, s = quantize_int4(w, 32, backend="torch")
tuner = Int4Autotuner(max_entries=32)
y = mixed_int4_matmul(a, p, s, 32, precision="fp16",
                      backend="triton", autotuner=tuner)
for result in tuner.reports():
    print(result.key, result.selected)
    for trial in result.trials:
        print(trial.config, trial.status, trial.median_ms, trial.reason)
```

The example requires working CUDA and Triton; it is not an execution record.
The cache is per session, bounded LRU, process-local and keyed by GPU index,
model, capability, multiprocessor count, software versions, operand dtype,
M/N/K, effective group size and pointer alignment modulo 16. Clear it to
revalidate representative values or change measurement conditions. A cache
hit does not establish accuracy on every possible input. There is no global
cache or disk persistence.

## Verification

```bash
pytest -q tests/test_int4_autotune.py
NEUROFORGE_REQUIRE_GPU=1 pytest -q -rs tests/test_gpu_acceptance.py
```

CPU tests use synthetic timing samples explicitly to verify selection,
rejection, cache isolation, eviction, and opt-in contracts. They cannot
establish GPU speed or CUDA memory safety. GPU acceptance tests exercise
FP32/FP16/BF16 on odd dimensions and group tails. Follow the
[GPU protocol](GPU_VALIDATION.md) for Compute Sanitizer. Cold-start cost,
kernel-only timing, checked API latency and memory measurements must be
reported separately in phase 3.8. No measured improvement is claimed.

Triton API reference:
https://triton-lang.org/main/python-api/generated/triton.autotune.html
