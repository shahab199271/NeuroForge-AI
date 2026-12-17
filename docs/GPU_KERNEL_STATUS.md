# Numerical kernel capability register

Maintainer: Shahab Baloochi.

This document indexes the implemented numerical operators and their
technical contracts. Current execution evidence is maintained in the
[consolidated validation report](VALIDATION_REPORT.md).

| Phase | Capability | Technical specification |
| --- | --- | --- |
| 1 | RMSNorm, softmax, SwiGLU | [Basic operators](GPU_KERNEL_PHASE1.md) |
| 2 | Residual RMSNorm, split-half RoPE, tiled GEMM, roofline model | [Advanced operators](GPU_KERNEL_PHASE2.md) |
| 3.1 | Row-wise INT8 | [INT8](GPU_KERNEL_PHASE3_INT8.md) |
| 3.2 | Group/channel INT8 | [Grouped INT8](GPU_KERNEL_PHASE3_GROUPED.md) |
| 3.3 | Packed INT4 | [INT4](GPU_KERNEL_PHASE3_INT4.md) |
| 3.4 | Fused packed weight-only GEMM | [INT4 GEMM](GPU_KERNEL_PHASE3_INT4_GEMM.md) |
| 3.5 | Mixed-precision operand policies | [Mixed precision](GPU_KERNEL_PHASE3_MIXED_PRECISION.md) |
| 3.6 | FP64 error decomposition and diagnostics | [Error analysis](GPU_KERNEL_PHASE3_ERROR_ANALYSIS.md) |
| 3.7 | Correctness-gated autotuning and bounded cache | [Autotuning](GPU_KERNEL_PHASE3_AUTOTUNING.md) |
| 3.8 | Matched timing, storage and error reports | [Benchmarking](GPU_KERNEL_PHASE3_BENCHMARKING.md) |
| 4.4b+ | Scaled normalization, numerical hardening | [Scientific hardening](SCIENTIFIC_HARDENING_PHASE44B.md) |

## Shared contracts

- INT8 codes are in [-127,127]; -128 is reserved.
- INT4 codes are in [-7,7]; -8 is reserved. Low nibble precedes high nibble,
  with zero high-nibble padding for odd widths.
- Group scales are FP32, symmetric max-absolute, with a normal FP32 floor
  and scale 1 for zero groups. Rounding ties go away from zero.
- Group sizes and original widths are required metadata. Groups do not
  cross row boundaries.
- Packed GEMM consumes [M,K] activations, [N,ceil(K/2)] weights and
  [N,ceil(K/group_size)] scales; reconstructed weights are rounded to the
  activation dtype, and the result is FP32. Final accumulation can overflow.
- Checked inference APIs may allocate temporary masks or layout copies and
  synchronize the device. Packed INT4 and bitsandbytes NF4 are distinct
  formats. The kernel lab is separate from the model adaptation pipeline.
- The autotuner checks candidates against a CPU FP64 oracle, requires
  confirmation of provisional improvements and retains a bounded cache.
  The fixed launch remains the default.

## Evidence history

The original milestone-by-milestone register, including dated CI links and
historical coverage values, is preserved at
[the PR 28 baseline](https://github.com/shahab199271/NeuroForge-AI/blob/d8a74d88a01c74d5ef04f0c272d01837006ac96b/docs/GPU_KERNEL_STATUS.md).

See [engineering validation](KERNEL_ENGINEERING_VALIDATION.md),
[hardware procedure](GPU_VALIDATION.md) and [project map](PROJECT_MAP.md).
