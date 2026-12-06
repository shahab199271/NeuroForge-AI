# Consolidated validation report

Maintainer: Shahab Baloochi.

This is the current evidence register for NeuroForge AI. Historical phase
documents describe implementation contracts; their dated CI snapshots are
not current readiness claims. Use this report rather than repeating
device-specific status throughout the repository.

## Current verified snapshot — 6 December 2026

[CI #442](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47657604976) succeeded on `090aa45602bc43dd140643e73fe66a7d719e399b`; [PR #29](https://github.com/shahab199271/NeuroForge-AI/pull/29) merged as `ddaed99c90bbabfcc2b47d5707bcb714f4657036`.

| Evidence | Result |
| --- | --- |
| Full pytest suite | 767 passed, 0 failed, 112 skipped, 4 warnings |
| CI workflow and coverage gates | Passed |
| CPU-facing kernel coverage | 89.23% |
| Whole kernel coverage | 60.73% |
| Autotuning policy | 100% |
| Corpus import | 98.91% |
| Acoustic classifier, frozen encoder and comparison | 100% each |
| Dedicated stress and tuning tests | 104 passed |
| Matched diagnostic configurations | 48 |

Static inspection covered 38 source modules and 30 test modules. The latest revision validates training and distillation CLI arguments before model loading, widens Triton address indices before multiplication, and records allocator peaks per model CUDA device rather than implying a simultaneous aggregate peak. Index-width checks are static regression guards; multi-device tests use mocked counters. Neither constitutes new hardware acceptance evidence.

## Verified baseline — 5 December 2026

- [CI #381](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47515006483) — success.
- [PR #28](https://github.com/shahab199271/NeuroForge-AI/pull/28) — merged.
- Tested head: `ac2ccaf5672b6abc8751a8a61cbb203ad5d6a957`.
- Merge commit: `d8a74d88a01c74d5ef04f0c272d01837006ac96b`.
- Main tree matched the tested head.
- [Raw validation artifacts](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47515006483/artifacts/15930593871).

| Evidence | Result |
| --- | --- |
| Full pytest suite | 712 passed, 0 failed, 112 skipped, 5 warnings |
| Ruff / scoped strict Mypy / pip check | Passed |
| Hypothesis | 9 properties; 1,800 generated examples |
| Dedicated stress and tuning tests | 97 passed |
| Repeated numerical diagnostics | 48 passed, 2 skipped in each run; 144 identical diagnostic rows |
| CPU-facing kernel coverage | 89.23% |
| Whole kernel coverage | 60.73% |
| Autotuning policy | 100% |
| Acoustic front end | 71 tests passed |
| Dataset preparation | 27 tests passed |
| Acoustic classifier | 46 tests; 100% coverage |
| Frozen encoders and comparison | 49 tests; 100% coverage for each module |
| Corpus import | 52 tests; 98.91% coverage |
| Synthetic CPU benchmarks | 6 GEMM workloads; 6 acoustic workloads |
| Quantization diagnostics | 48 matched configurations |

Coverage combines statements and branches. The snapshot is specific to the
linked execution and is not a measurement of model accuracy.

## Hardware and model evidence

| Area | Evidence status |
| --- | --- |
| CPU | Regression, numerical diagnostics and synthetic benchmarks recorded above |
| NVIDIA CUDA / Triton | Dedicated device acceptance and Compute Sanitizer evidence not yet recorded |
| Full-size LoRA, QLoRA and distillation | Real-corpus training and held-out results not yet recorded |
| Speech emotion recognition | Synthetic fixtures and tiny architecture checks; real-corpus accuracy not yet recorded |
| Cross-corpus and multimodal model | Research roadmap |
| End-to-end acceleration and memory | Report only after matched quality and hardware experiments |

The [GPU validation protocol](GPU_VALIDATION.md) defines the eventual
hardware acceptance run, environment record, sanitizer checks and benchmark
methodology. This section is the single current status summary; historical
CI logs are preserved. No hardware run is inferred from implementation,
dependency installation or CPU coverage.

## Architecture revision — 5 December 2026

The architecture-cleanup change shares the prompt context protocol across
training, distillation, evaluation, benchmarking and the API. It adds
template-preservation tests and complete Python source compilation in CI.
The architecture revision passed [CI #391](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47537569588) on head `67782ea7267df8ebe3be1834f067f1f0906d3ab9`: 731 passed, 0 failed, 112 skipped, 4 warnings. All workflow steps and coverage gates passed. CPU-facing kernel coverage was 89.23%, whole kernel coverage 60.73%, and corpus importer coverage 98.91%. The earlier baseline is retained for historical comparison.

## Reporting template for the final experiment

Record the source commit, complete dependency environment, hardware,
model/data revision and license, split manifest digest, seed, calibration,
quality metrics and confidence intervals. For efficiency compare matched
full-precision and optimized candidates on the same inputs and hardware,
recording latency distributions, throughput, memory and quality loss.
Keep validation, test, synthetic and real-corpus results separately labeled.
