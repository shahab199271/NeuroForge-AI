# Project map

Maintainer: Shahab Baloochi.

The package uses descriptive snake_case module/function names and PascalCase
classes. Keep public names stable unless a migration is needed. Separate
reference implementations, device-specific kernels, experiment orchestration
and report generation. Use docstrings for mathematical contracts and
non-obvious implementation choices; keep generated data in ignored
`data/`, `outputs/` and `checkpoints/`.

## Source modules

All paths below are relative to `src/neuroforge/`.

| Domain | Module | Responsibility |
| --- | --- | --- |
| Package | `__init__.py` | Package metadata |
| Language models | `core.py` | Shared prompt protocol and inference |
| | `train.py` | Answer-only PEFT training |
| | `distillation.py` | Teacher–student loss and training |
| | `evaluate.py` | Sentiment quality evaluation |
| | `benchmark.py` | Single-request latency and memory |
| | `api.py` | Local text serving |
| Speech | `acoustic_features.py` | PCM and numerical acoustic features |
| | `acoustic_benchmark.py` | Acoustic processing performance |
| | `speech_dataset.py` | Resampling, split and waveform integrity |
| | `corpus_import.py` | RAVDESS and CREMA-D ingestion |
| | `acoustic_baseline.py` | Reference classifier and metrics |
| | `frozen_speech.py` | Offline frozen speech encoders |
| | `speech_encoder_comparison.py` | Matched representations and selection |
| Kernel lab | `kernels/__init__.py` | Public basic operator exports |
| | `kernels/ops.py` | Reference operators and backend dispatch |
| | `kernels/triton_ops.py` | Triton basic operators |
| | `kernels/advanced.py` | Residual normalization, RoPE, GEMM |
| | `kernels/advanced_triton.py` | Device-specific advanced operators |
| | `kernels/quantization.py` | Row-wise INT8 |
| | `kernels/quantization_triton.py` | INT8 device implementation |
| | `kernels/group_quantization.py` | Group/channel quantization |
| | `kernels/group_quantization_triton.py` | Group quantization device implementation |
| | `kernels/int4.py` | Packed INT4 contracts |
| | `kernels/int4_triton.py` | INT4 packing and quantization kernels |
| | `kernels/int4_gemm.py` | Checked packed GEMM interface |
| | `kernels/int4_gemm_triton.py` | Fused packed GEMM implementation |
| | `kernels/mixed_precision.py` | Operand precision policies |
| | `kernels/int4_autotune.py` | Tuning and cache policy |
| | `kernels/error_analysis.py` | Independent FP64 error decomposition |
| Scientific reporting | `kernel_benchmark.py` | Basic kernel measurements |
| | `advanced_benchmark.py` | Advanced operator measurements |
| | `kernel_roofline.py` | Analytical cost model |
| | `kernel_coverage.py` | Coverage evidence and gates |
| | `quantization_error_sweep.py` | Reproducible diagnostic sweep |
| | `quantization_report.py` | Error/storage plots |
| | `quantized_benchmark.py` | Matched quantized matrix products |
| | `quantized_benchmark_report.py` | Validated summaries and plots |

## Test suites

| Domain | Test module names (under `tests/`) |
| --- | --- |
| LLM & serving | `test_core.py`, `test_training.py`, `test_distillation.py`, `test_evaluate.py`, `test_benchmark.py`, `test_api.py`, `test_integration_offline.py` |
| Speech & corpus | `test_acoustic_features.py`, `test_acoustic_benchmark.py`, `test_speech_dataset.py`, `test_corpus_import.py`, `test_acoustic_baseline.py`, `test_frozen_speech.py` |
| Operators & quantization | `test_gpu_kernels.py`, `test_advanced_kernels.py`, `test_int8_quantization.py`, `test_group_quantization.py`, `test_int4.py`, `test_int4_gemm.py`, `test_mixed_precision.py`, `test_int4_autotune.py`, `test_error_analysis.py` |
| Independent validation | `test_kernel_properties.py`, `test_kernel_hardening.py`, `test_kernel_coverage.py`, `test_gpu_acceptance.py` |
| Scientific reports | `test_kernel_roofline.py`, `test_quantization_report.py`, `test_quantized_benchmark.py`, `test_quantized_benchmark_report.py` |

## Milestone history

| Phase | Scope | Pull requests |
| --- | --- | --- |
| 0 | LLM adaptation, distillation, evaluation, serving | Initial repository |
| 1–2 | Basic and advanced operators | [1](https://github.com/shahab199271/NeuroForge-AI/pull/1) |
| 3.1–3.4 | INT8, grouped quantization, INT4, fused GEMM | 2–7 |
| 3.5–3.6 | Mixed precision, error analysis, numerical validation | 8–14 |
| 3.7–3.8 | Autotuning, benchmark framework and evidence | 15–20 |
| 4.1 | Acoustic front end and precision/performance | 21–23 |
| 4.2 | Dataset preparation | 24 |
| 4.3 | Acoustic reference model | 25 |
| 4.4a | Frozen speech encoder comparison | 26 |
| 4.4b | Official corpus import and coverage | 27 |
| 4.4b+ | Balanced splitting and numerical hardening | 28 |
| Architecture cleanup | Shared prompt processing, documentation and source checks | Current revision |

[Pull request history](https://github.com/shahab199271/NeuroForge-AI/pulls?q=is%3Apr)
· [Validation report](VALIDATION_REPORT.md)
· [Accuracy-first roadmap](ACCURACY_FIRST_ROADMAP.md).

## Engineering practice

Keep formatting and naming consistent with surrounding code. Use explicit
data and shape contracts, avoid implicit device fallbacks for requested
accelerators, and test correctness independently of implementation.
Prefer focused, reviewable commits over repository-wide cosmetic renames.
CI compiles the complete Python tree, runs Ruff, executes the regression
suite and coverage gates, and captures the resolved environment.
