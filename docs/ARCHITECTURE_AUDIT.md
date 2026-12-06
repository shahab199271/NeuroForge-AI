# Phase 4.4c architecture review

Maintainer: Shahab Baloochi.

Review checkpoint: 2026-12-05; source head `8c2ef12773d5efae4aaa3d8b4154278e7e5f25ac` ([CI #397](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47540301411), success). This records static source inspection, not formal verification or independent hardware execution.

## Reviewed source modules (38/38)

- Language models (7): `__init__.py`, `core.py`, `train.py`, `distillation.py`, `evaluate.py`, `benchmark.py`, `api.py`.
- Speech (7): `acoustic_features.py`, `acoustic_benchmark.py`, `speech_dataset.py`, `corpus_import.py`, `acoustic_baseline.py`, `frozen_speech.py`, `speech_encoder_comparison.py`.
- Kernel laboratory (16): `kernels/__init__.py`, `ops.py`, `advanced.py`, `quantization.py`, `group_quantization.py`, `int4.py`, `int4_gemm.py`, `mixed_precision.py`, `triton_ops.py`, `advanced_triton.py`, `quantization_triton.py`, `group_quantization_triton.py`, `int4_triton.py`, `int4_gemm_triton.py`, `int4_autotune.py`, `error_analysis.py` (all paths after the first in this group are under `kernels/`).

Reviewed numerical scaling, tail masks, packed layouts, dtype and device checks, frozen teacher and encoders, leakage controls, tuning cache and independent error decomposition. Preserve public names unless there is a concrete compatibility or correctness reason to change them.

- Scientific reporting (8): `kernel_benchmark.py`, `advanced_benchmark.py`, `kernel_roofline.py`, `kernel_coverage.py`, `quantization_error_sweep.py`, `quantization_report.py`, `quantized_benchmark.py`, `quantized_benchmark_report.py`.

## Checkpoint 2026-12-05 (CI #399 passed)

All reporting sources inspected for measurement scope, roofline units, seed handling, storage accounting and coverage aggregation. Four test files inspected: `test_kernel_coverage.py`, `test_kernel_roofline.py`, `test_quantization_report.py`, `test_quantized_benchmark_report.py` (4/30). Coverage parser previously trusted aggregate totals and could accept impossible individual counts; validate exact integer counts and reconcile totals, with four regression cases. New CI required. Quantization report CLI shape/provenance and output overwrite behavior remain follow-up candidates.

## Follow-up candidates

- Acoustic benchmark exclusive output creation and regression tests landed on the reviewed branch; CI #397 passed.
- Concurrent first model load fixed with a lock around the cached loader; regression added. Training CLI validation remains to inspect.
- Examine 32-bit Triton index products against supported workload bounds; align with existing 64-bit grouped and packed kernel indexing where needed.
- Check benchmark device accounting for multi-device models; do not report single-device statistics as aggregate memory.
- Remove repetitive current hardware-status prose from module descriptions where it is redundant with the consolidated validation report.

## Remaining gates

- Static inspection of all 30 test modules in `PROJECT_MAP.md` is complete; follow-up candidates still require disposition.
- Resolve confirmed defects with targeted tests, refresh recorded CI snapshot, then require successful CI on the latest PR head before merge.
- Continue with real speech experiments according to `ACCURACY_FIRST_ROADMAP.md` only after review closure. Keep validation evidence centralized in `VALIDATION_REPORT.md`.

## Checkpoint 2026-12-05 (CI #404 passed)

Reviewed seven additional LLM test files: `test_core.py`, `test_training.py`, `test_distillation.py`, `test_evaluate.py`, `test_benchmark.py`, `test_api.py`, `test_integration_offline.py` (11/30 cumulative). Checked answer masking, independent FP64 loss/gradient oracle, invalid generation accounting, latency statistics, API contracts and offline adapter roundtrip. The API cache allowed concurrent first-load duplication; serialize cache access and add a concurrent regression. New CI required. Offline adapter roundtrip currently verifies shape, not identical logits; retain as a follow-up test improvement.

## Checkpoint 2026-12-06 (CI #409 passed)

Reviewed `test_acoustic_features.py`, `test_acoustic_benchmark.py`, and `test_speech_dataset.py` (14/30 cumulative). Checked analytical sine and silence references, scalar spectral comparisons, frame boundaries, deterministic workloads, timing units, speaker-disjoint splitting, duplicate waveform detection, anti-aliasing, integrity hashes and output preservation. No confirmed defect requiring a source change in these three suites. Existing tests use synthetic fixtures; they do not establish real-corpus accuracy. CI #409 passed on the preceding API fix head `46437a8`. Remaining 16 test modules and follow-up candidates still require review before merge.

## Checkpoint 2026-12-06 (CI #411 passed)

Reviewed `test_corpus_import.py`, `test_acoustic_baseline.py`, and `test_frozen_speech.py` (17/30 cumulative). Checked synthetic corpus inventories, provenance and checksum enforcement, actor-disjoint allocation, independent multiclass metric oracle, training-only scaling, validation tie-breaking, held-out audio exclusion, local checkpoint integrity, convolution geometry, pooling against NumPy, precision restoration and malformed encoder outputs. No confirmed source defect requiring a change in these suites. The emotion mapping tests derive expected labels from production constants; an independent literal mapping oracle would strengthen them. Tiny randomly initialized encoders and synthetic audio are not pretrained-model accuracy evidence. CI #411 passed on `dd862ab`; 13 test modules remain.

## Checkpoint 2026-12-06 (CI #413 passed)

Reviewed `test_gpu_kernels.py`, `test_advanced_kernels.py`, `test_int8_quantization.py`, and `test_group_quantization.py` (21/30 cumulative). Checked FP64 operator and gradient references, strided inputs, dtype and shape contracts, reduction boundaries, RoPE identities, quantization ties and adjacent floats, reserved codes, reconstruction bounds, group tails and channel axes. No confirmed source defect in these four suites. Randomized quantization comparisons permit one code of deviation and use the production torch backend as a secondary reference; literal tie cases and reconstruction bounds provide independent checks. GPU-specific cases are conditional, not evidence of hardware execution. CI #413 passed on `0b56a02`; nine test modules remain. Follow-up candidates remain open.

## Checkpoint 2026-12-06 (CI #415 passed)

Reviewed `test_int4.py`, `test_int4_gemm.py`, and `test_mixed_precision.py` (24/30 cumulative). Checked literal nibble encoding, reserved codes and padding, odd widths, group tails, rounding ties, reconstruction bounds, strided operands, matrix orientation (literal expected outputs 20 and 2), FP64 accumulation references, saturation, autocast isolation, forward AD rejection and adjacent representable activation limits. Mixed precision includes a seeded independent decoded-weight oracle; randomized INT4 GEMM uses production dequantization, so an independent packed-byte decoder would strengthen that reference. Some compatibility tests use unseeded random inputs. No confirmed source defect requiring a change in these three suites. CI #415 passed on `0caa19b`; six test modules and follow-up candidates remain. This is static review, not new hardware evidence.

## Checkpoint 2026-12-06 (CI #417 passed)

Reviewed `test_int4_autotune.py`, `test_error_analysis.py`, and `test_kernel_properties.py` (27/30 cumulative). Checked synthetic timing rejection, stable candidate selection, confirmation and concurrent cache isolation; literal error metrics, extreme binary64 ratios, storage accounting and deterministic sweep output; bounded deterministic Hypothesis cases with independent NumPy packed-byte decoding, FP64 GEMM and BF16 bit-rounding references. No confirmed source defect requiring a change in these suites. The CUDA diagnostic uses unseeded random operands; synthetic timings do not establish device performance. CI #417 passed on `0d18f1f`; remaining suites are `test_kernel_hardening.py`, `test_gpu_acceptance.py`, and `test_quantized_benchmark.py`. Follow-up candidates remain open. No new hardware execution performed.

## Checkpoint 2026-12-06 (CI #419 passed)

Reviewed `test_kernel_hardening.py`, `test_gpu_acceptance.py`, and `test_quantized_benchmark.py` (30/30 cumulative). Checked invalid dtype/shape/scale/padding contracts, seeded metamorphic sign and permutation checks, FP64 GEMM references, explicit opt-in GPU acceptance prerequisites, tuning cache reuse, latency percentile oracle, encoded/resident byte accounting, precision-state restoration and no silent CPU fallback. No confirmed source defect requiring a change in these three suites from static inspection. Some GEMM references share production unpack/dequantization; GPU operator comparisons share the torch implementation, so they are not fully independent. GPU acceptance was not executed in this review. [CI #419](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47610180117) passed on `57bdcd5`. All 38 source and 30 test modules have now received static inspection; follow-up candidates, documentation evidence and latest-head CI remain merge gates.

## Checkpoint 2026-12-06 (CI #421 passed on `6e99581`)

Confirmed supervised Training CLI accepts invalid numeric arguments before initialization. Reject nonpositive batch/accumulation, nonfinite or nonpositive epochs and learning rate, context length below two, and seeds outside NumPy's supported range. Added 11 offline regression cases checking rejection before initialization. Tokenizer-specific context fit remains enforced by the shared prompt builder. New CI required; distillation CLI and remaining follow-up candidates still need disposition.

## Checkpoint 2026-12-06 (CI #425 passed on `5b76490`)

Supervised Training CLI fix passed [CI #425](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47642006129). Distillation CLI had analogous gaps for nonfinite epochs, nonpositive or nonfinite learning rate, unsupported seeds and temperatures outside the FP32 loss contract. Validate these before importing training dependencies, with 12 offline regression cases. Source and test maintainer attribution remains Shahab Baloochi. New CI required. Triton indexing, multi-device memory accounting and documentation follow-ups remain open.

## Checkpoint 2026-12-06 — merged architecture revision

[CI #442](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47657604976) passed on `090aa456` (767 passed, 112 skipped, four warnings). PR #29 merged as `ddaed99c`. Triton program offsets in the basic, advanced and INT8 modules are widened before multiplication, with static regression checks. Benchmark synchronization and allocator peaks now cover model CUDA devices individually, with an offline mocked-device test. Further independent numerical oracle improvements are non-blocking research follow-ups; no new hardware execution or real-corpus accuracy is claimed. See VALIDATION_REPORT.md for evidence. Maintainer: Shahab Baloochi.

Maintainer attribution audit: all 38 source modules and all 30 test modules listed in PROJECT_MAP.md were individually checked at documentation head `2a21424`; each contains Shahab Baloochi in its header or package metadata. README and pyproject.toml also identify the maintainer. Upstream attribution remains unchanged.
