# Phase 4.4c architecture review

Maintainer: Shahab Baloochi.

Review checkpoint: 2026-12-05; source head `8c2ef12773d5efae4aaa3d8b4154278e7e5f25ac` ([CI #397](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47540301411), success). This records static source inspection, not formal verification or independent hardware execution.

## Reviewed source modules (30/38)

- Language models (7): `__init__.py`, `core.py`, `train.py`, `distillation.py`, `evaluate.py`, `benchmark.py`, `api.py`.
- Speech (7): `acoustic_features.py`, `acoustic_benchmark.py`, `speech_dataset.py`, `corpus_import.py`, `acoustic_baseline.py`, `frozen_speech.py`, `speech_encoder_comparison.py`.
- Kernel laboratory (16): `kernels/__init__.py`, `ops.py`, `advanced.py`, `quantization.py`, `group_quantization.py`, `int4.py`, `int4_gemm.py`, `mixed_precision.py`, `triton_ops.py`, `advanced_triton.py`, `quantization_triton.py`, `group_quantization_triton.py`, `int4_triton.py`, `int4_gemm_triton.py`, `int4_autotune.py`, `error_analysis.py` (all paths after the first in this group are under `kernels/`).

Reviewed numerical scaling, tail masks, packed layouts, dtype and device checks, frozen teacher and encoders, leakage controls, tuning cache and independent error decomposition. Preserve public names unless there is a concrete compatibility or correctness reason to change them.

## Follow-up candidates

- Acoustic benchmark exclusive output creation and regression tests landed on the reviewed branch; CI #397 passed.
- Check concurrent first model load in API and training CLI validation; add focused regression tests for confirmed defects.
- Examine 32-bit Triton index products against supported workload bounds; align with existing 64-bit grouped and packed kernel indexing where needed.
- Check benchmark device accounting for multi-device models; do not report single-device statistics as aggregate memory.
- Remove repetitive current hardware-status prose from module descriptions where it is redundant with the consolidated validation report.

## Remaining gates

- Inspect all eight scientific reporting modules and all 30 test modules listed in `PROJECT_MAP.md`; record actual coverage of the review, not just CI success.
- Resolve confirmed defects with targeted tests, refresh recorded CI snapshot, then require successful CI on the latest PR head before merge.
- Continue with real speech experiments according to `ACCURACY_FIRST_ROADMAP.md` only after review closure. Keep validation evidence centralized in `VALIDATION_REPORT.md`.
