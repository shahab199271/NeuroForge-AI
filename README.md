<div align="center">

# NeuroForge AI

**LLM Compression · GPU Kernel Engineering · Numerical Computing**

Maintained by **Shahab Baloochi**

[![Python quality checks](https://github.com/shahab199271/NeuroForge-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shahab199271/NeuroForge-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](LICENSE)
[![Development status](https://img.shields.io/badge/Phase-4.4b%20development-2563EB?style=flat-square)](docs/GPU_KERNEL_STATUS.md)

**Core computing & model engineering**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-475569?style=flat-square)
![CUDA target](https://img.shields.io/badge/CUDA-target-4D7C0F?style=flat-square&logo=nvidia&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-B45309?style=flat-square&logo=huggingface&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-475569?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

**Scientific computing & validation**

![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-2563EB?style=flat-square&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-475569?style=flat-square)
![pytest](https://img.shields.io/badge/pytest-2563EB?style=flat-square&logo=pytest&logoColor=white)
![Hypothesis](https://img.shields.io/badge/Hypothesis-475569?style=flat-square)
![Coverage.py](https://img.shields.io/badge/Coverage.py-475569?style=flat-square)
![Mypy](https://img.shields.io/badge/Mypy-scoped-2563EB?style=flat-square)
![Ruff](https://img.shields.io/badge/Ruff-475569?style=flat-square&logo=ruff&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

</div>

### Engineering dashboard · Verified CPU snapshot

<sub>Evidence reviewed 2026-12-05 · CI #375 executed 2026-12-04 · Phase 4.4b</sub>

| Passing tests | Generated examples | CPU-facing coverage | Numerical configurations |
| :---: | :---: | :---: | :---: |
| **660** | **1,800** | **89.11%** | **48** |
| 0 failed · 110 skipped | 9 Hypothesis properties | Lines + branches | SciPy / Matplotlib |

**Autotuning policy coverage:** 100% · **Whole kernel coverage:** 60.74% · **Reproducibility:** two identical 144-row reports · **GPU runtime validation:** pending

[Verified CI #375](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47359161163) · [Scientific reports](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47359161163/artifacts/15854266479) · [Validation protocol](docs/KERNEL_ENGINEERING_VALIDATION.md)

<sub>Metrics are a recorded CPU CI snapshot, not live coverage or GPU benchmark results. Technology badges describe the implementation and engineering stack; CUDA/Triton runtime and sanitizer results are not yet verified.</sub>

---

**Fine-tune · Compress · Optimize · Benchmark · Deploy**

An open-source engineering project for **LLM compression, GPU kernel development and numerical validation**, with parameter-efficient fine-tuning, knowledge distillation, evaluation and local serving.

> **Project status — implementation, not benchmark claims.** LoRA/QLoRA training code and evaluation tooling are provided. A complete GPU training run, quantitative quality metrics, memory savings, and acceleration have **not yet been verified**. Do not report improvements without reproducing the experiments.

## Project at a glance

- **GPU kernel lab:** Triton RMSNorm, softmax, SwiGLU, RoPE, tiled GEMM and packed INT4 weight-only GEMM.
- **Model compression:** row-wise, grouped and per-channel INT8; packed INT4; explicit FP32/FP16/BF16 operand policies.
- **Numerical engineering:** independent NumPy FP64 references, property-based and metamorphic tests, stress workloads, error attribution and storage/error trade-offs.
- **LLM pipeline:** LoRA/QLoRA, teacher–student distillation, evaluation, benchmarking and FastAPI serving.
- **Acoustic front end (phase 4.1):** bounded PCM WAV loading, RMS, pitch heuristic, spectral centroid and log-mel features; reference classifier implemented; fusion planned.

### Verified CPU validation

[CI #375](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47359161163) ·
[merged PR #24](https://github.com/shahab199271/NeuroForge-AI/pull/24) ·
[validation reports](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47359161163/artifacts/15854266479)

| Evidence | Result |
| --- | ---: |
| Full pytest suite | 660 passed, 110 skipped, 0 failed |
| Hypothesis generated examples | 1,800 passed in the dedicated run |
| Repeated contract, stress and tuning policy tests | 97 passed |
| Autotuning policy coverage (lines + branches) | 100% |
| CPU-facing kernel coverage (lines + branches) | 89.11% |
| Whole kernel coverage (including GPU-only code) | 60.74% |
| Reproducibility | Two identical 144-row reports |
| SciPy/Matplotlib reporting | 48 matched configurations |
| Measured CPU benchmark smoke sweep | 6 workloads, 36 method rows, 12 plots |
| Acoustic benchmark smoke sweep | 6 synthetic workloads measured on CPU |
| Speech dataset preparation | 27 tests passed; 91% line/branch coverage |
| Acoustic reference classifier | 46 tests passed; 100% line/branch coverage |
| Frozen speech encoders | 49 tests passed; encoder 100%, comparison 100% line/branch coverage |
| Corpus import | 44 tests passed; 98.70% line/branch coverage |
| Acoustic front end (phase 4.1+) | 66 tests passed; 97% line/branch coverage |
| Ruff, scoped strict Mypy (recorded CI scope), pip check | Passed |

The CI run used CPU execution; skipped tests include GPU paths. Coverage
does not establish GPU correctness or performance. The kernel lab is not
yet integrated into Qwen. No measured GPU speedup is claimed.

## System design

```mermaid
flowchart LR
    A[IMDb reviews] --> B[Chat-format instructions]
    B --> C[Qwen2.5 0.5B Instruct]
    C --> D[LoRA or 4-bit QLoRA]
    D --> E[PEFT adapter]
    E --> F[Held-out evaluation]
    E --> G[Latency & memory benchmark]
    E --> H[FastAPI inference]
```

## Features

- **Real LLM fine-tuning:** optimize LoRA adapter parameters on sentiment instructions, instead of merely calling a hosted LLM API.
- **Optional QLoRA:** NF4 4-bit base-model loading for CUDA-compatible training environments.
- **Knowledge distillation:** frozen larger Qwen teacher + smaller LoRA student, temperature-scaled token KL and answer-only supervised loss.
- **Offline integration tests:** tiny randomly initialized teacher/student, gradient-flow checks and adapter save/reload.
- **Evaluation:** held-out IMDb test set, accuracy, macro-F1 and invalid-answer rate.
- **Benchmark:** warm-up, empirical p50/p90/p95/p99 single-request latency, cold model-load time, sequential requests/sec, GPU allocated/reserved memory and process RSS.
- **Serving:** local FastAPI endpoint with lazy model loading and typed requests.
- **Engineering:** Python package, tests, linting, GitHub Actions and Docker support.

## Technology stack and engineering tools

| Area | Tools and languages |
| --- | --- |
| Implementation | Python, Triton language, PyTorch |
| LLM adaptation | Hugging Face Transformers, PEFT, Accelerate, optional bitsandbytes |
| Numerical validation | NumPy FP64 references, PyTorch FP64 diagnostics, SciPy descriptive statistics, Matplotlib trade-off plots |
| Automated testing | pytest, Hypothesis property and metamorphic tests, pytest-cov / coverage.py, bounded stress tests |
| Quality and automation | Ruff, scoped Mypy checking, GitHub Actions, YAML, Bash |
| Serving and packaging | FastAPI, Pydantic, Uvicorn, setuptools, Docker |
| GPU target (runtime unverified) | NVIDIA CUDA, Triton JIT; Compute Sanitizer protocol |

**Executed in CI:** pytest, Hypothesis, NumPy, PyTorch CPU, pytest-cov / coverage.py, SciPy, Matplotlib, Ruff, scoped strict Mypy and pip check. GitHub Actions generated the linked reports. **GPU tools are not yet runtime-validated:** CUDA/Triton and NVIDIA Compute Sanitizer; Nsight profiling is planned. See [engineering validation](docs/KERNEL_ENGINEERING_VALIDATION.md) for reproducible commands and scope.

## Experimental GPU kernels

The kernel lab is an opt-in research implementation, separate from the Qwen
training and serving pipeline. PyTorch references support CPU execution;
Triton paths target NVIDIA Ampere or newer.

| Milestone | Implemented operators | Validation status |
| --- | --- | --- |
| 1 | RMSNorm, softmax, SwiGLU | CPU CI passed; GPU pending |
| 2 | Residual RMSNorm, split-half RoPE, tiled GEMM, roofline model | CPU CI passed; GPU pending |
| 3.1 | Row-wise symmetric INT8 quantization and reconstruction | CPU CI passed; GPU pending |
| 3.2 | Group-wise and per-channel INT8 | CPU CI passed; GPU pending |
| 3.3 | Packed signed INT4, odd-width padding, group scales | CPU CI passed; GPU pending |
| 3.4 | Fused packed INT4 weight-only GEMM, FP32 accumulation | CPU CI passed; GPU pending |
| 3.5 | Explicit FP32/FP16/BF16 operand policies, fixed FP32 accumulation | CPU CI passed; GPU pending |
| 3.6 | FP64 error decomposition and synthetic diagnostic sweep | CPU CI passed; GPU pending |
| 3.7 | Opt-in INT4 tile/warp/stage tuning, correctness gate and bounded LRU cache | CPU policy CI passed; GPU pending |
| 3.7+ | Reverse-order confirmation, output checks, cache invalidation and concurrent-access tests | CPU policy CI passed; GPU pending |
| 3.8 | Matched quantized GEMM benchmark, latency/error/storage/allocator reporting and plots | CPU CI passed; GPU pending |

The fused kernel decodes and scales weight tiles inside GEMM rather than
materializing a full decoded weight matrix. It uses floating-point dot
arithmetic, not native INT4 dot arithmetic. Public input checks may synchronize
CUDA; noncontiguous inputs may require copies. The kernel lab does not yet
replace Qwen modules. No GPU speedup, measured VRAM saving or model-quality
improvement is claimed.

- [Basic kernels](docs/GPU_KERNEL_PHASE1.md)
- [Advanced kernels and roofline](docs/GPU_KERNEL_PHASE2.md)
- [Row-wise INT8](docs/GPU_KERNEL_PHASE3_INT8.md)
- [Grouped INT8](docs/GPU_KERNEL_PHASE3_GROUPED.md)
- [Packed INT4](docs/GPU_KERNEL_PHASE3_INT4.md)
- [Fused INT4 GEMM](docs/GPU_KERNEL_PHASE3_INT4_GEMM.md)
- [Mixed precision policies](docs/GPU_KERNEL_PHASE3_MIXED_PRECISION.md)
- [Quantization error analysis](docs/GPU_KERNEL_PHASE3_ERROR_ANALYSIS.md)
- [Opt-in INT4 kernel autotuning](docs/GPU_KERNEL_PHASE3_AUTOTUNING.md)
- [GPU environment and validation protocol](docs/GPU_VALIDATION.md)
- [Capability and evidence register](docs/GPU_KERNEL_STATUS.md)

```bash
pytest -q -rs tests/test_gpu_kernels.py tests/test_advanced_kernels.py tests/test_kernel_roofline.py tests/test_int8_quantization.py tests/test_group_quantization.py tests/test_int4.py tests/test_int4_gemm.py tests/test_mixed_precision.py tests/test_error_analysis.py
# On a compatible CUDA/Triton installation:
python -m neuroforge.kernel_benchmark --dtype float16
python -m neuroforge.advanced_benchmark --dtype float16
```

The existing benchmark commands cover phases 1–2. The initial phase 3.8 [quantized benchmark framework](docs/GPU_KERNEL_PHASE3_BENCHMARKING.md)
compares matched dense, INT8 and INT4 paths. GPU results remain pending. For installation of the proposed
GPU validation stack, follow the validation protocol rather than installing
an arbitrary standalone Triton version.

Run numerical diagnostics with `python -m neuroforge.quantization_error_sweep`.
Phase 3.7 provides an opt-in tuning session with seven launch candidates,
CPU FP64 correctness checks and CUDA-event timing. Provisional winners
are checked again against the baseline before selection. Default fixed launch
is unchanged. See [autotuning](docs/GPU_KERNEL_PHASE3_AUTOTUNING.md).
Phase 3.7+ CPU validation is complete for the tested scope. See the
[readiness review](docs/GPU_KERNEL_STATUS.md#pre-phase-38-readiness-review-2026-11-29).
Phase 3.8 CPU smoke benchmarking and comparative reporting passed CI #277.
The report-integrity follow-up adds exact byte accounting and allocator checks;
its CI passed (#287). GPU acceptance and controlled GPU benchmarking remain pending.
The planned application after infrastructure validation is **multimodal
speech and text emotion recognition** (acoustic analysis + transcription
and text sentiment + fusion). Phase 4.1 introduces a local PCM WAV acoustic feature front end (fractional pitch and batched spectral implementation
validated in CI #347). The local reference classifier is implemented; pretrained comparison, transcription and fusion are under development. No real speech accuracy is measured. See [speech emotion roadmap](docs/SPEECH_EMOTION_PHASE4.md).
Phase 4.2 adds [local speech dataset preparation](docs/SPEECH_DATASET_PHASE42.md):
16 kHz anti-aliased resampling, deterministic speaker-disjoint splits,
exact duplicate-waveform rejection and audited manifest metadata. The
implementation passed CI #347; no real corpus is bundled or evaluated.
Phase 4.3 introduces a local acoustic classification baseline (CI #347 passed, merged PR #25).
Phase 4.4a introduces [offline frozen speech encoder comparison](docs/FROZEN_SPEECH_PHASE44.md) (CI #357 passed, merged PR #26): WavLM, HuBERT and wav2vec 2.0 families, temporal statistics pooling and acoustic fusion, with train-only scaling and validation-only selection.
See the [accuracy-first roadmap](docs/ACCURACY_FIRST_ROADMAP.md) for
validation-only model selection, pretrained speech candidates, held-out
and cross-corpus evaluation, fusion and quality-constrained optimization.

## Setup

Python 3.10+; a CUDA-capable GPU is recommended for training. Downloading the base model and IMDb dataset requires internet access.

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pytest -q
```

For CUDA-enabled QLoRA, install the optional dependency: `pip install -e '.[dev,qlora]'`.

## Train

```bash
# Genuine LoRA fine-tuning:
python -m neuroforge.train --output-dir outputs/qwen-lora --train-samples 2000 --eval-samples 300 --epochs 1

# 4-bit QLoRA (compatible NVIDIA CUDA):
python -m neuroforge.train --qlora --output-dir outputs/qwen-qlora --train-samples 2000 --eval-samples 300 --epochs 1
```

The training objective masks prompt tokens and optimizes only the assistant's target sentiment label. A stratified validation subset comes from the original IMDb training split. The IMDb test split is reserved for reporting.

## Teacher–student knowledge distillation

The larger teacher model is frozen; the smaller LoRA student is trained using temperature-scaled KL divergence on **answer token positions only**, blended with supervised cross-entropy. The script checks tokenizer vocabulary compatibility before training. Keep both model revisions and the same prompt protocol for fair comparisons. The CPU/GPU memory cost of *training with a teacher* is higher than serving the smaller student alone.

```bash
python -m neuroforge.distillation --teacher Qwen/Qwen2.5-1.5B-Instruct --student Qwen/Qwen2.5-0.5B-Instruct --output-dir outputs/distilled-student --train-samples 1000 --eval-samples 200
python -m neuroforge.evaluate --adapter outputs/distilled-student --output-json outputs/distilled_evaluation.json
```

The commands are not evidence of completed training. See [distillation protocol](docs/DISTILLATION.md).

## Evaluate and benchmark

```bash
python -m neuroforge.evaluate --test-samples 200 --output-json outputs/baseline_metrics.json
python -m neuroforge.evaluate --adapter outputs/qwen-lora --test-samples 200 --output-json outputs/lora_metrics.json
python -m neuroforge.benchmark --adapter outputs/qwen-lora --iterations 50 --warmup 10 --output-json outputs/lora_benchmark.json
# To compare 4-bit inference: add --load-in-4bit
```

These are *example commands*, not evidence of completed experiments. Record GPU, software versions, seed, dataset subset, batch size, model revision, adapter configuration, F1, latency and memory for each experiment. See [experimental protocol](docs/EXPERIMENTS.md) and [pre-results audit](docs/PRE_RELEASE_AUDIT.md).

## Local API

```bash
export NEUROFORGE_ADAPTER=outputs/qwen-lora
uvicorn neuroforge.api:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/analyze -H 'Content-Type: application/json' -d '{"text":"An unexpectedly delightful movie."}'
```

For a valid prediction, the API returns e.g. `{"sentiment":"positive","raw_output":"positive"}`; unexpected free-form responses return HTTP 422, not a fabricated classification. `GET /health` checks whether an adapter path is configured, not whether weights are actually loadable.

## Repository roadmap

1. Verify LoRA and QLoRA GPU training end-to-end with pinned versions and reproducible runs.
2. Compare FP16/BF16 against supported 4-bit inference and measure the accuracy–latency–memory trade-off.
3. Run the implemented teacher–student **knowledge distillation** pipeline on a suitable GPU, evaluate the resulting student, and compare with direct LoRA training. No GPU validation or empirical improvement is claimed.
4. Add additional model families, model/export formats, dashboards and deployment hardening.

## Responsible publication

This implementation is motivated by a prior DistilBERT / LLaMA API sentiment prototype. **The original notebook, its third-party pretrained artifacts, and its API credentials are not published here.** Do not commit API keys, model checkpoints, IMDb dataset copies, or private files. Models and datasets retain their respective upstream licences. The MIT licence applies only to the original code in this repository.

[Phase 4.4b: official speech corpus import](docs/REAL_SPEECH_CORPORA_PHASE44B.md) adds local RAVDESS and CREMA-D metadata preparation with license acknowledgement and completeness checks; CI #375 passed and PR #27 merged. No real-corpus accuracy has been measured.

[Phase 4.4b+ scientific hardening](docs/SCIENTIFIC_HARDENING_PHASE44B.md) introduces balanced RAVDESS actor strata, non-overwriting acoustic output and stable normalization/distillation contracts. Its CI is pending; the table above is the previous verified snapshot.
