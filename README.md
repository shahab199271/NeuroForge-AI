<div align="center">

# NeuroForge AI

**Model Adaptation · GPU Kernel Engineering · Multimodal Emotion Research**

Maintained by **Shahab Alaedin Baloochi (Shahab Baloochi)**

[![Python quality checks](https://github.com/shahab199271/NeuroForge-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/shahab199271/NeuroForge-AI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](LICENSE)
[![Development status](https://img.shields.io/badge/Phase-4.12-2563EB?style=flat-square)](docs/ACCURACY_FIRST_ROADMAP.md)

**Core computing & model engineering**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Triton](https://img.shields.io/badge/Triton-475569?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-target-4D7C0F?style=flat-square&logo=nvidia&logoColor=white)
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

## Overview

NeuroForge AI is a scientific AI engineering project that connects
parameter-efficient language-model adaptation, numerical kernel research,
and speech emotion classification. The long-term goal is accurate
multimodal speech-and-text recognition, followed by quality-constrained
compression and deployment.

### Engineering dashboard

Latest completed reference: **[CI #654](https://github.com/shahab199271/NeuroForge-AI/actions/runs/49923178458)** — 907 passed, 112 skipped, zero failures. GPU/corpus results are not yet measured.

Historical engineering snapshot: **CI #442 · 6 December 2026**

| Passing tests | Numerical property examples | CPU-facing kernel coverage | Matched configurations |
| :---: | :---: | :---: | :---: |
| **767** | **1,800** | **89.23%** | **48** |

| Acoustic classifier | Frozen speech encoder | Encoder comparison | Corpus importer | Autotuning policy |
| :---: | :---: | :---: | :---: | :---: |
| **100%** | **100%** | **100%** | **98.91%** | **100%** |

Coverage measures executed statements and branches, not prediction accuracy.
[Validation report](docs/VALIDATION_REPORT.md) ·
[CI #442](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47657604976)

## Architecture

```mermaid
flowchart TD
    A["Text / IMDb"] --> B["LLM adaptation: LoRA / QLoRA / distillation"]
    C["Labeled speech"] --> D["Audited 16 kHz audio and speaker splits"]
    D --> E["Acoustic features"]
    D --> F["WavLM / HuBERT / wav2vec 2.0"]
    E --> G["Speech classification and validation"]
    F --> G
    B --> H["Evaluation and serving"]
    G --> I["Speech + text fusion and freeze"]
    I --> J["Validation-only compression and precision comparison"]
    K["Numerical kernel and quantization lab"] -. integration roadmap .-> J
```

Solid connections describe implemented workflows; dotted connections
describe the research roadmap. Local corpus and pretrained model inputs
must be supplied separately.

## Research and engineering modules

| Track | Implemented capabilities | Technical guide |
| --- | --- | --- |
| LLM adaptation | Chat-format prompt processing, answer-only loss, LoRA, QLoRA, teacher–student distillation | [Distillation](docs/DISTILLATION.md) |
| Neural operators | RMSNorm, residual RMSNorm, softmax, SwiGLU, RoPE, tiled GEMM | [Phase 1](docs/GPU_KERNEL_PHASE1.md) · [Phase 2](docs/GPU_KERNEL_PHASE2.md) |
| Compression | Row/group/channel INT8, packed INT4, fused weight-only GEMM, FP32 accumulation, mixed precision | [Kernel register](docs/GPU_KERNEL_STATUS.md) |
| Kernel tuning | Correctness-gated autotuning, bounded cache, FP64 error analysis, matched benchmarks | [Autotuning](docs/GPU_KERNEL_PHASE3_AUTOTUNING.md) · [Benchmarking](docs/GPU_KERNEL_PHASE3_BENCHMARKING.md) |
| Speech processing | PCM WAV, pitch, RMS, FFT, log-mel, anti-aliased resampling | [Acoustic front end](docs/SPEECH_EMOTION_PHASE4.md) |
| Dataset engineering | Speaker-isolated splits, balanced RAVDESS actor strata, corpus provenance, waveform hashes, CREMA-D import | [Corpus protocol](docs/REAL_SPEECH_CORPORA_PHASE44B.md) |
| Speech classification | 261-feature reference model, frozen encoders, statistical pooling and acoustic fusion, validation-only comparison | [Encoder comparison](docs/FROZEN_SPEECH_PHASE44.md) |
| Serving | Typed FastAPI text-sentiment endpoint, local PEFT adapter, serialized inference | [Project map](docs/PROJECT_MAP.md) |

The fused INT4 implementation decodes weight tiles inside GEMM and uses
floating-point dot arithmetic. Its packed format is distinct from NF4.
The numerical laboratory is separate from the model pipeline.

## Technology stack

| Area | Tools |
| --- | --- |
| Model development | PyTorch, Transformers, PEFT, Accelerate, scikit-learn |
| GPU programming | Triton, NVIDIA CUDA, optional bitsandbytes |
| Scientific computing | NumPy, SciPy, Matplotlib |
| Testing and quality | pytest, Hypothesis, Coverage.py, Ruff, Mypy (scoped) |
| Deployment | FastAPI, Pydantic, Uvicorn, Docker |
| Automation | GitHub Actions, Python, YAML, Bash |

## Getting started

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
pytest -q
```

For QLoRA add the `qlora` extra in a compatible CUDA environment.

### GPU speech experiments

Activate an existing compatible CUDA/ROCm PyTorch environment first. From the repository directory:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m neuroforge.gpu_preflight --device cuda:0
```

See the [complete offline GPU runbook](docs/PHASE411_MULTIMODAL_GPU.md) for speaker-disjoint RAVDESS and CREMA-D, local model snapshots, independent freeze digests, and held-out evaluation. See the [development-only deployment comparison](docs/PHASE412_DEPLOYMENT_COMPARISON.md) for distillation, CPU dynamic INT8 and GPU FP16/BF16. These methods require real local datasets, model weights, and hardware; CPU CI does not certify GPU accuracy or latency.

### Language-model adaptation

```bash
python -m neuroforge.train --output-dir outputs/qwen-lora \
  --train-samples 2000 --eval-samples 300 --epochs 1
python -m neuroforge.evaluate --adapter outputs/qwen-lora \
  --output-json outputs/lora_metrics.json
python -m neuroforge.benchmark --adapter outputs/qwen-lora \
  --iterations 50 --warmup 10 --output-json outputs/lora_benchmark.json
```

The shared prompt protocol reserves a label-independent answer budget and
preserves the full chat template when shortening long reviews. Use the same
`--max-length` during training, distillation, evaluation and benchmarking
(default 384 total tokens). Set `NEUROFORGE_MAX_LENGTH` for the local API
when using a different training context. Re-evaluate historical checkpoints
under their recorded prompt protocol before making comparisons.

### Speech emotion research

Obtain the corpus under its original license and prepare a local manifest:

```bash
python -m neuroforge.corpus_import --corpus ravdess \
  --root data/ravdess --source-version zenodo-1188976 \
  --acknowledge-license --seed 42 --output-json outputs/ravdess-prepared.json
python -m neuroforge.acoustic_baseline outputs/ravdess-prepared.json \
  --root data/ravdess --output-json outputs/ravdess-baseline-validation.json
python -m neuroforge.speech_encoder_comparison outputs/ravdess-prepared.json \
  --root data/ravdess --models checkpoints/wavlm checkpoints/hubert checkpoints/wav2vec2 \
  --output-json outputs/ravdess-frozen-validation.json
```

Three compatible local encoder snapshots enable 13 representation candidates.
Select by validation macro-F1 and unweighted average recall (UAR);
freeze the protocol before evaluating held-out speakers.
Keep validation reports, manifest hashes and local encoder snapshot identifiers
with each experiment. Do not use held-out scores to select representations or
regularization settings.

### Local API

```bash
export NEUROFORGE_ADAPTER=outputs/qwen-lora
uvicorn neuroforge.api:app --host 127.0.0.1 --port 8000
curl -X POST http://127.0.0.1:8000/analyze \
  -H 'Content-Type: application/json' -d '{"text":"An unexpectedly delightful movie."}'
```

`GET /health` reports adapter configuration. `POST /analyze` returns a
strict positive/negative sentiment label or an explicit error.

## Project navigation

- [Source modules, test suites and milestone map](docs/PROJECT_MAP.md)
- [Accuracy-first research roadmap](docs/ACCURACY_FIRST_ROADMAP.md)
- [Scientific and numerical hardening](docs/SCIENTIFIC_HARDENING_PHASE44B.md)
- [Consolidated validation report](docs/VALIDATION_REPORT.md)
- [Hardware validation protocol](docs/GPU_VALIDATION.md)
- [Experimental methodology](docs/EXPERIMENTS.md)

Example commands describe the available implementation. Measured results,
coverage, experiment scope and hardware evidence are maintained in the
[consolidated validation report](docs/VALIDATION_REPORT.md).

## License and provenance

The original repository code is released under the [MIT License](LICENSE).
Models and datasets retain their upstream terms; RAVDESS is non-commercial
research data under CC BY-NC-SA 4.0. Do not commit credentials, private
recordings, corpus copies or model checkpoints. See [provenance](docs/ORIGIN.md) and [maintainer attribution](AUTHORS.md).

Maintained by **Shahab Baloochi**.
