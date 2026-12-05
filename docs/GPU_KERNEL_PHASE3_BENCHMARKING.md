# Phase 3.8 — Quantized GEMM performance benchmark

Maintainer: Shahab Baloochi.

## Scope

This initial benchmark framework measures synthetic matrix products, not
model serving, speech processing or end-to-end LLM inference. All methods
use matched seeded inputs, the same rounding policy, FP32 output and a
CPU FP64 oracle of their actual rounded operands. The dense PyTorch path
is a reference, not an optimized native FP16/BF16 library baseline.
Quantized INT8 is reconstructed before PyTorch GEMM; no fused INT8 kernel
is claimed. INT4 and INT8 errors relative to uncompressed FP32 weights
are reported separately from execution error.

| Method | Resident weights | Timed path |
| --- | --- | --- |
| Dense rounded cached | Floating point | FP32 GEMM after operand casts |
| INT8/INT4 decoded cached | Floating point | FP32 GEMM after operand casts |
| INT8/INT4 reconstruct each call | Codes + scales | Decode, round, FP32 GEMM |
| INT4 checked torch | Packed + scales | Public input checks, decode, GEMM |
| INT4 fixed Triton | Packed + scales | Checked fused CUDA wrapper |
| INT4 autotuned Triton | Packed + scales | Checked wrapper, optional session |

The last two methods require NVIDIA Ampere+ and Triton. The tuned path is
opt-in; CPU execution cannot stand in for GPU measurements.

## Run

```bash
python -m neuroforge.quantized_benchmark --device cpu --m 1 16 --n 64 --k 129 \
  --groups 32 128 --precisions fp32 fp16 bf16 --warmup 3 --iterations 10 \
  --output-json outputs/quantized-cpu.json
# After successful GPU correctness and sanitizer checks:
python -m neuroforge.quantized_benchmark --device cuda --m 1 16 64 --n 896 --k 896 \
  --groups 32 128 --precisions fp32 fp16 bf16 --warmup 20 --iterations 100 \
  --autotune --output-json outputs/quantized-gpu.json
```

Record commit, clean working tree, driver, package freeze, GPU clocks and
load, and hardware conditions using the GPU validation protocol. This
framework records device, CUDA runtime, Triton, torch, Python, platform,
CPU thread count, shape, seed, precision and raw timings. Do not compare
a CI CPU run to a GPU run as a speedup. Run in an isolated process since
the benchmark temporarily changes global PyTorch FP32 precision settings
and resets CUDA allocator peaks. No production service should share it.

## Measurement protocol

- Prepare weights before timing. Record CPU quantized-reference preparation
  (quantization, decode, reference product) separately from device preparation.
- First-call wall time includes checks, allocation and potential JIT/tuning,
  but does not guarantee cold compiler caches or measure process startup.
- Validate the first and final outputs against FP64 using rtol=atol=2e-4.
  A mismatch stops the run, rather than producing a misleading result.
- Warm up and retain individual synchronized wall-clock timings, median,
  interpolated p95, min, max and mean. Logical GEMM GFLOP/s uses 2MNK
  operations divided by wall time; it does not count decode operations.
- CUDA events are sampled in a separate pass and can include host launch
  gaps or synchronization; they are not isolated kernel instruction timings.
- Measure one warmed call's allocator peak above the live baseline, with
  the output still allocated. Report allocated/reserved baselines, peaks
  and increments. These are PyTorch allocator statistics, not total VRAM.
  CPU memory fields and CUDA events are null on CPU.
- Report logical resident and encoded weight bytes separately, including
  scales and odd-width padding. Logical encoded bytes are not measured
  memory savings; cached decoded weights have floating-point residency.
- Retain the selected configuration and tuning trial/confirmation samples.
  The first tuned call can be costly because it builds a CPU FP64 oracle.
- Fixed method order is recorded. Repeat fresh-process runs in alternate
  workload orders and control hardware conditions before claiming speedups.

CI runs a small measured CPU smoke sweep and archives its JSON; this
validates report generation rather than ranking performance. For larger experiments use the matched-workload protocol.

## Application roadmap

After the numerical and performance infrastructure is validated, the
planned application is multimodal speech and text emotion recognition:
an acoustic branch for prosody/emotion, a speech-to-text branch for
language sentiment, and evaluation of their fusion. The phase 4.1 acoustic feature front end is a separate implementation;
classification and frozen encoder comparison are implemented separately; see the [research roadmap](ACCURACY_FIRST_ROADMAP.md) for subsequent phases. Current sentiment analysis uses
text; the custom kernels are not yet integrated into Qwen.

## Comparative reports

```bash
python -m neuroforge.quantized_benchmark_report outputs/quantized-cpu.json \
  --output-dir outputs/quantized-cpu-report
```

The report validates raw timing sample counts and recomputes summary
statistics before deriving within-workload wall-time ratios. It rejects
mixed CPU/CUDA metadata, duplicate workloads/methods, missing methods,
invalid timing samples and inconsistent storage/allocator fields. Ratios
compare each method to the dense rounded reference; fixed-to-tuned ratios
are reported only for measured CUDA tuned rows. They are descriptive and
not claims of statistically significant speedup. Each workload receives
separate latency and logical resident-weight storage PNGs. Raw JSON and
summary remain distinct. The CPU smoke report is generated by CI from
actual CPU measurements; GPU reports require explicit hardware execution.

## CPU validation evidence (reviewed 2026-12-01)

[CI 276](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46313884358)
passed 380 tests (110 skipped, 4 warnings) and measured six CPU workloads.
[CI 277](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46313902702)
passed 394 tests (110 skipped, 4 warnings), measured six CPU workloads and
successfully generated matched reports and plots. Both PRs 18 and 19
were merged on 2026-12-01. The main tree matched the CI 277 tested head.
[CPU report artifacts](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46313902702/artifacts/15330883599).
The report-integrity follow-up checks exact packed bytes, resident bytes,
allocated/reserved peaks and tuning-evidence presence, and preserves source
metadata. CPU parser fixtures with synthetic CUDA fields test validation
logic only; they are not measured GPU results. The follow-up passed [CI 287](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46695503809)
with 407 passing tests, 110 skips and 4 warnings. PR 20 is merged.

[Current validation evidence](VALIDATION_REPORT.md).
