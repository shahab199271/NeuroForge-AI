# Phase 4.1 — Acoustic front end

Maintainer: Shahab Baloochi.

## Purpose

This is the first application-facing step toward multimodal speech and text
emotion recognition. The front end converts bounded audio waveforms into
acoustic feature sequences. Features are measurements of a signal, not
emotion predictions, diagnoses, speaker identity or ground truth.

## Input and output contract

- Mono or stereo uncompressed signed 16-bit little-endian PCM WAV.
- Sample rates 8–48 kHz, duration greater than zero and at most 30 seconds.
- Stereo channels are averaged in floating point; phase cancellation is possible.
- Direct feature extraction accepts finite one-dimensional floating-point
  samples in [-1, 1]. No implicit clipping, resampling or gain normalization.
- Native-rate frames span approximately 40 ms with 20 ms hops. The last
  incomplete frame is zero-padded only for the spectral calculation.
  Time-domain measurements use valid samples; partial frames can have
  reduced spectral energy due to the window and padding.
- Frame-level RMS, sign-change fraction, power-weighted spectral centroid,
  40 natural-log mel-band powers and a heuristic pitch estimate.
- Pitch uses normalized autocorrelation of a mean-centered waveform, with
  a 60–400 Hz search range, minimum energy and correlation gates and a
  preference for the shortest strong periodic peak, with a parabolic
  fractional-lag refinement. It is not a robust
  speech voicing detector: harmonics, noise, creaky voice and mixed sources
  may cause errors. Missing pitch is JSON null, not zero.
- Spectral FFT and mel projections run in bounded blocks of up to 64 frames.
  This reduces repeated dispatches without changing the feature definition.
  Hann-windowed FFT powers are normalized by window energy, mel triangles
  by their discrete weight sum. Log floor is 1e-12. These features are not
  calibrated sound pressure levels. Native-rate mel grids have different
  upper frequencies; do not directly pool them across rates for training.

## Run locally

```bash
python -m neuroforge.acoustic_features sample.wav --output-json outputs/acoustic.json
pytest -q tests/test_acoustic_features.py
```

The feature CLI reads a local file and does not send audio to a service.
It writes features, not a copy of the input waveform. Do not commit
recordings containing personal information or dataset audio without
appropriate permissions.

## Validation scope

Deterministic tests cover PCM scaling, stereo downmix, unsupported formats,
truncated/empty/oversized inputs, finite-domain contracts, frame boundaries,
known sinusoidal frequencies, silence, constant signals, seeded noise and
gain/sign invariants. These are synthetic signal tests, not speech-emotion
accuracy measurements.

## Next stages

4.2: define a labeled speech manifest and a consistent sample-rate feature
pipeline, with speaker-disjoint train/validation/test splits and dataset
licence checks. 4.3: train and evaluate an acoustic classification baseline
using real labeled data, reporting macro-F1, unweighted average recall and
per-class errors. Then add speech-to-text, a compatible text-emotion branch
and a fusion model with missing-modality evaluation. Benchmark any integrated
compression/kernel changes against the unmodified model. Existing GPU
kernel work is separate from the speech and Qwen pipelines. The acoustic
reference classifier and frozen encoder comparison are implemented; transcription
and fusion are subsequent research stages.

## Recorded CPU evidence

[CI 297](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46707645121)
passed 447 tests (110 skipped, 4 warnings), including 40 acoustic tests;
combined acoustic line/branch coverage was 90%. PR 21 merged at
`b197d9eb8a341a69d1e3bdec0f75e82eae50827c`; its tree matched the tested head.
The fractional-lag and batched spectral follow-up passed [CI 304](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46718880965): 453 tests passed, 110 skipped, 4 warnings; 46 acoustic tests and 97% combined line/branch coverage. PR 22 merged at `98ae0f6a91d6bdb6786245681f659f6248a4b63b`; its tree matched the tested head.
New tests compare spectral results with scalar calculations and check a
noninteger pitch period, the maximum duration and CLI JSON. No measured
speedup or real-speech accuracy claim is made.

## Cross-stage audit follow-up

At 44.1 kHz, a 400 Hz sinusoid has a 110.25-sample period. Restricting the integer peak search to ceil(rate/400) can omit the true peak and select a roughly 200 Hz subharmonic. Likewise, floor(rate/60) can omit the nearest integer lag at the lower boundary. The revised search includes neighboring integer lags and retains fractional interpolation and bounded output. Regression tests cover both boundaries at five sample rates. This fixes a boundary-selection defect, not all octave or voicing errors in natural speech.

The acoustic benchmark uses generated harmonics plus deterministic bounded noise, not recorded speech. It measures first-call and warmed wall time, median and p95, real-time factor, frame throughput and pitch error against a known synthetic fundamental. Repeated outputs must agree. Timing excludes signal generation, comparison and JSON serialization; CPU timing is environment-dependent, with no speedup threshold. The report does not measure emotion recognition accuracy, whole-process peak memory or GPU acceleration.

```bash
python -m neuroforge.acoustic_benchmark --rates 8000 16000 48000 --seconds 0.25 1 --warmup 1 --iterations 3 --output-json outputs/acoustic-benchmark.json
```

This audit revision also tightens the INT4 autotuning measurement contract so mutable sample lists, nonnumeric or nonfinite timings, booleans, malformed results and invalid rejection reasons cannot enter the cache. [CI 316](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46723518467) passed 494 tests, 110 skipped, 4 warnings, including 66 acoustic tests (97% line/branch coverage), and measured six synthetic acoustic CPU workloads. PR 23 merged at `264b3f638267dd40f98dc29d1a0dcfc08ffc5a28`; main matched the tested tree. See the [CI artifact](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46723518467/artifacts/15529476517). Phase 4.2 introduces [speech dataset preparation](SPEECH_DATASET_PHASE42.md), merged in PR 24.

[Current validation evidence](VALIDATION_REPORT.md).
