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
kernel work is not yet integrated into the acoustic or Qwen model. No real
speech classifier, transcription, fusion or GPU acceleration is claimed.

## Recorded CPU evidence

[CI 297](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46707645121)
passed 447 tests (110 skipped, 4 warnings), including 40 acoustic tests;
combined acoustic line/branch coverage was 90%. PR 21 merged at
`b197d9eb8a341a69d1e3bdec0f75e82eae50827c`; its tree matched the tested head.
The fractional-lag and batched spectral follow-up requires separate CI.
New tests compare spectral results with scalar calculations and check a
noninteger pitch period, the maximum duration and CLI JSON. No measured
speedup or real-speech accuracy claim is made.
