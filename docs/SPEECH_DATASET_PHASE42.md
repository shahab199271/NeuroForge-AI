# Phase 4.2 — Speech dataset engineering

Maintainer: Shahab Baloochi.

## Input and data provenance

Provide a local, legally obtained, labeled speech corpus. Keep original
recordings, manifests, prepared metadata and any later features outside
version control (for example under the ignored `data/` and `outputs/`
directories). Before use, record the corpus version, official source,
license, consent/usage restrictions, emotion-label definitions and
speaker-ID scheme in a separate local dataset card. No corpus is bundled
or automatically downloaded, and this tool does not verify its license.

Input JSONL: one utterance per line, UTF-8. Example schema (invented IDs;
not real dataset records):

```json
{"utterance_id":"utt-001","speaker_id":"speaker-001","audio_path":"speaker-001/001.wav","emotion":"happy"}
```

Allowed labels: angry, calm, disgust, fearful, happy, neutral, sad,
surprised. Map corpus labels explicitly before preparation; do not infer
labels from pitch or automatically merge classes. Speaker identifiers must
refer to the same person consistently across recordings. For multiple
corpora, reconcile shared speakers before combining them.

WAV input follows Phase 4.1 limits: mono/stereo PCM16, 8–48 kHz,
nonempty, up to 30 seconds. Only relative WAV paths inside the supplied
root are allowed, including after resolving symlinks.

## Preparation and split policy

1. Validate utterance IDs, paths, labels and speaker IDs.
2. Use a complete explicit train/validation/test assignment, or rank
   speaker IDs by seeded SHA-256 and allocate approximately 70/15/15 by
   speaker count (at least one per partition). Assignment does not depend
   on input row order. It is not guaranteed to balance classes.
3. Reject speaker overlap, duplicate IDs, resolved paths and identical
   decoded mono or standardized waveforms anywhere in the corpus.
   This does not detect near-duplicates, transformed copies, or a person
   using multiple IDs. Review the corpus for these separately.
4. Decode, downmix and resample to 16 kHz using SciPy polyphase FIR
   filtering (Kaiser beta 5, zero extension). Keep the ceil-length
   convention. If interpolation overshoots full scale, uniformly attenuate
   the waveform to prevent clipping and record the applied gain.
5. Produce a metadata-only audited JSON report with source and
   standardized waveform SHA-256, rate, length, duration, split counts,
   missing labels and NumPy/SciPy versions. No source audio is modified.
   All labels must occur in training. Missing validation/test classes
   are reported; do not claim class-complete evaluation when they occur.

The split is frozen before training and model selection. Use validation
for tuning and keep the test partition independent. Do not select the
best random seed based on test results.

## Run

```bash
pip install -e '.[speech]'
python -m neuroforge.speech_dataset data/manifest.jsonl \
  --root data/speech --seed 42 --output-json outputs/speech-manifest.json
pytest -q tests/test_speech_dataset.py
```

The output must be a new .json file; existing files are not overwritten.
For future feature extraction, call `load_prepared_audio(row, root)` to
re-read the source, verify both recorded hashes and resampling metadata,
and pass the standardized waveform to `extract_features(y, 16000)`. Fit feature normalization on
the training partition only. No feature cache or model training is
included in this revision.

## Validation

Tests create small synthetic PCM WAV fixtures to validate file decoding,
anti-aliasing, resampling length, split determinism, leakage rejection,
path constraints and JSON serialization. They do not measure performance
on natural speech. Real dataset acquisition, speaker/label verification,
distribution review and corpus-specific evaluation remain required.
See [acoustic classification and encoder research](ACCURACY_FIRST_ROADMAP.md)
for downstream evaluation.

[Current validation evidence](VALIDATION_REPORT.md).
