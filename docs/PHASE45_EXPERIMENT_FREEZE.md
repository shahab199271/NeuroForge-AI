# Phase 4.5 — experiment freeze and acceptance gates

Maintainer: Shahab Baloochi.

Status: protocol preparation only; no real-corpus results are asserted.
Starting revision: `5004fa51239c323ce6c97cb6a954d721a9284487`.

## Development protocol

- Acquire RAVDESS and CREMA-D independently under verified permissions; record source, license, acquisition date and corpus version locally. Do not commit audio or model weights.
- Preserve corpus-specific labels. Record manifest SHA-256, speaker-disjoint split membership, seed, preprocessing configuration and local encoder snapshot fingerprints.
- Run the existing validation-only comparison independently for each corpus:

```bash
python -m neuroforge.speech_encoder_comparison outputs/ravdess-manifest.json --root data/ravdess --models checkpoints/wavlm checkpoints/hubert checkpoints/wav2vec2 --seed 42 --output-json outputs/ravdess-validation-42.json
```

Use the corresponding CREMA-D manifest and root for the second corpus. Paths are illustrative local inputs, not evidence of acquisition. Repeat with prespecified probe seeds 43 and 44 on the same split; do not treat these as independent speaker samples. The existing comparator ranks by validation macro-F1, UAR, dimension and candidate ID. Aggregate selection is fixed before inspecting results: mean validation macro-F1, then mean UAR, smaller dimension, and candidate ID. The final probe uses seed 42 and that candidate's seed-42 validation-selected C, even if a different candidate won seed 42 individually.

## Freeze gate

Before any held-out audio is decoded, persist the chosen candidate ID, encoder fingerprint, representation, regularization, training seed, manifest digest, source revision, dependency versions and selection rule. Keep validation reports and their digests. Freeze separately per corpus. Reject changed manifests or encoder snapshots during final evaluation. Do not select or tune using held-out scores.

## Multi-seed command-line workflow

Use the same manifest, encoder snapshots, device and dependency versions for all three comparisons. Keep the clean validation revision and the printed freeze digest independently of the JSON record.

```bash
for seed in 42 43 44; do
  python -m neuroforge.speech_encoder_comparison outputs/ravdess-manifest.json --root data/ravdess --models checkpoints/wavlm checkpoints/hubert checkpoints/wav2vec2 --seed "$seed" --output-json "outputs/ravdess-validation-$seed.json"
done
python -m neuroforge.freeze_cli freeze outputs/ravdess-manifest.json outputs/ravdess-validation-{42,43,44}.json --source-revision "$VALIDATION_SHA" --output-json outputs/ravdess-multiseed-freeze.json
python -m neuroforge.freeze_cli evaluate outputs/ravdess-manifest.json outputs/ravdess-validation-{42,43,44}.json --source-revision "$VALIDATION_SHA" --freeze outputs/ravdess-multiseed-freeze.json --expected-digest "$FREEZE_SHA" --root data/ravdess --output-json outputs/ravdess-heldout.json
```

For an encoder winner, append `--model-directory` with its exact snapshot and `--device` with its original device to the evaluation command. For an acoustic winner omit the model directory. Repeat independently for CREMA-D. Do not execute final evaluation until acquisition, development tuning and freeze gates are satisfied. These commands are illustrative, not executed corpus experiments.

## Single-seed command-line workflow

Record the clean validation source revision independently. The following
commands illustrate the single-seed path; they are not the final multi-seed
protocol. Store the printed digest separately from the freeze JSON.

```bash
python -m neuroforge.freeze_cli freeze outputs/ravdess-manifest.json outputs/ravdess-validation-42.json --source-revision "$VALIDATION_SHA" --output-json outputs/ravdess-freeze.json
python -m neuroforge.freeze_cli evaluate outputs/ravdess-manifest.json outputs/ravdess-validation-42.json --source-revision "$VALIDATION_SHA" --freeze outputs/ravdess-freeze.json --expected-digest "$FREEZE_SHA" --root data/ravdess --output-json outputs/ravdess-heldout.json
```

For an encoder candidate, supply its exact local snapshot with
`--model-directory` and the original device with `--device`. For an acoustic
candidate omit the model directory. Output files cannot be overwritten.
Do not execute the held-out command for real corpora until the final
multi-seed selection protocol is implemented and frozen.

## Implementation checklist

- [x] Inspect existing validation comparator: training-only scaler/probe fitting; validation ranking; no held-out audio decoding in the comparator.
- [x] Implement machine-readable freeze record and strict verification with regression tests for tampering and mismatched provenance.
- [x] Implement single-candidate evaluation and regression tests for invalid digest and train/test-only decoding.
- [x] Expose single-seed freeze and evaluation CLI.
- [x] Implement multi-seed aggregate selection, freeze and CLI integration with regression tests.
- [ ] Verify real data/model access and licenses; execute development comparisons and record actual evidence.
- [ ] Freeze and evaluate once per prespecified protocol; report per-class metrics and speaker-grouped uncertainty.
- [ ] Consider learned pooling, fine-tuning and further fusion on development data before the final freeze; defer compression until the full-precision reference is established.

The existing comparator already includes acoustic-feature concatenation. This is not evidence that fusion improves accuracy. No real-corpus experiments are asserted here.
