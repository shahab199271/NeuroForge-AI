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

Use the corresponding CREMA-D manifest and root for the second corpus. Paths are illustrative local inputs, not evidence of acquisition. Repeat with prespecified probe seeds 43 and 44 on the same split; do not treat these as independent speaker samples. The existing comparator ranks by validation macro-F1, UAR, dimension and candidate ID. Define aggregate selection across seeds before inspecting results.

## Freeze gate

Before any held-out audio is decoded, persist the chosen candidate ID, encoder fingerprint, representation, regularization, training seed, manifest digest, source revision, dependency versions and selection rule. Keep validation reports and their digests. Freeze separately per corpus. Reject changed manifests or encoder snapshots during final evaluation. Do not select or tune using held-out scores.

## Implementation checklist

- [x] Inspect existing validation comparator: training-only scaler/probe fitting; validation ranking; no held-out audio decoding in the comparator.
- [ ] Implement machine-readable freeze record and strict verification with regression tests for tampering and mismatched provenance.
- [ ] Implement final evaluation of the frozen candidate only; test that no alternate candidate is scored and that invalid freeze records fail before audio decoding.
- [ ] Verify real data/model access and licenses; execute development comparisons and record actual evidence.
- [ ] Freeze and evaluate once per prespecified protocol; report per-class metrics and speaker-grouped uncertainty.
- [ ] Consider learned pooling, fine-tuning and further fusion on development data before the final freeze; defer compression until the full-precision reference is established.

The existing comparator already includes acoustic-feature concatenation. This is not evidence that fusion improves accuracy. No new runtime tests or empirical experiments were executed in this documentation step.
