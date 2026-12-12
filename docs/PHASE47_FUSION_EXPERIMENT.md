# Phase 4.7 — offline, evidence-locked fusion fitting

Maintainer: Shahab Baloochi.

This phase provides an **embedding-level** training entry point, not an end-to-end
speech/text encoder trainer. It does **not** make measured RAVDESS or CREMA-D
claims. Data, transcripts, upstream model weights and external accelerator access
are not supplied by this repository.

## Prepare one independent corpus at a time

1. Obtain the corpus under its own applicable license (do not commit it).
2. Generate a verified, speaker-disjoint manifest using the **official corpus importer**.
   Review the license and explicitly acknowledge permitted use; use the actual
   release identifier, not the example placeholder.

   ```bash
   python -m neuroforge.corpus_import \
     --corpus ravdess --root /local/RAVDESS \
     --source-version REPLACE_WITH_ACQUIRED_RELEASE \
     --acknowledge-license --seed 42 \
     --output-json /local/ravdess-manifest.json

   python -m neuroforge.corpus_import \
     --corpus crema-d --root /local/CREMA-D \
     --source-version REPLACE_WITH_ACQUIRED_RELEASE \
     --expected-count REPLACE_WITH_VERIFIED_WAV_COUNT \
     --acknowledge-license --seed 42 \
     --output-json /local/crema-manifest.json
   ```

   The RAVDESS importer requires all 1,440 speech clips and its actor-balanced
   split; CREMA-D requires an explicitly verified WAV count. Use different
   manifests and output paths for each corpus.

3. For an immediately runnable **speech-only baseline**, produce development
   embeddings from a licensed local WavLM/HuBERT/Wav2Vec2 snapshot (three
   files: config.json, preprocessor_config.json, model.safetensors):

   ```bash
   python -m neuroforge.fusion_embedding_cli \
     --manifest /local/ravdess-manifest.json \
     --dataset-root /local/RAVDESS \
     --encoder-dir /local/wavlm-snapshot \
     --representation last4 --device cpu \
     --output-dir /local/embeddings/ravdess-wavlm
   ```

   This reads **only train and validation audio** and writes `train.pt`,
   `validation.pt` and `encoders.json` with local file hashes. The text
   dimension is a masked placeholder, so the resulting run is *not* a measured
   multimodal gain. For actual multimodal training, independently obtain and
   audit text features. Each embedding file must remain a `torch.save`
   dictionary keyed by utterance ID, mapping to `(speech_tensor, text_tensor,
   modality_mask)`. At least one modality must exist for every utterance.
   Use `torch.load(..., weights_only=True)`; no test embeddings enter fitting.

4. Use the generated `encoders.json` or, for externally produced text
   embeddings, provide an audited encoder inventory with SHA-256, for example:

   ```json
   {
     "speech": {
       "family": "local-reviewed-speech-encoder",
       "artifacts": {"weights.bin": "REPLACE_WITH_EXACT_64_CHARACTER_SHA256"}
     }
   }
   ```

   Add a named root for each encoder; the runner verifies every declared file
   exists and matches its digest **before fitting**. The user must ensure all
   required encoder artifacts appear in the inventory.

## Fit with validation-only model selection

```bash
python -m neuroforge.fusion_fit_cli \
  --manifest /local/ravdess-manifest.json \
  --train-embeddings /local/embeddings/ravdess-wavlm/train.pt \
  --validation-embeddings /local/embeddings/ravdess-wavlm/validation.pt \
  --encoders-json /local/embeddings/ravdess-wavlm/encoders.json \
  --artifact-root speech=/local/wavlm-snapshot \
  --source-revision "$(git rev-parse HEAD)" \
  --epochs 20 --batch-size 32 --hidden 64 \
  --learning-rate 0.001 --seed 42 --device cpu \
  --output-dir /local/results/ravdess-phase47-seed42
```

Use `--device cuda` on a provisioned CUDA host. For CREMA-D, generate an
**independent** manifest, embeddings, encoder provenance and result directory.
The two datasets do not have identical class inventories, so metrics must not
be silently pooled. Use multiple seeds and document inter-seed variation.

The runner requires an output directory that does not exist. It writes
`checkpoint.pt`, `freeze.json`, `freeze.sha256`, `manifest.json`,
`encoders.json`, `config.json`, `dependencies.json`,
`validation.json`, and `fit_history.json` in a staging directory and
publishes the directory after all files have been written.

Training selects the largest validation **macro-F1**, breaks ties by **UAR**,
and then takes the earliest epoch. The Phase 4.6 freeze record keeps the
canonical `selection_rule="validation macro_f1"` token; the full tie-break
is recorded as `selection_tiebreak` in the hashed config. The selected model
state is restored before checkpoint serialization.

Independently verify the persisted bundle before any held-out evaluation.
Set `INDEPENDENT_FREEZE_SHA256` from the digest recorded at freeze time in a
separate trusted location, not from the current bundle's local digest file:

```bash
python -m neuroforge.fusion_verify_cli \
  --evidence-dir /local/results/ravdess-phase47-seed42 \
  --expected-freeze-sha256 "$INDEPENDENT_FREEZE_SHA256" \
  --source-revision "$(git rev-parse HEAD)" \
  --artifact-root speech=/local/wavlm-snapshot
```

This checks checkpoint, manifest, config, environment and validation digests,
selection history, source revision, and all declared encoder artifact hashes.
It does **not** deserialize the checkpoint or load a single test utterance.
Keep a separately recorded copy of the expected freeze SHA-256 to detect
coordinated changes to both the record and its local digest file.

After independently checking the frozen evidence and choosing not to
alter the trained model, run the held-out **speech-only** evaluation exactly once:

```bash
python -m neuroforge.fusion_heldout_cli \
  --evidence-dir /local/results/ravdess-phase47-seed42 \
  --expected-freeze-sha256 "$INDEPENDENT_FREEZE_SHA256" \
  --source-revision "$(git rev-parse HEAD)" \
  --encoder-dir /local/wavlm-snapshot \
  --dataset-root /local/RAVDESS --device cpu \
  --output-json /local/results/ravdess-heldout-seed42.json
```

The held-out CLI verifies the entire bundle **before** reading a test waveform,
loads the frozen classifier with `weights_only=True`, reuses the declared speech
representation and only then computes test accuracy, macro-F1 and UAR.
It performs no model-selection or optimization on test data. Save each seed
and corpus as a separate immutable result. Do not equate this speech-only
pipeline to an evaluated multimodal system.

**Hold out the test set** until the immutable freeze, checkpoint digest,
encoder artifact inventory, dependency versions, source revision and manifest
have been independently inspected. The existing
`neuroforge.fusion_corpus_eval.evaluate_frozen_corpus` provides a trusted
callback-based held-out interface; it is not a turnkey audio/text encoder
pipeline. Checkpoint loading must use `weights_only=True` and trusted model
architecture reconstructed from the frozen config.

A missing text modality (all masks `[True, False]`) is **speech-only**,
not evidence for multimodal-fusion gains. Report GPU throughput and compression
only after instrumented runs on the stated hardware; exclude synthetic or
hypothetical figures from README and validation reports.

## CI / limitations

CPU CI exercises synthetic, non-benchmark fixtures, speaker isolation,
validation-only selection, artifact-digest verification, immutable outputs,
checkpoint serialization, and freeze round-trips. The training RNG seed does
not guarantee bitwise reproducibility across GPU generations, driver versions,
or nondeterministic kernels. Preserve runtime provenance and full logs.
