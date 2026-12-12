# Phase 4.7 — offline, evidence-locked fusion fitting

Maintainer: Shahab Baloochi.

This phase provides an **embedding-level** training entry point, not an end-to-end
speech/text encoder trainer. It does **not** make measured RAVDESS or CREMA-D
claims. Data, transcripts, upstream model weights and external accelerator access
are not supplied by this repository.

## Prepare one independent corpus at a time

1. Obtain the corpus under its own applicable license (do not commit it).
2. Generate an audited manifest with `python -m neuroforge.speech_dataset
   corpus.jsonl --root /local/corpus --seed 42 --output-json manifest.json`.
   Manifests must have a speaker-disjoint train/validation/test assignment.
   Auditing checks exact waveform hashes but cannot authenticate speaker IDs.
3. Produce **precomputed frozen-encoder embeddings for train and validation
   only** using local, licensed upstream models. Save two dictionaries using
   `torch.save`. Every key is the manifest utterance ID; every value is a
   triplet `(speech_tensor, text_tensor, modality_mask)`: rank-one float
   tensors of fixed dimensions and a Boolean `torch.tensor([speech, text])`.
   The loader uses `torch.load(..., weights_only=True)`. Missing modalities
   may use arbitrary values but must have their mask bit false. At least one
   modality per utterance must be available. Do not mix train and validation
   identifiers or load test embeddings for model selection.
4. Save `encoders.json` with local weight/config/tokenizer SHA-256 inventories,
   for example:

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
  --manifest manifest.json \
  --train-embeddings /local/embeddings/train.pt \
  --validation-embeddings /local/embeddings/validation.pt \
  --encoders-json encoders.json \
  --artifact-root speech=/local/speech-encoder \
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
