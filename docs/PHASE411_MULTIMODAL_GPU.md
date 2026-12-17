# Phase 4.11 — offline speech/text GPU validation

Maintainer: Shahab Baloochi.

This runbook describes a reproducible experiment, not measured accuracy or GPU
performance. Use independently acquired, licensed local corpus and model files.
Do not download or publish private transcripts, weights, or datasets through CI.

## Prerequisites and preparation

Use Python 3.10+ (CI uses 3.11) and activate a GPU environment with the
site-supported CUDA or ROCm PyTorch build (minimum PyTorch 2.2) **before**
installing the remaining dependencies. Do not replace a working cluster GPU
build with an arbitrary CPU or CUDA wheel. PyTorch uses `cuda:0` for both
CUDA and ROCm. From the repository directory:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m neuroforge.gpu_preflight --device cuda:0
export PYTHONPATH="$PWD/src"
export SOURCE_REVISION="$(git rev-parse HEAD)"
git diff --exit-code
```

For a downloaded ZIP without Git metadata, set SOURCE_REVISION to the exact
40-character commit SHA of the archive URL instead of using git rev-parse.
Use a fresh, unmodified archive. Prefer a pinned Git checkout when possible.

After setting the local model paths, repeat preflight with
`--speech-dir "$SPEECH_DIR"` and (for multimodal only)
`--text-dir "$TEXT_DIR"`. Preflight checks dependencies, a real FP32 device
operation and required local snapshot files; it does not load model weights
or certify accuracy. The speech snapshot requires config.json,
preprocessor_config.json and an unsharded model.safetensors; the BERT snapshot
requires config.json, tokenizer.json, tokenizer_config.json and model.safetensors.
Do not start a full experiment if preflight fails.

Generate each speaker-disjoint manifest separately, with the actual acquired
release/version and verified file count. RAVDESS refers to the 1,440 speech audio
recordings; count the acquired CREMA-D WAV files before specifying expected count.
The importer checks hashes and partitions, not just filenames.

```bash
python -m neuroforge.corpus_import --corpus ravdess --root "$RAVDESS_ROOT" \
  --source-version "$RAVDESS_RELEASE" --acknowledge-license --seed 42 \
  --output-json "$WORK/ravdess-manifest.json"
python -m neuroforge.corpus_import --corpus crema-d --root "$CREMAD_ROOT" \
  --source-version "$CREMAD_RELEASE" --expected-count "$CREMAD_VERIFIED_COUNT" \
  --acknowledge-license --seed 42 --output-json "$WORK/cremad-manifest.json"
```

Use a local supported frozen speech snapshot (WavLM, HuBERT or Wav2Vec2) and
optionally a local BERT snapshot. For the latter, create independently reviewed
partition-local JSON maps keyed by exact manifest utterance IDs. A missing
transcript is JSON null; never infer transcript or features from emotion labels.
Fixed phrases must reflect what was actually spoken. Prepare and independently
retain the three transcript digests before development; the training process
must not read the test transcript map. A trusted custodian can calculate pins:

```python
import json
from pathlib import Path
from neuroforge.frozen_text import inventory
from neuroforge.fusion_transcripts import transcript_digest

# Set local paths for one corpus in advance.
maps = {split: Path(f"{split}.json") for split in ("train", "validation", "test")}
pins = {split: transcript_digest(json.loads(path.read_text(encoding="utf-8")))
        for split, path in maps.items()}
with open("pins.json", "x", encoding="utf-8") as handle:
    json.dump(pins, handle, sort_keys=True)
with open("text-artifacts.json", "x", encoding="utf-8") as handle:
    json.dump(inventory("/local/bert"), handle, sort_keys=True)
```

## Extract, fit, freeze, evaluate

Run once per corpus with its own paths, using fresh output directories.
Set MANIFEST, DATASET_ROOT, SPEECH_DIR, TEXT_DIR, TRANSCRIPTS and RUN to the
corresponding local paths. TRANSCRIPTS contains train.json, validation.json,
test.json and pins.json; TEXT_ARTIFACTS is the trusted text inventory JSON.
Use the same pinned revision/environment throughout.

```bash
python -m neuroforge.fusion_embedding_cli \
  --manifest "$MANIFEST" --dataset-root "$DATASET_ROOT" \
  --encoder-dir "$SPEECH_DIR" --representation last4 --device cuda:0 \
  --text-encoder-dir "$TEXT_DIR" --text-artifacts-json "$TEXT_ARTIFACTS" \
  --transcript-pins-json "$TRANSCRIPTS/pins.json" \
  --train-transcripts "$TRANSCRIPTS/train.json" \
  --validation-transcripts "$TRANSCRIPTS/validation.json" \
  --output-dir "$RUN/embeddings"

python -m neuroforge.fusion_fit_cli \
  --manifest "$MANIFEST" --train-embeddings "$RUN/embeddings/train.pt" \
  --validation-embeddings "$RUN/embeddings/validation.pt" \
  --encoders-json "$RUN/embeddings/encoders.json" \
  --artifact-root "speech=$SPEECH_DIR" --artifact-root "text=$TEXT_DIR" \
  --transcript-pins-json "$TRANSCRIPTS/pins.json" \
  --source-revision "$SOURCE_REVISION" --seed 42 --epochs 20 \
  --device cuda:0 --measure-performance --output-dir "$RUN/freeze"
```

Independently record the printed freeze SHA-256 before granting held-out access.
The selection rule is validation macro-F1, then UAR, then earliest epoch.
Do not choose representations, hyperparameters or compression settings using test
scores. Keep the previously recorded digest in FREEZE_SHA256; do not silently
replace it with a new digest if verification fails.

```bash
python -m neuroforge.fusion_heldout_cli \
  --evidence-dir "$RUN/freeze" --source-revision "$SOURCE_REVISION" \
  --encoder-dir "$SPEECH_DIR" --dataset-root "$DATASET_ROOT" \
  --text-encoder-dir "$TEXT_DIR" --test-transcripts "$TRANSCRIPTS/test.json" \
  --expected-freeze-sha256 "$FREEZE_SHA256" --device cuda:0 \
  --measure-performance --output-json "$RUN/heldout.json"
```

For the speech-only comparison use a separate RUN and omit all text, transcript
and text-artifact arguments from all three commands. The comparison must use the
same manifest and predeclared development selection protocol. Neither variant
uses test audio during fitting. Missing text is represented by a false modality
mask, not by an invented transcript.

## Return results

Return heldout.json, freeze/performance.json, and the independently recorded
freeze digest, plus the corpus/release and hardware/driver identity. The held-out
report includes Accuracy, macro-F1, UAR, sample/speaker counts and measured
text coverage. Performance measures distinguish training pipeline wall time,
held-out end-to-end average wall time per utterance (including loading and
metrics; not kernel-only latency), and peak PyTorch GPU allocated memory.
Model loading is outside the timed held-out interval; allocations include loaded
models. CPU runs report GPU memory as null. These figures are distinct from
isolated inference throughput/latency benchmarks. Compression and acceleration
variants must be separately validated against a frozen baseline; no measured
GPU, distillation or quantization gains are claimed here.
