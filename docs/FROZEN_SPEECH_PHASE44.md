# Phase 4.4a — Frozen speech encoder comparison

Maintainer: Shahab Baloochi.

This is the first deep-representation step of the accuracy-first roadmap.
It provides a reproducible validation comparison, not a trained or
evaluated real-speech system. The acoustic reference remains a candidate.

## Local model inputs

Acquire trusted, license-compatible model weights separately. Pin the
upstream repository and commit in the experiment record, and export each
model and its feature extractor to its own local directory using
Transformers safe serialization. Supported encoder families are WavLM,
HuBERT and wav2vec 2.0. Use a standard unsharded export containing
`config.json`, `preprocessor_config.json` and `model.safetensors`.
The implementation requires these files, fingerprints their bytes,
rejects missing/mismatched encoder weights, disallows remote code and
network loading, and does not fall back to random weights or CPU.
Unused checkpoint head keys are recorded. Sharded and adapter-equipped
models are not supported in this initial stage. A fingerprint identifies
the bytes, not whether they came from the claimed upstream checkpoint.

Keep all weights and real corpus files outside version control (e.g.
`checkpoints/`, `data/`, `outputs/`). Review the model and corpus
licenses before downloading or training. No data or weights are bundled.

## Feature protocol

- Use the audited 16 kHz waveform and verify its source and target hashes
  when loading each development utterance.
- Encode one utterance at a time without zero padding or truncation.
  This avoids input padding effects in encoders with group-normalized
  convolutional features; see the [Transformers wav2vec 2.0 documentation](https://huggingface.co/docs/transformers/model_doc/wav2vec2).
  An all-valid attention mask is passed for layer-normalized encoders
  when their extractor supplies one. Reject clips shorter than the
  convolutional receptive field needed for two output frames.
- Use eval/inference mode, frozen parameters and FP32 tensors, no
  quantization. During comparison disable TF32 and restore the caller's
  settings afterward. Do not run this global-setting-changing comparison
  concurrently with other experiments in the same process.
- Extract last-layer frame representations and the mean of the last
  four transformer layers (or all transformer layers if fewer than four).
  Pool each by mean and population standard deviation over time.
  Compare each alone and concatenated with the 261 acoustic statistics.
- Fit class-balanced logistic regression and feature scaling only on
  training data with a shared C grid. Rank by validation macro-F1, UAR,
  then smaller feature dimension and stable candidate ID.
  The final test waveforms are never decoded. Reports include candidate
  scores, dimensions, model snapshot digest, manifest digest, seed,
  versions and representation settings. No model checkpoint is saved.

## Run

```bash
pip install -e '.[speech]'
python -m neuroforge.speech_encoder_comparison outputs/speech-manifest.json \
  --root data/speech \
  --models checkpoints/wavlm checkpoints/hubert checkpoints/wav2vec2 \
  --device cpu --output-json outputs/frozen-validation.json
```

With three distinct compatible snapshots this evaluates 13 representation
candidates (one acoustic plus four per encoder). Use explicit `--device
cuda` on a suitable GPU; lack of CUDA is an error. CPU smoke tests use
tiny randomly initialized local exports of the three real architecture
classes, not downloaded pretrained weights or real speech. Timing,
memory limits and GPU correctness for full-size checkpoints remain
unmeasured; singleton inference is a correctness-first reference and is
not claimed to be a high-throughput implementation.

## Next phases

4.4b: acquire/prepare real corpora, execute the reference comparison and
record real validation metrics; then develop masked or length-safe
attention pooling, supervised head training, selective/full fine-tuning,
train-only augmentation and speaker-grouped multi-seed evaluation.
Pretrained architecture choice must follow real validation evidence.
Freeze model family, hyperparameters and held-out protocol before final
test evaluation. Keep deployment optimization (mixed precision,
quantization, custom kernels) downstream of the best validated model.
