# Phase 4.12 — development-only deployment comparison

Maintainer: Shahab Baloochi.

After preparing a verified teacher freeze and train/validation embeddings using
the Phase 4.11 runbook, compare the floating-point teacher, a smaller distilled
student, and a dynamic CPU INT8 teacher. This command never accepts test
embeddings. It validates the previous freeze and encoder artifacts before use.

```bash
python -m neuroforge.fusion_deployment_cli \
  --evidence-dir "$RUN/freeze" \
  --source-revision "$SOURCE_REVISION" \
  --expected-freeze-sha256 "$FREEZE_SHA256" \
  --artifact-root "speech=$SPEECH_DIR" --artifact-root "text=$TEXT_DIR" \
  --train-embeddings "$RUN/embeddings/train.pt" \
  --validation-embeddings "$RUN/embeddings/validation.pt" \
  --device cuda:0 --student-hidden 32 --epochs 20 --seed 42 \
  --max-drop 0.02 --compare-amp --warmup 10 --iterations 50 \
  --output-json "$RUN/deployment-validation.json"
```

The optional AMP comparison measures FP16 and supported BF16 on GPU, using\na validation quality gate against the FP32 GPU teacher. Omit --compare-amp for\nCPU-only runs. Omit the text artifact root for a speech-only freeze. The default assumes the
teacher hidden width is 64. Predeclare narrower width, seed, epoch limit, and
the two-percentage-point validation tolerance before comparison. The profile is
batch-one, fusion-head-only latency and serialized state size; encoder
inference is excluded. INT8 uses dynamic quantization on CPU, not CUDA/ROCm,
and does not quantize upstream encoders. Compare INT8 with the CPU teacher,
not the GPU teacher. No promotion or held-out accuracy is claimed: candidate
serialization and independent freezing require a subsequent step, and the
test set must not be used to adjust the candidate.
