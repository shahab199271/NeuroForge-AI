# Accuracy-first speech emotion roadmap

Maintainer: Shahab Baloochi.

## 4.3 — Reference acoustic classifier

The initial baseline uses 261 acoustic statistics: mean, standard deviation,
10th/50th/90th percentile of 40 log-mel and three scalar frame features;
five voiced-pitch statistics, voiced-frame fraction, and 40 mean absolute
first-order log-mel changes. Missing pitch is represented by zeros with
the separate voiced fraction. All utterances use the audited 16 kHz pipeline.

A StandardScaler and class-balanced logistic regression are fitted only
on the training partition. Select regularization on validation macro-F1,
then UAR (unweighted average recall), then smaller C. Report accuracy,
macro-F1, UAR, per-class support/recall, log loss and confusion matrix.
The implementation requires every class in each partition; it refuses to
produce misleading class-complete scores from incomplete splits.

Development runs do not read held-out audio. The explicit test flag is
for evaluation only after the model family, hyperparameters and protocol
are frozen. Do not select architectures using test scores. Repeated
comparison of model families belongs on validation or nested
speaker-grouped cross-validation, not on the final test partition.

```bash
pip install -e '.[speech]'
python -m neuroforge.acoustic_baseline outputs/speech-manifest.json \
  --root data/speech --output-json outputs/baseline-validation.json
# After freezing the experiment protocol, evaluate the held-out split:
python -m neuroforge.acoustic_baseline outputs/speech-manifest.json \
  --root data/speech --evaluate-test --output-json outputs/baseline-final.json
```

The report records a manifest digest, seed, software versions, candidate
validation scores, selected C and optional held-out metrics. The Python
function returns the fitted classifier; this initial CLI writes metrics,
not a serialized deployable checkpoint. CI trains on synthetic PCM fixtures
only to test the pipeline. Their scores are not speech emotion accuracy.

The initial CI 341 run recorded 541 passing tests, including 20 acoustic
baseline tests and 81% combined coverage for the baseline module. The
coverage-hardening follow-up exercises invalid seeds and evaluation flags,
nonfinite descriptors, probability-column ordering, independent binary
and multiclass metric oracles, majority-class failure, validation ranking
and ties, source tampering, duplicate candidates, and the actual CLI
entry point and output protections. CI now enforces at least 98% combined
line and branch coverage of the acoustic baseline; [CI 347](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46743005416)
passed 567 tests (110 skipped, 4 warnings), including 46 acoustic baseline
tests with 100% line/branch coverage. PR 25 merged at `5ce828f6051b6fccaa451e5f0567e1a64ed9ca8f`, matching the tested tree. This gate
measures code execution, not prediction quality.

## 4.4 — High-accuracy speech model research

[Phase 4.4a](FROZEN_SPEECH_PHASE44.md) implements the frozen-encoder
comparison on local snapshots and validation-only linear probes. [CI 357](https://github.com/shahab199271/NeuroForge-AI/actions/runs/46747337948)
passed 596 tests (110 skipped, 4 warnings), including 29 offline encoder
tests. Frozen encoder coverage was 86%, comparison 94%. PR 26 merged at
`7d2a8425268bc7356297b0225e3b92218698d469`, matching the tested tree.
[Phase 4.4b](REAL_SPEECH_CORPORA_PHASE44B.md) adds corpus import and the first real-corpus experiment protocol (merged PR 27). [Scientific hardening](SCIENTIFIC_HARDENING_PHASE44B.md) adds balanced RAVDESS actor strata and numerical corrections (merged PR 28). Fine-tuning, learned pooling and real-corpus evaluation follow.

1. Obtain real datasets under appropriate licenses. Initial candidates:
   RAVDESS and CREMA-D (acted speech), IEMOCAP and MSP-Podcast (dialogue
   or more naturalistic speech), plus external held-out corpora when
   labels and permissions permit. MELD is a candidate for later fusion.
   No corpus has been acquired, license-verified or scored here.
2. Freeze task/label definitions, participant groups, split manifests and
   the evaluation protocol. Avoid session, dialogue and speaker leakage;
   exact waveform hashes alone cannot detect transformed copies. Preserve
   corpus-specific taxonomies rather than forcing incompatible labels.
3. Compare the acoustic baseline with pretrained WavLM, HuBERT and
   wav2vec 2.0 candidates, first frozen encoders and then fine-tuned
   variants. Compare masked pooling, learned attention pooling and
   acoustic-feature fusion under the same validation budget. Select the
   actual best-performing candidate, not an architecture by reputation.
4. Evaluate train-only augmentation (noise, tempo, reverberation where
   appropriate), class-weighted loss and focal loss as controlled
   ablations. Avoid augmentations that change target emotion semantics.
   Tune learning rates, layer freezing and regularization on validation.
5. Record multiple seeds, uncertainty intervals grouped by speaker,
   class-wise errors, calibration, robustness and cross-corpus results.
   Evaluate the final selected model on the frozen held-out split.

## 5–7 — Text, fusion and optimization

Develop a compatible text-emotion branch and speech transcription, then
compare audio-only, text-only and multimodal fusion. Evaluate missing
modalities, transcription noise and cross-corpus shift. Freeze the best
validated full-precision model as the reference before optimization.

Then compare mixed precision, INT8 and INT4 compression, and integrate
custom GPU kernels only where supported and numerically appropriate.
Measure model quality, latency, throughput and peak memory on matched
workloads and hardware. Set acceptable quality degradation on validation
before choosing an optimization; report the accuracy/efficiency Pareto
frontier. Run GPU correctness and sanitizer checks before publishing
speedups. Existing kernels have not yet been integrated into the speech
encoder or Qwen.

[Current validation evidence](VALIDATION_REPORT.md).
