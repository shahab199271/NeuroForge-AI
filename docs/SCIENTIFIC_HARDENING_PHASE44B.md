# Phase 4.4b+ — Scientific and numerical hardening

Maintainer: Shahab Baloochi.

Baseline evidence: [CI 375](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47359161163) passed 660 tests, 110 skipped and 4 warnings on 2026-12-04. PR 27 merged at ffa0257ab06fcb1221500a7b47c3398cccc1ecd1 with the same tested tree. The changes below passed [CI #381](https://github.com/shahab199271/NeuroForge-AI/actions/runs/47515006483) and were merged in PR 28.

## Step 1: fix the split before collecting model scores

RAVDESS identifies odd actor IDs as male and even actor IDs as female in the official release (https://doi.org/10.5281/zenodo.1188976). The original unstratified seed-42 partition had no even-ID actors in validation. Rank the twelve IDs in each stratum independently using SHA-256 with the seed; assign 8/2/2 per stratum. Record the policy and counts in the prepared report. All actors remain isolated and all emotions represented. This is balancing a documented dataset attribute, not inferring gender from voice or claiming equal performance. CREMA-D stays on the existing speaker-hash policy until demographic metadata are explicitly acquired and audited. Do not select seeds by test scores. Recreate RAVDESS manifests under the revised policy; earlier manifests remain historical and are not rewritten.

The acoustic CLI now creates a new JSON file exclusively; it rejects existing files, hardlinks, symlinks and other extensions rather than risking source recordings.

## Step 2: stable RMS normalization

For a finite row x, choose s = max(max(abs(x)), sqrt(epsilon)), compute z = x/s and normalize z by sqrt(mean(z²) + (sqrt(epsilon)/s)²). This avoids squaring large original FP32 values. Detach the scaling factor in the PyTorch implementation because it cancels algebraically. The epsilon square root must be a positive normal finite FP32 number. Preserve the rounded-input residual sum contract. True output or residual overflow is not eliminated. Apply the same scaled formulation to the Triton kernels. CPU tests compare output and gradients against FP64.

## Step 3: distillation input and numerical checks

Reject nonfinite or unrepresentable temperature, invalid alpha, malformed logits, mismatched devices, noninteger or out-of-vocabulary supervised targets, nonfinite supervised logits and nonfinite FP32 loss. Temperature squared must be representable as a normal positive FP32 number. Mask unsupervised positions before finite-value checks. Preserve teacher detachment. Tests compare CE, KL and gradient to a separately computed FP64 oracle. The additional validation synchronizes GPU tensors; actual training throughput must be measured, not presumed.

## Remaining stages before accuracy or acceleration claims

- Shared training/inference prompt processing; pin model/data/dependency revisions.
- Checkpoint and frozen experiment protocol, convergence diagnostics, near-duplicate screening, real corpus import and validation-only model comparison.
- Advanced pooling, fine-tuning, multi-seed speaker-grouped evaluation, calibration and cross-corpus tests.
- Measured optimization after a validated full-precision model, following the [hardware protocol](GPU_VALIDATION.md).

[Current validation evidence](VALIDATION_REPORT.md).
