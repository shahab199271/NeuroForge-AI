# Phase 4.4b — First real-corpus experiments

Maintainer: Shahab Baloochi.

## Corpus acquisition and scope

| Corpus | Official source | Scope and label protocol | License |
| --- | --- | --- | --- |
| RAVDESS | https://doi.org/10.5281/zenodo.1188976 | Audio-only speech, 1,440 clips, 24 actors, 8 intended emotions | CC BY-NC-SA 4.0 |
| CREMA-D | https://github.com/CheyneyComputerScience/CREMA-D | WAV speech, 91 actors, 6 intended emotions; verify the exact acquired release's audio count | ODbL 1.0; individual contents DbCL 1.0 |

Sources: Livingstone & Russo (2018), PLoS ONE 13(5), e0196391,
https://doi.org/10.1371/journal.pone.0196391; Cao et al. (2014),
IEEE Transactions on Affective Computing 5(4), 377–390,
https://doi.org/10.1109/TAFFC.2014.2336244; official dataset README and
Zenodo release metadata. These are acted emotions, not clinical or
internal-state ground truth. CREMA-D filename labels are intended
emotions, not the majority audio-only rater annotation. Do not conflate
these two tasks. RAVDESS has only two repeated statements; do not claim
sentence-independent or spontaneous-speech generalization from it.

Start with RAVDESS for **non-commercial research only**. Review the
original license, attribution and share-alike requirements before use.
For CREMA-D review the database and contents licenses, acquisition
instructions and requested usage registration. Do not upload audio,
identifiable metadata or trained weights to the repository or public CI
artifacts without reviewing the applicable terms. No dataset is bundled,
downloaded automatically or licensed by this code.

Download the original RAVDESS `Audio_Speech_Actors_01-24.zip` from
the official record, and extract the trusted archive locally into
`data/ravdess`, preserving `Actor_XX` directories. Published archive
MD5: `bc696df654c87fed845eb13823edef8a`. The optional archive check
verifies the supplied archive independently and records its SHA-256;
it does not prove that the already extracted tree came from that archive.
Use a clean extraction and retain the original archive. CREMA-D WAVs
must be the actual decoded files, not Git LFS pointer text. Record the
source commit/release and expected count before importing.

## Prepare a frozen dataset manifest

```bash
pip install -e '.[speech]'
python -m neuroforge.corpus_import --corpus ravdess \
  --root data/ravdess --source-version zenodo-1188976 \
  --ravdess-archive data/Audio_Speech_Actors_01-24.zip \
  --acknowledge-license --seed 42 --output-json outputs/ravdess-prepared.json
# CREMA-D: substitute the actual acquired revision and expected audio count.
# python -m neuroforge.corpus_import --corpus crema-d --root data/crema/AudioWAV \
#   --source-version <revision> --expected-count <count> \
#   --acknowledge-license --seed 42 --output-json outputs/crema-prepared.json
```

The importer rejects invalid filenames, repeated utterance IDs, missing
expected actors, mismatched declared counts and incomplete RAVDESS
trial inventory. It validates every WAV using the existing audited
preparation pipeline and requires all observed labels in every split.
The first experiment uses seed 42 and the documented corpus-specific
speaker split policy below. RAVDESS's 24 actors produce 16 train, 4 validation
and 4 test actors (960/240/240 expected clips if the official inventory
is complete). CREMA-D counts are caller-declared and must be checked
against the acquired release; the importer does not independently
certify completeness. Speaker IDs are corpus-qualified, not verified
global identities. Corpus overlap and transformed duplicates still
require separate review.

## First experiment sequence

1. Train the existing acoustic reference on each corpus separately;
   report validation macro-F1, UAR, accuracy, per-class recall and
   log loss. No held-out scores during development.
2. Acquire pinned compatible local pretrained encoder snapshots.
   Candidates: https://huggingface.co/microsoft/wavlm-base,
   https://huggingface.co/facebook/hubert-base-ls960 and
   https://huggingface.co/facebook/wav2vec2-base. Verify model cards,
   licensing, expected architecture and complete Safetensors exports.
   Do not assume every upstream repository has the required unsharded
   Safetensors layout; any trusted conversion must be recorded.
3. After the frozen-encoder comparison module is merged, run it on
   the same prepared manifests and compare the 13 candidate variants
   on validation, using identical C grids and fixed splits.
4. Proceed to learned attention pooling, fine-tuning, augmentation and
   grouped multi-seed experiments; choose the final architecture by
   validation evidence. Freeze before testing.
5. For cross-corpus evaluation, define an explicit common six-label
   task (angry, disgust, fearful, happy, neutral, sad), excluding calm
   and surprised from the common task rather than conflating them with
   other classes. Keep the eight-class RAVDESS experiment separate.
   Fit normalization and model only on source training data. Do not
   tune on the target test data. Report corpus-specific metrics and
   uncertainty grouped by speaker.

```bash
python -m neuroforge.acoustic_baseline outputs/ravdess-prepared.json \
  --root data/ravdess --output-json outputs/ravdess-baseline-validation.json
```

This revision adds the import and experimental protocol, not execution
on the actual datasets. Automated tests use invented filenames and
synthetic PCM, including a complete RAVDESS filename inventory. Real-corpus evaluation evidence belongs in the consolidated validation register.

## Coverage hardening

CI 366 passed 630 tests, with 34 corpus tests (73%), 29 frozen speech tests (encoder 86%, comparison 94%). The follow-up exercises actual synthetic PCM corpus inventories, CLI protection, missing actors and labels, local weight corruption, malformed encoder outputs, duplicate snapshots, and selection/precision restoration failure paths. Each of the three modules must independently meet an unrounded 96% combined statement and branch coverage gate. The follow-up passed CI #375 and was merged in PR 27. These are engineering checks, not real speech recognition metrics.

## Revised RAVDESS split policy (Phase 4.4b+)

Before any real-corpus training, stratify actors by the published odd/even actor-ID metadata, using seeded SHA-256 ranking independently within each stratum. Each stratum contributes 8 train, 2 validation and 2 test actors, with no overlap. The original seed-42 unstratified split is superseded; regenerate a new manifest before training and never select the seed based on evaluation scores. The general CREMA-D speaker-hash allocation is unchanged. See [scientific hardening](SCIENTIFIC_HARDENING_PHASE44B.md).

[Current validation evidence](VALIDATION_REPORT.md).
