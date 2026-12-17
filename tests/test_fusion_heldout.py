# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_freeze import freeze_fusion
from neuroforge.fusion_heldout import evaluate_frozen_embeddings



def manifest_fixture():
    rows = []
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(rows)
            rows.append(dict(utterance_id=str(i), speaker_id=split,
                             audio_path=f"{i}.wav", emotion=emotion, split=split,
                             source_waveform_sha256=f"{i:064x}",
                             standardized_waveform_sha256=f"{i + 10:064x}"))
    return dict(schema_version=1, seed=42, labels=["happy", "sad"], records=rows)


def test_frozen_evaluation_gate():
    evidence = dict(checkpoint=b"weights", manifest=manifest_fixture(),
                    validation={"scope": "validation-only fusion embeddings", "samples": 2,
                                "accuracy": .8, "macro_f1": .8, "uar": .8},
                    config={"seed": 42, "representation": "speech-text embeddings",
                        "selection_rule": "validation macro_f1", "encoders": {"speech": {"artifacts": {"weights.bin": "a" * 64}}}}, source_revision="a" * 40,
                    dependencies={"torch": str(torch.__version__)})
    record = freeze_fusion(**evidence)
    digest = canonical_digest(record)
    calls = []

    def load_test(manifest):
        calls.append(manifest)
        return (torch.zeros(2, 4), torch.zeros(2, 3),
                torch.ones(2, 2, dtype=torch.bool), torch.tensor([0, 1]))

    args = dict(evidence=evidence, train_speakers=["train"],
                validation_speakers=["validation"], test_speakers=["test", "test"],
                load_model=lambda _: EmotionFusion(4, 3, 8, 2),
                load_test=load_test, classes=2)
    with pytest.raises(ValueError, match="digest"):
        evaluate_frozen_embeddings(record, "0" * 64, **args)
    with pytest.raises(ValueError, match="leakage"):
        evaluate_frozen_embeddings(record, digest, **dict(args, test_speakers=["train"]))
    with pytest.raises(ValueError, match="Speaker IDs"):
        evaluate_frozen_embeddings(record, digest, **dict(args, test_speakers=["other", "other"]))
    with pytest.raises(ValueError, match="Class count"):
        evaluate_frozen_embeddings(record, digest, **dict(args, classes=3))
    assert not calls
    def wrong_labels(manifest):
        speech, text, mask, labels = load_test(manifest)
        return speech, text, mask, labels.flip(0)
    with pytest.raises(ValueError, match="labels"):
        evaluate_frozen_embeddings(record, digest, **dict(args, load_test=wrong_labels))
    calls.clear()
    result = evaluate_frozen_embeddings(record, digest, **args)
    assert result["scope"] == "held-out fusion embeddings"
    assert result["freeze_sha256"] == digest
    assert result["speakers"] == 1
    assert len(calls) == 1
