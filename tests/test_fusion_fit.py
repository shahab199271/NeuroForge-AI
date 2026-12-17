# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.fusion_fit import fit_fusion


def fixture():
    rows = []
    embeddings = {}
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(rows)
            rows.append(dict(utterance_id=str(i), speaker_id=split,
                             audio_path=f"{i}.wav", emotion=emotion, split=split,
                             source_waveform_sha256=f"{i:064x}",
                             standardized_waveform_sha256=f"{i + 10:064x}"))
            embeddings[str(i)] = (torch.tensor([float(i % 2)]), torch.zeros(2),
                                  torch.tensor([True, False]))
    manifest = dict(schema_version=1, seed=42, labels=["happy", "sad"], records=rows)
    return manifest, {k: embeddings[k] for k in ("0", "1")}, {
        k: embeddings[k] for k in ("2", "3")}


def test_fit_selects_validation_checkpoint():
    torch.manual_seed(42)
    model = EmotionFusion(1, 2, 4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    manifest, train, validation = fixture()
    report = fit_fusion(model, optimizer, manifest, train, validation,
                        epochs=3, batch_size=1)
    best = max(report["history"], key=lambda x: (
        x["validation"]["macro_f1"], x["validation"]["uar"], -x["epoch"]))
    assert report["selected_epoch"] == best["epoch"]
    assert report["validation"] == best["validation"]


def test_fit_rejects_unexpected_utterance_before_update():
    model = EmotionFusion(1, 2, 4, 2)
    optimizer = torch.optim.Adam(model.parameters())
    manifest, train, validation = fixture()
    before = [p.detach().clone() for p in model.parameters()]
    train["4"] = train["0"]
    with pytest.raises(ValueError, match="IDs"):
        fit_fusion(model, optimizer, manifest, train, validation)
    for p, old in zip(model.parameters(), before):
        torch.testing.assert_close(p, old)
