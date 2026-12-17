# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.fusion_manifest import align_embeddings, partition_rows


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


def test_alignment_uses_manifest_order():
    manifest = manifest_fixture()
    embeddings = {key: (torch.tensor([float(key)]), torch.zeros(2),
                        torch.tensor([True, False])) for key in ("5", "4")}
    speech, _, _, labels = align_embeddings(manifest, "test", embeddings)
    assert speech[:, 0].tolist() == [4., 5.]
    assert labels.tolist() == [0, 1]
    with pytest.raises(ValueError, match="IDs"):
        align_embeddings(manifest, "validation", embeddings)


def test_manifest_rejects_leakage_and_duplicates():
    manifest = manifest_fixture()
    manifest["records"][4]["speaker_id"] = "train"
    with pytest.raises(ValueError, match="leakage"):
        partition_rows(manifest, "test")
    manifest = manifest_fixture()
    manifest["records"][4]["source_waveform_sha256"] = (
        manifest["records"][0]["source_waveform_sha256"])
    with pytest.raises(ValueError, match="duplicate waveform"):
        partition_rows(manifest, "test")


@pytest.mark.parametrize("seed", [None, True, -1, "42"])
def test_manifest_rejects_invalid_seed(seed):
    manifest = manifest_fixture()
    manifest["seed"] = seed
    with pytest.raises(ValueError, match="manifest seed"):
        partition_rows(manifest, "test")


@pytest.mark.parametrize("key", ["speaker_id", "utterance_id", "audio_path",
                                 "emotion", "split", "source_waveform_sha256",
                                 "standardized_waveform_sha256"])
def test_manifest_rejects_missing_record_fields(key):
    manifest = manifest_fixture()
    del manifest["records"][0][key]
    with pytest.raises(ValueError, match="record fields"):
        partition_rows(manifest, "test")


def test_manifest_rejects_boolean_schema():
    manifest = manifest_fixture()
    manifest["schema_version"] = True
    with pytest.raises(ValueError, match="schema"):
        partition_rows(manifest, "test")
