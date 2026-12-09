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
