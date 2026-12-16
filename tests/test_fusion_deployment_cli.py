"""Development-only deployment comparison regression. Maintainer: Shahab Baloochi."""
import pytest
import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.fusion_deployment_cli import compare_deployment


def test_comparison_profiles_distillation_and_cpu_int8_without_test():
    rows, mapping = [], {}
    for split in ("train", "validation", "test"):
        for emotion in ("happy", "sad"):
            i = len(rows)
            rows.append({"utterance_id": str(i), "speaker_id": split,
                         "audio_path": f"{i}.wav", "emotion": emotion, "split": split,
                         "source_waveform_sha256": f"{i:064x}",
                         "standardized_waveform_sha256": f"{i + 10:064x}"})
            if split != "test":
                mapping[str(i)] = (torch.tensor([float(i % 2), 1.0]),
                                   torch.tensor([1.0, 0.0]),
                                   torch.tensor([True, True]))
    manifest = {"schema_version": 1, "seed": 42, "labels": ["happy", "sad"],
                "records": rows}
    architecture = {"speech_dim": 2, "text_dim": 2, "hidden": 4, "classes": 2}
    teacher = EmotionFusion(**architecture)
    original = {key: value.clone() for key, value in teacher.state_dict().items()}
    training = {key: mapping[key] for key in ("0", "1")}
    validation = {key: mapping[key] for key in ("2", "3")}
    report = compare_deployment(
        teacher, architecture, manifest, training, validation,
        student_hidden=2, epochs=1, batch_size=1, warmup=0, iterations=1)
    assert report["scope"] == "validation-only fusion deployment comparison"
    assert report["student_selected_epoch"] == 1
    assert report["teacher"]["samples"] == report["student"]["samples"] == 2
    assert report["teacher_int8_cpu"]["samples"] == 2
    assert report["profiles"]["teacher_int8_cpu"]["device"] == "cpu"
    for profile in report["profiles"].values():
        assert profile["mean_latency_ms"] >= 0
        assert profile["serialized_state_bytes"] > 0
    assert teacher.training
    assert all(parameter.requires_grad for parameter in teacher.parameters())
    assert report["gpu_autocast"] == {}
    for name, value in teacher.state_dict().items():
        torch.testing.assert_close(value, original[name])
    with pytest.raises(ValueError, match="requires a CUDA/ROCm GPU"):
        compare_deployment(teacher, architecture, manifest, training, validation,
                           student_hidden=2, compare_amp=True)
    with pytest.raises(ValueError, match="smaller than teacher"):
        compare_deployment(teacher, architecture, manifest, training, validation,
                           student_hidden=4)
