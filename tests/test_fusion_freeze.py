# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_freeze import freeze_fusion, verify_fusion_freeze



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


def inputs():
    return dict(checkpoint=b"weights", manifest=manifest_fixture(),
                validation={"scope": "validation-only fusion embeddings", "samples": 2,
                            "accuracy": .8, "macro_f1": .8, "uar": .8},
                config={"seed": 42, "representation": "speech-text embeddings",
                        "selection_rule": "validation macro_f1", "encoders": {"speech": {"artifacts": {"weights.bin": "a" * 64}}}}, source_revision="a" * 40,
                dependencies={"torch": "2.5"})


def test_freeze_roundtrip_and_tampering():
    data = inputs()
    record = freeze_fusion(**data)
    digest = canonical_digest(record)
    verify_fusion_freeze(record, digest, **data)
    with pytest.raises(ValueError, match="digest"):
        verify_fusion_freeze(record, "0" * 64, **data)
    data["checkpoint"] = b"changed"
    with pytest.raises(ValueError, match="evidence"):
        verify_fusion_freeze(record, digest, **data)


def test_reject_test_evidence():
    data = inputs()
    data["validation"]["test"] = {}
    with pytest.raises(ValueError, match="Held-out"):
        freeze_fusion(**data)


@pytest.mark.parametrize("value", [None, True, "0.8", float("nan"), -0.1, 1.1])
def test_invalid_metric_rejected(value):
    data = inputs()
    data["validation"]["accuracy"] = value
    with pytest.raises(ValueError, match="Invalid validation metric"):
        freeze_fusion(**data)


@pytest.mark.parametrize("seed", [True, -1, "42", 1.5])
def test_invalid_seed_rejected(seed):
    data = inputs()
    data["config"]["seed"] = seed
    with pytest.raises(ValueError, match="Invalid random seed"):
        freeze_fusion(**data)


@pytest.mark.parametrize("dependencies", [{"torch": ""}, {"torch": None}, {"": "2.5"}])
def test_invalid_dependency_evidence_rejected(dependencies):
    data = inputs()
    data["dependencies"] = dependencies
    with pytest.raises(ValueError, match="Invalid dependency"):
        freeze_fusion(**data)


def test_missing_seed_rejected():
    data = inputs()
    data["config"] = {"representation": "embedding"}
    with pytest.raises(ValueError, match="Invalid random seed"):
        freeze_fusion(**data)


@pytest.mark.parametrize("kind", ["schema", "leakage", "hash"])
def test_invalid_manifest_cannot_be_frozen(kind):
    data = inputs()
    manifest = data["manifest"]
    if kind == "schema":
        manifest["schema_version"] = 0
    elif kind == "leakage":
        manifest["records"][4]["speaker_id"] = "train"
    else:
        manifest["records"][4]["source_waveform_sha256"] = manifest["records"][0]["source_waveform_sha256"]
    with pytest.raises(ValueError):
        freeze_fusion(**data)


@pytest.mark.parametrize("encoders", [None, {}, {"speech": "local"},
    {"speech": {"artifacts": {}}},
    {"speech": {"artifacts": {"../weights": "a" * 64}}},
    {"speech": {"artifacts": {"weights": "invalid"}}}])
def test_invalid_encoder_provenance(encoders):
    data = inputs()
    data["config"]["encoders"] = encoders
    with pytest.raises(ValueError, match="encoder"):
        freeze_fusion(**data)


@pytest.mark.parametrize("key,value", [
    ("representation", None), ("representation", "raw audio"),
    ("selection_rule", None), ("selection_rule", "test accuracy"),
])
def test_invalid_selection_metadata(key, value):
    data = inputs()
    data["config"][key] = value
    with pytest.raises(ValueError, match="representation|selection rule"):
        freeze_fusion(**data)


@pytest.mark.parametrize("samples", [None, True, 0, 1, 3, 2.0, "2"])
def test_validation_sample_count_must_match_manifest(samples):
    data = inputs()
    data["validation"]["samples"] = samples
    with pytest.raises(ValueError, match="Validation sample count"):
        freeze_fusion(**data)


@pytest.mark.parametrize("field", ["test_accuracy", "heldout", "extra"])
def test_unexpected_validation_fields_rejected(field):
    data = inputs()
    data["validation"][field] = 0.9
    with pytest.raises(ValueError, match="unexpected validation evidence"):
        freeze_fusion(**data)


@pytest.mark.parametrize("key,value", [
    ("manifest", []), ("validation", None), ("validation", []),
    ("config", "config"), ("dependencies", ["torch"]),
    ("checkpoint", "weights"), ("checkpoint", bytearray(b"weights")),
    ("source_revision", None), ("source_revision", 42),
])
def test_invalid_evidence_types_rejected(key, value):
    data = inputs()
    data[key] = value
    with pytest.raises(ValueError):
        freeze_fusion(**data)


def test_transcript_pins_bound_to_freeze():
    data = inputs()
    config = data["config"]
    config["encoders"]["text"] = {"artifacts": {"weights.bin": "b" * 64}}
    config["transcript_sha256"] = dict(train="a" * 64, validation="b" * 64,
                                      test="c" * 64)
    record = freeze_fusion(**data)
    digest = canonical_digest(record)
    verify_fusion_freeze(record, digest, **data)
    config["transcript_sha256"]["test"] = "d" * 64
    with pytest.raises(ValueError, match="evidence"):
        verify_fusion_freeze(record, digest, **data)
    del config["transcript_sha256"]["test"]
    with pytest.raises(ValueError, match="pinned"):
        freeze_fusion(**data)


def test_transcript_pins_require_text_encoder():
    data = inputs()
    data["config"]["transcript_sha256"] = dict.fromkeys(
        ("train", "validation", "test"), "a" * 64)
    with pytest.raises(ValueError, match="text encoder"):
        freeze_fusion(**data)
