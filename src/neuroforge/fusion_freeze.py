"""Fusion checkpoint freeze protocol. Maintainer: Shahab Baloochi."""
import hashlib
import math
import re

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_manifest import partition_rows


def freeze_fusion(*, checkpoint: bytes, manifest: dict, validation: dict,
                  config: dict, source_revision: str, dependencies: dict):
    """Bind a selected checkpoint to its validation evidence before held-out use."""
    if not all(isinstance(item, dict) for item in (manifest, validation, config, dependencies)):
        raise ValueError("Expected mapping evidence")
    if not isinstance(checkpoint, bytes) or not checkpoint or not isinstance(source_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", source_revision):
        raise ValueError("Checkpoint and exact source revision required")
    if validation.get("scope") != "validation-only fusion embeddings":
        raise ValueError("Expected validation-only evidence")
    allowed = {"scope", "samples", "accuracy", "macro_f1", "uar"}
    if set(validation) - allowed:
        raise ValueError("Held-out or unexpected validation evidence forbidden")
    for metric in ("accuracy", "macro_f1", "uar"):
        value = validation.get(metric)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= 1):
            raise ValueError("Invalid validation metric")
    if not config or not dependencies or not manifest:
        raise ValueError("Manifest, configuration and dependencies required")
    if any(not isinstance(name, str) or not name.strip()
           or not isinstance(version, str) or not version.strip()
           for name, version in dependencies.items()):
        raise ValueError("Invalid dependency version evidence")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("Invalid random seed")
    rows = partition_rows(manifest, "validation")
    samples = validation.get("samples")
    if type(samples) is not int or samples != len(rows):
        raise ValueError("Validation sample count must match manifest")
    encoders = config.get("encoders")
    if not isinstance(encoders, dict) or not encoders:
        raise ValueError("Frozen encoder configuration required")
    for name, spec in encoders.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(spec, dict):
            raise ValueError("Invalid encoder specification")
        artifacts = spec.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            raise ValueError("Frozen encoder artifact inventory required")
        for artifact, digest in artifacts.items():
            if (not isinstance(artifact, str) or not artifact.strip()
                    or artifact.startswith("/") or ".." in artifact.split("/")
                    or "\\" in artifact or ":" in artifact
                    or not isinstance(digest, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError("Invalid encoder artifact provenance")
    if "transcript_sha256" in config:
        from neuroforge.fusion_transcripts import frozen_transcript_digest

        frozen_transcript_digest(config, "train")
        if "text" not in encoders:
            raise ValueError("Frozen text encoder provenance required")
        embedded_pins = encoders["text"].get("transcript_sha256")
        if embedded_pins is not None and embedded_pins != config["transcript_sha256"]:
            raise ValueError("Text encoder and frozen transcript digests differ")
    if config.get("representation") != "speech-text embeddings":
        raise ValueError("Invalid fusion representation")
    if config.get("selection_rule") != "validation macro_f1":
        raise ValueError("Invalid validation selection rule")
    return {
        "schema_version": 1,
        "scope": "fusion checkpoint freeze",
        "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "manifest_sha256": canonical_digest(manifest),
        "validation_sha256": canonical_digest(validation),
        "config_sha256": canonical_digest(config),
        "dependencies_sha256": canonical_digest(dependencies),
        "source_revision": source_revision,
    }


def verify_fusion_freeze(record, expected_digest, **inputs):
    """Reject changed evidence before loading a held-out partition."""
    if canonical_digest(record) != expected_digest:
        raise ValueError("Freeze digest mismatch")
    if record != freeze_fusion(**inputs):
        raise ValueError("Frozen evidence mismatch")
