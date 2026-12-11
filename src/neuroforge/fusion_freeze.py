"""Fusion checkpoint freeze protocol. Maintainer: Shahab Baloochi."""
import hashlib
import math
import re

from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_manifest import partition_rows


def freeze_fusion(*, checkpoint: bytes, manifest: dict, validation: dict,
                  config: dict, source_revision: str, dependencies: dict):
    """Bind a selected checkpoint to its validation evidence before held-out use."""
    if not checkpoint or not re.fullmatch(r"[0-9a-f]{40}", source_revision):
        raise ValueError("Checkpoint and exact source revision required")
    if validation.get("scope") != "validation-only fusion embeddings":
        raise ValueError("Expected validation-only evidence")
    if "test" in validation:
        raise ValueError("Held-out evidence forbidden")
    for metric in ("accuracy", "macro_f1", "uar"):
        value = validation.get(metric)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= 1):
            raise ValueError("Invalid validation metric")
    if not config or not dependencies or not manifest:
        raise ValueError("Manifest, configuration and dependencies required")
    if not all(isinstance(item, dict) for item in (manifest, config, dependencies)):
        raise ValueError("Expected mapping evidence")
    if any(not isinstance(name, str) or not name.strip()
           or not isinstance(version, str) or not version.strip()
           for name, version in dependencies.items()):
        raise ValueError("Invalid dependency version evidence")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("Invalid random seed")
    partition_rows(manifest, "validation")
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
