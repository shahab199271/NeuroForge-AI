"""Independently verify a Phase 4.7 freeze bundle before held-out access.

Maintainer: Shahab Baloochi.
"""
import argparse
import json
import hmac
import re
from pathlib import Path

from neuroforge.fusion_artifacts import verify_encoder_artifacts
from neuroforge.fusion_fit_cli import _roots
from neuroforge.fusion_freeze import verify_fusion_freeze


def _json(directory, name):
    return json.loads((directory / name).read_text(encoding="utf-8"))


def verify_bundle(directory, *, source_revision, artifact_roots, expected_freeze_sha256=None):
    """Check all saved freeze inputs and encoder files without reading test data."""
    directory = Path(directory)
    expected = (directory / "freeze.sha256").read_text(
        encoding="ascii").strip()
    if expected_freeze_sha256 is not None:
        if not isinstance(expected_freeze_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", expected_freeze_sha256):
            raise ValueError("Invalid independent freeze SHA-256")
        if not hmac.compare_digest(expected, expected_freeze_sha256):
            raise ValueError("Independent freeze SHA-256 mismatch")
    record = _json(directory, "freeze.json")
    manifest = _json(directory, "manifest.json")
    validation = _json(directory, "validation.json")
    config = _json(directory, "config.json")
    dependencies = _json(directory, "dependencies.json")
    inventory = _json(directory, "encoders.json")
    if inventory != config.get("encoders"):
        raise ValueError("Encoder inventory and frozen config differ")
    if source_revision != record.get("source_revision"):
        raise ValueError("Source revision differs from frozen revision")
    checkpoint = (directory / "checkpoint.pt").read_bytes()
    verify_fusion_freeze(
        record, expected, checkpoint=checkpoint, manifest=manifest,
        validation=validation, config=config, source_revision=source_revision,
        dependencies=dependencies)
    if set(artifact_roots) != set(inventory):
        raise ValueError("Encoder artifact roots do not match frozen inventory")
    for name, metadata in inventory.items():
        verify_encoder_artifacts(artifact_roots[name], metadata["artifacts"])
    fit = _json(directory, "fit_history.json")
    history = fit.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("Missing validation history")
    if any(type(x.get("epoch")) is not int or
           type(x.get("train_loss")) not in (int, float)
           for x in history):
        raise ValueError("Invalid training history")
    best = max(history, key=lambda x: (
        x["validation"]["macro_f1"], x["validation"]["uar"], -x["epoch"]))
    if (fit.get("selected_epoch") != best["epoch"]
            or fit.get("validation") != best["validation"]
            or validation != best["validation"]
            or fit.get("selection_rule") !=
            "validation macro-F1, then UAR, earliest epoch"):
        raise ValueError("Validation selection or history mismatch")
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--artifact-root", action="append", required=True)
    parser.add_argument("--expected-freeze-sha256", required=True)
    args = parser.parse_args(argv)
    digest = verify_bundle(
        args.evidence_dir, source_revision=args.source_revision,
        artifact_roots=_roots(args.artifact_root),
        expected_freeze_sha256=args.expected_freeze_sha256)
    print("Freeze verified:", digest)


if __name__ == "__main__":
    main()
