# NeuroForge AI
# Maintainer: Shahab Baloochi
"""Freeze a single validation-selected candidate before held-out evaluation."""
import math
import re

from .experiment_provenance import canonical_digest, verify_digest

SELECTION = "validation macro-F1, then UAR, smaller dimension, candidate ID"
DEPENDENCIES = ("torch", "transformers", "numpy", "sklearn", "python")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _rank(candidate):
    metrics = candidate["validation"]
    for key in ("macro_f1", "uar"):
        value = metrics[key]
        _require(type(value) in (int, float) and math.isfinite(value)
                 and 0 <= value <= 1, "Invalid validation metric")
    dimension = candidate["dimension"]
    _require(type(dimension) is int and dimension > 0, "Invalid dimension")
    return (-metrics["macro_f1"], -metrics["uar"], dimension, candidate["candidate"])


def build_freeze(manifest, report, source_revision):
    """Build a JSON record from one validation report, never from test scores.

    The caller must supply the actual clean source revision used for comparison.
    Multi-seed aggregate selection is deliberately not implemented here.
    """
    _require(isinstance(source_revision, str)
             and re.fullmatch(r"[0-9a-f]{40}", source_revision) is not None,
             "Invalid source revision")
    _require(report["schema_version"] == 1
             and report["scope"] == "validation-only frozen-encoder comparison"
             and report["test"] is None and report["selection"] == SELECTION,
             "Expected validation-only comparison")
    verify_digest(manifest, report["manifest_sha256"])
    seed = report["seed"]
    _require(type(seed) is int and 0 <= seed < 2**32, "Invalid seed")
    dependencies = {key: report[key] for key in DEPENDENCIES}
    _require(all(isinstance(v, str) and v.strip() for v in dependencies.values()),
             "Missing dependency version")
    candidates = report["candidates"]
    ids = [row["candidate"] for row in candidates]
    _require(bool(ids) and all(isinstance(v, str) and v for v in ids)
             and len(set(ids)) == len(ids), "Invalid candidate IDs")
    chosen = min(candidates, key=_rank)
    _require(chosen["candidate"] == report["selected_candidate"],
             "Selected candidate does not match validation ranking")
    representation = chosen["representation"]
    encoder = chosen["encoder"]
    fingerprint = None
    if encoder is None:
        _require(representation == "acoustic" and chosen["candidate"] == "acoustic",
                 "Invalid acoustic candidate")
    else:
        fingerprint = encoder["snapshot_sha256"]
        _require(_digest(fingerprint) and representation in
                 ("last", "last4", "last+acoustic", "last4+acoustic"),
                 "Invalid encoder representation or fingerprint")
        _require(chosen["candidate"] ==
                 f"{encoder['family']}:{fingerprint}:{representation}",
                 "Candidate identity mismatch")
    c = chosen["selected_C"]
    grid = report["regularization_candidates"]
    _require(bool(grid) and all(_positive(v) for v in grid)
             and _positive(c) and c in grid, "Invalid regularization")
    return {
        "schema_version": 1,
        "manifest_sha256": canonical_digest(manifest),
        "validation_sha256": canonical_digest(report),
        "source_revision": source_revision,
        "dependencies": dependencies,
        "selection": SELECTION,
        "candidate": chosen["candidate"],
        "encoder_sha256": fingerprint,
        "representation": representation,
        "C": c,
        "seed": seed,
    }


def verify_freeze(record, expected_digest, manifest, report, source_revision,
                  dependencies, encoder_sha256):
    """Reject changed provenance; expected digest must be stored independently."""
    verify_digest(record, expected_digest)
    expected = build_freeze(manifest, report, source_revision)
    _require(record == expected, "Freeze record does not match validation provenance")
    _require(dependencies == record["dependencies"], "Dependency version mismatch")
    _require(encoder_sha256 == record["encoder_sha256"], "Encoder fingerprint mismatch")
