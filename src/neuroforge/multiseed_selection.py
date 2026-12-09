# NeuroForge AI
# Maintainer: Shahab Baloochi
"""Prespecified validation-only aggregation; never inspect held-out scores."""
from statistics import mean

from .experiment_freeze import build_freeze, DEPENDENCIES, _rank
from .experiment_provenance import canonical_digest

SEEDS = (42, 43, 44)
RULE = "mean validation macro-F1, mean UAR, smaller dimension, candidate ID"


def aggregate_selection(manifest, reports, source_revision):
    """Rank identical candidate inventories across the three fixed seeds."""
    if sorted(r["seed"] for r in reports) != list(SEEDS):
        raise ValueError("Expected exactly seeds 42, 43, 44")
    reports = sorted(reports, key=lambda r: r["seed"])
    for report in reports:
        build_freeze(manifest, report, source_revision)
    first = reports[0]
    keys = (*DEPENDENCIES, "labels", "regularization_candidates", "precision_policy")
    for report in reports[1:]:
        if any(report.get(k) != first.get(k) for k in keys):
            raise ValueError("Inconsistent validation protocol")
    inventories = [{c["candidate"]: c for c in r["candidates"]} for r in reports]
    if any(set(i) != set(inventories[0]) for i in inventories):
        raise ValueError("Inconsistent candidate inventory")
    candidates = []
    for name in sorted(inventories[0]):
        rows = [i[name] for i in inventories]
        for row in rows:
            _rank(row)
            if any(row[k] != rows[0][k] for k in
                   ("dimension", "encoder", "representation")):
                raise ValueError("Inconsistent candidate metadata")
        candidates.append({
            "candidate": name,
            "dimension": rows[0]["dimension"],
            "validation": {k: mean(r["validation"][k] for r in rows)
                           for k in ("macro_f1", "uar")},
            "regularization_by_seed": [r["selected_C"] for r in rows],
        })
    chosen = min(candidates, key=_rank)
    return {
        "schema_version": 1, "scope": "multi-seed validation selection",
        "selection": RULE, "seeds": list(SEEDS),
        "source_revision": source_revision,
        "manifest_sha256": canonical_digest(manifest),
        "validation_sha256": [canonical_digest(r) for r in reports],
        "selected_candidate": chosen["candidate"], "candidates": candidates,
        "test": None,
    }


def build_multiseed_freeze(manifest, reports, source_revision):
    """Freeze the aggregate winner and its prespecified seed-42 probe."""
    aggregate = aggregate_selection(manifest, reports, source_revision)
    report = next(r for r in reports if r["seed"] == SEEDS[0])
    candidate = next(c for c in report["candidates"]
                     if c["candidate"] == aggregate["selected_candidate"])
    # The single-candidate projection is deterministic and is never persisted
    # without the original report digests and aggregate selection.
    projection = dict(report, candidates=[candidate],
                      selected_candidate=candidate["candidate"])
    probe = build_freeze(manifest, projection, source_revision)
    return {"schema_version": 1, "aggregate": aggregate, "probe": probe}


def evaluate_multiseed(manifest, reports, record, expected_digest,
                       source_revision, root, **kwargs):
    """Verify all original reports before delegating to the frozen evaluator."""
    from .experiment_provenance import verify_digest
    from .heldout_evaluation import evaluate_frozen

    verify_digest(record, expected_digest)
    if record != build_multiseed_freeze(manifest, reports, source_revision):
        raise ValueError("Multi-seed freeze provenance mismatch")
    report = next(r for r in reports if r["seed"] == SEEDS[0])
    candidate = next(c for c in report["candidates"]
                     if c["candidate"] == record["probe"]["candidate"])
    projection = dict(report, candidates=[candidate],
                      selected_candidate=candidate["candidate"])
    result = evaluate_frozen(
        manifest, projection, record["probe"], canonical_digest(record["probe"]),
        source_revision, root, **kwargs)
    return dict(result, freeze_sha256=expected_digest,
                scope="multi-seed selected candidate held-out evaluation")
