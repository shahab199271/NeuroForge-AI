# NeuroForge AI
# Maintainer: Shahab Baloochi
import copy

import pytest

from neuroforge.experiment_freeze import DEPENDENCIES, SELECTION
from neuroforge.experiment_provenance import canonical_digest
from neuroforge.multiseed_selection import aggregate_selection


def inputs():
    manifest = {"records": []}
    reports = []
    fingerprint = "b" * 64
    candidate = f"wavlm:{fingerprint}:last"
    for seed, score in zip((42, 43, 44), (.9, .4, .4)):
        rows = [
            {"candidate": "acoustic", "encoder": None,
             "representation": "acoustic", "selected_C": 1.0,
             "dimension": 12, "validation": {"macro_f1": .6, "uar": .6}},
            {"candidate": candidate, "encoder": {"family": "wavlm",
             "snapshot_sha256": fingerprint}, "representation": "last",
             "selected_C": 1.0, "dimension": 24,
             "validation": {"macro_f1": score, "uar": score}},
        ]
        reports.append({
            "schema_version": 1, "scope": "validation-only frozen-encoder comparison",
            "test": None, "selection": SELECTION, "seed": seed,
            "manifest_sha256": canonical_digest(manifest),
            "regularization_candidates": [1.0],
            "selected_candidate": candidate if score > .6 else "acoustic",
            "candidates": rows, **{k: "1.0" for k in DEPENDENCIES},
        })
    return manifest, reports


def test_aggregate_is_order_independent():
    manifest, reports = inputs()
    result = aggregate_selection(manifest, reports, "a" * 40)
    assert result["selected_candidate"] == "acoustic"
    assert result["test"] is None
    assert result == aggregate_selection(manifest, reports[::-1], "a" * 40)


@pytest.mark.parametrize("change", ["seed", "test", "dimension", "dependency"])
def test_inconsistent_reports_rejected(change):
    manifest, reports = inputs()
    reports = copy.deepcopy(reports)
    if change == "seed":
        reports[1]["seed"] = 42
    elif change == "test":
        reports[1]["test"] = {"macro_f1": 1.0}
    elif change == "dimension":
        reports[1]["candidates"][1]["dimension"] = 25
    else:
        reports[1]["torch"] = "2.0"
    with pytest.raises(ValueError):
        aggregate_selection(manifest, reports, "a" * 40)


def test_cli_multiseed_freeze(tmp_path, capsys):
    import json
    from neuroforge.freeze_cli import main
    from neuroforge.multiseed_selection import build_multiseed_freeze

    manifest, reports = inputs()
    paths = []
    for index, document in enumerate([manifest, *reports]):
        path = tmp_path / f"input-{index}.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        paths.append(str(path))
    output = tmp_path / "freeze.json"
    args = ["freeze", *paths, "--source-revision", "a" * 40,
            "--output-json", str(output)]
    main(args)
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record == build_multiseed_freeze(manifest, reports, "a" * 40)
    assert record["probe"]["seed"] == 42
    assert record["probe"]["candidate"] == "acoustic"
    assert capsys.readouterr().out.strip() == canonical_digest(record)
    with pytest.raises(FileExistsError):
        main(args)


def test_multiseed_rejects_changed_report_before_evaluation(tmp_path):
    from neuroforge.multiseed_selection import build_multiseed_freeze, evaluate_multiseed

    manifest, reports = inputs()
    revision = "a" * 40
    record = build_multiseed_freeze(manifest, reports, revision)
    reports[1]["candidates"][1]["validation"]["macro_f1"] = .41
    with pytest.raises(ValueError, match="provenance mismatch"):
        evaluate_multiseed(manifest, reports, record, canonical_digest(record),
                           revision, tmp_path)
