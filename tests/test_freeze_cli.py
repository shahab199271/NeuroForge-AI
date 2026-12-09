# NeuroForge AI
# Maintainer: Shahab Baloochi
import json

import pytest

from neuroforge.experiment_freeze import DEPENDENCIES, SELECTION
from neuroforge.experiment_provenance import canonical_digest
from neuroforge.freeze_cli import main


def test_freeze_cli(tmp_path, capsys):
    manifest = {"records": []}
    report = {
        "schema_version": 1, "scope": "validation-only frozen-encoder comparison",
        "test": None, "selection": SELECTION, "seed": 42,
        "manifest_sha256": canonical_digest(manifest),
        "regularization_candidates": [1.0], "selected_candidate": "acoustic",
        "candidates": [{"candidate": "acoustic", "encoder": None,
                        "representation": "acoustic", "selected_C": 1.0,
                        "dimension": 1, "validation": {"macro_f1": .5, "uar": .5}}],
        **{key: "1.0" for key in DEPENDENCIES},
    }
    m, v, out = (tmp_path / name for name in ("manifest.json", "validation.json", "freeze.json"))
    m.write_text(json.dumps(manifest))
    v.write_text(json.dumps(report))
    args = ["freeze", str(m), str(v), "--source-revision", "a" * 40,
            "--output-json", str(out)]
    main(args)
    record = json.loads(out.read_text())
    assert capsys.readouterr().out.strip() == canonical_digest(record)
    assert record["candidate"] == "acoustic"
    with pytest.raises(FileExistsError):
        main(args)
    assert json.loads(out.read_text()) == record
