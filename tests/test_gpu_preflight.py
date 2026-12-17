"""Runtime preflight regression. Maintainer: Shahab Baloochi."""
import pytest

from neuroforge.frozen_speech import SNAPSHOT_FILES
from neuroforge.frozen_text import FILES
from neuroforge.gpu_preflight import check_environment


def test_cpu_preflight_and_local_snapshot_checks(tmp_path):
    speech = tmp_path / "speech"
    text = tmp_path / "text"
    for directory, names in ((speech, SNAPSHOT_FILES), (text, FILES)):
        directory.mkdir()
        for name in names:
            (directory / name).write_bytes(b"fixture")
    report = check_environment("cpu", speech_dir=speech, text_dir=text)
    assert report["status"] == "passed"
    assert report["device"] == "cpu"
    assert report["gpu_name"] is None
    assert report["speech_files_checked"] and report["text_files_checked"]
    assert "torch" in report["dependencies"]
    (text / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        check_environment("cpu", text_dir=text)


def test_gpu_unavailable_is_rejected(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        check_environment("cuda:0")
