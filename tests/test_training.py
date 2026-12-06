# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest

from neuroforge import train
from neuroforge.train import build_example


class FakeTokenizer:
    eos_token = "<EOS>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "PROMPT "

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


def test_answer_only_labels():
    sample = build_example("Nice movie.", 1, FakeTokenizer(), max_length=32)
    assert len(sample["input_ids"]) == len(sample["labels"])
    assert sample["labels"][-1] != -100
    assert sample["labels"][0] == -100


def test_preserves_answer_when_truncating():
    sample = build_example("Long review", 0, FakeTokenizer(), max_length=20)
    assert len(sample["input_ids"]) == 20
    assert sum(value != -100 for value in sample["labels"]) > 0


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--epochs", "0"), ("--epochs", "nan"), ("--epochs", "inf"),
        ("--batch-size", "0"), ("--grad-accum", "-1"),
        ("--learning-rate", "0"), ("--learning-rate", "nan"),
        ("--learning-rate", "inf"), ("--max-length", "1"),
        ("--seed", "-1"), ("--seed", "4294967296"),
    ],
)
def test_invalid_cli_rejected_before_loading(monkeypatch, flag, value):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid arguments must be rejected before initialization")

    monkeypatch.setattr(train, "set_seed", unexpected)
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", unexpected)
    monkeypatch.setattr(train, "load_dataset", unexpected)
    with pytest.raises(SystemExit) as exc:
        train.main([flag, value])
    assert exc.value.code == 2
