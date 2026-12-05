# NeuroForge AI
# Maintainer: Shahab Baloochi

import pytest
import torch

from neuroforge.core import (
    SYSTEM_PROMPT, answer_token_ids, make_messages, parse_sentiment, predict, prompt_token_ids,
)
from neuroforge.train import build_example


def test_strict_parser():
    assert parse_sentiment(" positive \n") == "positive"
    assert parse_sentiment("negative") == "negative"
    assert parse_sentiment("probably positive") is None


def test_prompt():
    messages = make_messages("Great film.")
    assert len(messages) == 2
    assert "Great film." in messages[1]["content"]


class CharacterTokenizer:
    """Character-level fixture with visible template boundaries and special tokens."""
    eos_token = "~"
    eos_token_id = ord("~")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return ("<system>" + messages[0]["content"] + "</system>"
                + "<user>" + messages[1]["content"] + "</user><assistant>")

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(map(ord, text))}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(int(i)) for i in ids if int(i) != self.eos_token_id)


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(1))
        self.prompt = None

    def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
        assert not torch.is_grad_enabled()
        assert do_sample is False
        assert pad_token_id == ord("~")
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        self.prompt = input_ids[0].tolist()
        answer = torch.tensor([list(map(ord, "positive"))], device=input_ids.device)
        assert answer.shape[1] <= max_new_tokens
        return torch.cat((input_ids, answer), dim=1)


@pytest.mark.parametrize("review", ["Short review.", "BEGIN " + "middle " * 200 + " END"])
def test_prompt_is_identical_in_training_and_generation(review):
    tokenizer = CharacterTokenizer()
    model = RecordingModel()
    context = 256
    expected = prompt_token_ids(review, tokenizer, context)
    for label in (0, 1):
        row = build_example(review, label, tokenizer, context)
        answer = answer_token_ids(label, tokenizer)
        assert row["input_ids"] == expected + answer
        assert row["labels"] == [-100] * len(expected) + answer
        assert row["attention_mask"] == [1] * len(row["input_ids"])
        assert len(row["input_ids"]) <= context
    assert predict(review, tokenizer, model, max_length=context) == ("positive", "positive")
    assert model.prompt == expected
    rendered = tokenizer.decode(expected, skip_special_tokens=True)
    assert rendered.startswith("<system>" + SYSTEM_PROMPT + "</system>")
    assert rendered.endswith("</user><assistant>")
    if review.startswith("BEGIN"):
        assert "BEGIN" in rendered and " END" in rendered and "[...]" in rendered
    else:
        assert review in rendered and "[...]" not in rendered


@pytest.mark.parametrize("max_length", [True, 1, 0, -1, 2.5])
def test_invalid_context_length(max_length):
    with pytest.raises(ValueError, match="max_length"):
        prompt_token_ids("Review", CharacterTokenizer(), max_length)


@pytest.mark.parametrize("max_new_tokens", [False, 0, -1, 1.5])
def test_invalid_generation_budget(max_new_tokens):
    with pytest.raises(ValueError, match="max_new_tokens"):
        prompt_token_ids("Review", CharacterTokenizer(), 384, max_new_tokens)


@pytest.mark.parametrize("label", [True, -1, 2, "positive"])
def test_invalid_label(label):
    with pytest.raises(ValueError, match="label"):
        answer_token_ids(label, CharacterTokenizer())


def test_prompt_budget_and_eos_errors():
    tokenizer = CharacterTokenizer()
    with pytest.raises(ValueError, match="Review must"):
        prompt_token_ids(None, tokenizer)
    with pytest.raises(ValueError, match="cannot fit"):
        prompt_token_ids("Review", tokenizer, 12)
    tokenizer.eos_token = None
    with pytest.raises(ValueError, match="EOS"):
        answer_token_ids(1, tokenizer)


def test_empty_answer_rejected():
    class EmptyTokenizer(CharacterTokenizer):
        def __call__(self, text, *, add_special_tokens):
            return {"input_ids": []}

    with pytest.raises(ValueError, match="empty answer"):
        answer_token_ids(0, EmptyTokenizer())


def test_generation_budget_is_reserved_even_when_larger_than_label():
    tokenizer = CharacterTokenizer()
    ids = prompt_token_ids("text " * 200, tokenizer, 256, 32)
    assert len(ids) <= 224
    assert tokenizer.decode(ids, skip_special_tokens=True).endswith("</user><assistant>")
