# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Shared prompts, strict sentiment parsing, and model inference."""
from __future__ import annotations

import torch

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_CONTEXT_LENGTH = 384
DEFAULT_GENERATION_TOKENS = 8
PROMPT_PROTOCOL = "sentiment-chat-head-tail-v1"
SYSTEM_PROMPT = (
    "Classify the sentiment of the movie review. "
    "Answer with exactly one lowercase word: positive or negative."
)


def make_messages(review: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Movie review: {review}"},
    ]


def answer_token_ids(label: int, tokenizer) -> list[int]:
    """Encode the supervised label and its EOS marker."""
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Sentiment label must be 0 or 1")
    if not isinstance(tokenizer.eos_token, str) or not tokenizer.eos_token:
        raise ValueError("Tokenizer must define an EOS token")
    answer = ("negative" if label == 0 else "positive") + tokenizer.eos_token
    ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("Tokenizer produced an empty answer")
    return ids


def prompt_token_ids(
    review: str,
    tokenizer,
    max_length: int = DEFAULT_CONTEXT_LENGTH,
    max_new_tokens: int = DEFAULT_GENERATION_TOKENS,
) -> list[int]:
    """Use one label-independent prompt budget in training and inference.

    Re-render the complete chat template when shortening the review; never
    remove system or assistant-template tokens by slicing the rendered IDs.
    A head/tail excerpt retains both the beginning and the conclusion.
    """
    if not isinstance(review, str):
        raise ValueError("Review must be text")
    if type(max_length) is not int or max_length < 2:
        raise ValueError("max_length must be an integer of at least two")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    reserve = max(max_new_tokens, *(len(answer_token_ids(i, tokenizer)) for i in (0, 1)))
    budget = max_length - reserve

    def render(text: str) -> list[int]:
        prompt = tokenizer.apply_chat_template(
            make_messages(text), tokenize=False, add_generation_prompt=True
        )
        return tokenizer(prompt, add_special_tokens=False)["input_ids"]

    full = render(review)
    if 0 < len(full) <= budget:
        return full
    best = render("")
    if not 0 < len(best) <= budget:
        raise ValueError("max_length cannot fit the chat template and answer budget")

    # Token counts are not strictly monotonic under subword tokenization.
    # Retain only candidates verified to fit; do not claim an optimal cut.
    low, high = 1, len(review) - 1
    while low <= high:
        retained = (low + high) // 2
        tail = retained // 2
        excerpt = review[:retained - tail] + "\n[...]\n"
        if tail:
            excerpt += review[-tail:]
        candidate = render(excerpt)
        if 0 < len(candidate) <= budget:
            best = candidate
            low = retained + 1
        else:
            high = retained - 1
    return best


def parse_sentiment(text: str) -> str | None:
    answer = text.strip().lower()
    return answer if answer in {"positive", "negative"} else None


def load_base_model(base_model: str = BASE_MODEL, four_bit: bool = False):
    """Load the unadapted foundation model for baseline inference."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    kwargs = {}
    if four_bit:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit inference requires a compatible CUDA installation")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=(
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            ),
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = (
            torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16 if torch.cuda.is_available() else torch.float32
        )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    base = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if not four_bit and torch.cuda.is_available():
        base = base.to("cuda")
    base.eval()
    return tokenizer, base


def load_model(adapter: str, base_model: str = BASE_MODEL, four_bit: bool = False):
    """Load an already-trained PEFT adapter; never silently use an untrained model."""
    from peft import PeftModel

    tokenizer, base = load_base_model(base_model, four_bit)
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    return tokenizer, model


def predict(
    review: str,
    tokenizer,
    model,
    max_new_tokens: int = DEFAULT_GENERATION_TOKENS,
    *,
    max_length: int = DEFAULT_CONTEXT_LENGTH,
) -> tuple[str | None, str]:
    ids = prompt_token_ids(review, tokenizer, max_length, max_new_tokens)
    device = next(model.parameters()).device
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    encoded = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(
        output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()
    return parse_sentiment(reply), reply
