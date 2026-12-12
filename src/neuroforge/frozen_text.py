"""Offline frozen text embeddings. Maintainer: Shahab Baloochi."""
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

import torch

FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")


def inventory(directory):
    root = Path(directory)
    result = {}
    for name in FILES:
        digest = hashlib.sha256()
        with (root / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


def verify_inventory(directory, expected):
    """Check a caller-pinned artifact inventory before model loading."""
    if not isinstance(expected, Mapping) or set(expected) != set(FILES):
        raise ValueError("Complete expected text artifact inventory required")
    pinned = dict(expected)
    if any(not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
           for v in pinned.values()):
        raise ValueError("Invalid expected SHA-256")
    actual = inventory(directory)
    if actual != pinned:
        raise ValueError("Text artifact SHA-256 mismatch")
    return actual


def masked_mean(hidden, mask):
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
        raise ValueError("Invalid token dimensions")
    if not ((mask == 0) | (mask == 1)).all() or not mask.any(dim=1).all():
        raise ValueError("Invalid attention mask")
    valid = mask.bool().unsqueeze(-1)
    values = torch.where(valid, hidden.float(), 0.0)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite token features")
    return values.sum(dim=1) / valid.sum(dim=1)


class FrozenTextEncoder:
    """BERT-family local snapshots; no network or remote code."""
    def __init__(self, directory, device="cpu", max_length=128, *, expected_artifacts):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Unsupported device")
        if type(max_length) is not int or max_length < 2:
            raise ValueError("Invalid maximum length")
        root = Path(directory).resolve(strict=True)
        self.artifacts = verify_inventory(root, expected_artifacts)
        from transformers import AutoConfig, AutoModel, PreTrainedTokenizerFast
        options = dict(local_files_only=True, trust_remote_code=False)
        config = AutoConfig.from_pretrained(str(root), **options)
        if config.model_type != "bert" or max_length > config.max_position_embeddings:
            raise ValueError("Unsupported text model or sequence length")
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"),
                                                    pad_token="[PAD]")
        self.model, info = AutoModel.from_pretrained(
            str(root), config=config, use_safetensors=True,
            output_loading_info=True, **options)
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Incomplete text model weights")
        self.model.to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.max_length = max_length
        self.hidden_size = config.hidden_size
        if inventory(root) != self.artifacts:
            raise ValueError("Text snapshot changed during loading")

    def encode(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Nonempty transcript required")
        inputs = self.tokenizer(text, truncation=True, max_length=self.max_length,
                                return_tensors="pt", return_attention_mask=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode(), torch.autocast(self.device.type, enabled=False):
            hidden = self.model(**inputs, return_dict=True).last_hidden_state
            return masked_mean(hidden, inputs["attention_mask"])[0].cpu().clone()
