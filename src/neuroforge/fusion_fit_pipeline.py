"""Reproducible, manifest-bound fusion fitting and checkpoint freeze.

Maintainer: Shahab Baloochi.
"""
import io
import math

import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.experiment_provenance import canonical_digest
from neuroforge.fusion_artifacts import verify_encoder_artifacts
from neuroforge.fusion_fit import fit_fusion
from neuroforge.fusion_freeze import freeze_fusion, verify_fusion_freeze
from neuroforge.fusion_manifest import align_embeddings
from neuroforge.frozen_text import verify_inventory
from neuroforge.fusion_transcripts import frozen_transcript_digest


def fit_and_freeze(manifest, train_embeddings, validation_embeddings, *,
                   encoders, artifact_roots, dependencies, source_revision,
                   hidden=64, epochs=20, batch_size=32, learning_rate=0.001,
                   seed=42, device="cpu"):
    """Train without held-out embeddings; bind the selected checkpoint to evidence.

    Each encoder's on-disk files must match its declared SHA-256 inventory.
    Returns in-memory evidence; the CLI persists it without overwriting files.
    The returned accuracy values are validation measurements, not test results.
    """
    if type(hidden) is not int or hidden < 1:
        raise ValueError("Positive integer hidden dimension required")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid training seed")
    if type(learning_rate) not in (int, float) or not (
            math.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError("Positive finite learning rate required")
    if not isinstance(encoders, dict) or not encoders:
        raise ValueError("Encoder inventory required")
    if not isinstance(artifact_roots, dict) or set(artifact_roots) != set(encoders):
        raise ValueError("Artifact roots must match encoder inventory")
    for name, spec in encoders.items():
        if not isinstance(spec, dict) or "artifacts" not in spec:
            raise ValueError("Encoder artifact inventory required")
        verify_encoder_artifacts(artifact_roots[name], spec["artifacts"])

    # This validates all manifest splits without looking at held-out features.
    speech, text, train_masks, _ = align_embeddings(manifest, "train", train_embeddings)
    check_speech, check_text, validation_masks, _ = align_embeddings(
        manifest, "validation", validation_embeddings)
    pins = None
    if "text" in encoders:
        spec = encoders["text"]
        pins = spec.get("transcript_sha256")
        frozen_transcript_digest({"transcript_sha256": pins}, "train")
        if (spec.get("family") != "bert" or type(spec.get("max_length")) is not int
                or spec["max_length"] < 2):
            raise ValueError("Invalid frozen text encoder specification")
        verify_inventory(artifact_roots["text"], spec["artifacts"])
        if not train_masks[:, 1].any() or not validation_masks[:, 1].any():
            raise ValueError("Multimodal fitting requires text in train and validation")
    if speech.shape[1] != check_speech.shape[1] or text.shape[1] != check_text.shape[1]:
        raise ValueError("Train and validation embedding dimensions differ")
    classes = len(manifest["labels"])
    if classes < 2:
        raise ValueError("At least two emotion classes required")
    architecture = {"speech_dim": speech.shape[1], "text_dim": text.shape[1],
                    "hidden": hidden, "classes": classes}
    config = {
        "seed": seed,
        "representation": "speech-text embeddings",
        # Stable Phase 4.6 freeze protocol token; detailed tie-break below.
        "selection_rule": "validation macro_f1",
        "selection_tiebreak": "validation UAR, then earliest epoch",
        "precision_policy": "float32 fusion head; TF32 disabled during fitting",
        "encoders": encoders,
        "architecture": architecture,
        "training": {"optimizer": "Adam", "learning_rate": float(learning_rate),
                     "epochs": epochs, "batch_size": batch_size},
    }
    if pins is not None:
        config["transcript_sha256"] = dict(pins)
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected CPU or PyTorch CUDA/ROCm device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested but unavailable")
    cuda_devices = ([device.index if device.index is not None
                     else torch.cuda.current_device()] if device.type == "cuda" else [])
    old_precision = torch.get_float32_matmul_precision()
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            model = EmotionFusion(**architecture).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            fit = fit_fusion(model, optimizer, manifest, train_embeddings,
                             validation_embeddings, epochs=epochs, batch_size=batch_size,
                             seed=seed)
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
    if fit["selection_rule"] != (
            "validation macro-F1, then UAR, earliest epoch"):
        raise ValueError("Training selection policy changed")
    for name, spec in encoders.items():
        verify_encoder_artifacts(artifact_roots[name], spec["artifacts"])
    payload = io.BytesIO()
    torch.save({"architecture": architecture, "model_state_dict": model.state_dict()},
               payload)
    checkpoint = payload.getvalue()
    record = freeze_fusion(checkpoint=checkpoint, manifest=manifest,
                           validation=fit["validation"], config=config,
                           source_revision=source_revision,
                           dependencies=dependencies)
    digest = canonical_digest(record)
    verify_fusion_freeze(record, digest, checkpoint=checkpoint, manifest=manifest,
                         validation=fit["validation"], config=config,
                         source_revision=source_revision, dependencies=dependencies)
    return {"checkpoint": checkpoint, "record": record, "digest": digest,
            "fit": fit, "config": config, "dependencies": dependencies}
