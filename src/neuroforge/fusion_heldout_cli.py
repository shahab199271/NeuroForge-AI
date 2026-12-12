"""Held-out speech-only fusion evaluation, gated by an immutable freeze.

Maintainer: Shahab Baloochi.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch

from neuroforge.acoustic_baseline import acoustic_vector
from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.frozen_speech import FrozenSpeechEncoder, snapshot_digest
from neuroforge.fusion_artifacts import verify_encoder_artifacts
from neuroforge.fusion_manifest import partition_rows
from neuroforge.fusion_validation import evaluate_validation
from neuroforge.fusion_verify_cli import verify_bundle
from neuroforge.speech_dataset import load_prepared_audio


def evaluate_heldout_bundle(evidence_dir, *, source_revision, encoder_dir,
                            dataset_root, device="cpu", expected_freeze_sha256=None):
    """Read held-out audio only after all persisted training evidence is verified."""
    directory = Path(evidence_dir)
    encoder_dir = Path(encoder_dir)
    digest = verify_bundle(directory, source_revision=source_revision,
                           artifact_roots={"speech": encoder_dir},
                           expected_freeze_sha256=expected_freeze_sha256)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    encoders = config["encoders"]
    if set(encoders) != {"speech"}:
        raise ValueError("Only speech-only frozen encoder evaluation is supported")
    spec = encoders["speech"]
    representation = spec.get("representation")
    if representation not in ("last", "last4", "last+acoustic", "last4+acoustic"):
        raise ValueError("Frozen speech representation is required")
    if not isinstance(spec.get("snapshot_sha256"), str) or (
            snapshot_digest(encoder_dir) != spec["snapshot_sha256"]):
        raise ValueError("Speech encoder snapshot differs from frozen metadata")
    checkpoint = torch.load(
        io.BytesIO((directory / "checkpoint.pt").read_bytes()),
        map_location="cpu", weights_only=True)
    architecture = config["architecture"]
    if checkpoint.get("architecture") != architecture:
        raise ValueError("Checkpoint architecture does not match frozen config")
    model = EmotionFusion(**architecture)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device(device)
    model = model.to(device).eval()
    encoder = FrozenSpeechEncoder(encoder_dir, device=device)
    if encoder.fingerprint != spec["snapshot_sha256"]:
        raise ValueError("Loaded encoder does not match frozen snapshot")
    rows = partition_rows(manifest, "test")
    metadata = {row["utterance_id"]: row for row in manifest["records"]}
    old_precision = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    speech_rows = []
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for row in rows:
            samples = load_prepared_audio(metadata[row.utterance_id], dataset_root)
            embeddings = encoder.encode(samples)
            name = "last4" if representation.startswith("last4") else "last"
            speech_vector = np.asarray(embeddings[name], dtype=np.float64)
            if representation.endswith("+acoustic"):
                speech_vector = np.concatenate(
                    (speech_vector, acoustic_vector(samples)))
            if speech_vector.ndim != 1 or not np.isfinite(speech_vector).all():
                raise ValueError("Invalid held-out speech representation")
            speech_rows.append(torch.as_tensor(speech_vector, dtype=torch.float32))
        speech = torch.stack(speech_rows).to(device)
        text = torch.zeros((len(rows), architecture["text_dim"]), device=device)
        available = torch.tensor([[True, False]] * len(rows), device=device)
        labels = torch.tensor(
            [manifest["labels"].index(row.emotion) for row in rows],
            dtype=torch.long, device=device)
        if speech.shape[1] != architecture["speech_dim"]:
            raise ValueError("Held-out embedding dimension differs from checkpoint")
        metrics = evaluate_validation(
            model, speech, text, available, labels,
            classes=architecture["classes"])
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    verify_encoder_artifacts(encoder_dir, spec["artifacts"])
    if snapshot_digest(encoder_dir) != spec["snapshot_sha256"]:
        raise ValueError("Encoder snapshot changed during held-out evaluation")
    return {"scope": "held-out speech-only fusion-head evaluation",
            "freeze_sha256": digest, "source_revision": source_revision,
            "samples": len(rows), "speakers": len({r.speaker_id for r in rows}),
            "labels": manifest["labels"],
            "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
            "uar": metrics["uar"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-freeze-sha256", required=True)
    args = parser.parse_args(argv)
    output = args.output_json
    if output.suffix.lower() != ".json" or output.exists() or output.is_symlink():
        parser.error("Choose a new JSON output; never overwrite held-out evidence")
    result = evaluate_heldout_bundle(
        args.evidence_dir, source_revision=args.source_revision,
        encoder_dir=args.encoder_dir, dataset_root=args.dataset_root, device=args.device,
        expected_freeze_sha256=args.expected_freeze_sha256)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print("Held-out speech-only evaluation saved:", output)


if __name__ == "__main__":
    main()
