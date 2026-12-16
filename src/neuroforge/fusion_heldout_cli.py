"""Held-out speech or speech/text fusion evaluation gated by a freeze.

Maintainer: Shahab Baloochi.
"""
import argparse
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from neuroforge.acoustic_baseline import acoustic_vector
from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.frozen_speech import FrozenSpeechEncoder, snapshot_digest
from neuroforge.fusion_artifacts import verify_encoder_artifacts
from neuroforge.frozen_text import FrozenTextEncoder, verify_inventory
from neuroforge.fusion_manifest import align_embeddings, partition_rows
from neuroforge.fusion_transcripts import attach_text, load_pinned_transcripts
from neuroforge.fusion_validation import evaluate_validation
from neuroforge.fusion_verify_cli import verify_bundle
from neuroforge.speech_dataset import load_prepared_audio


def evaluate_heldout_bundle(evidence_dir, *, source_revision, encoder_dir,
                            dataset_root, device="cpu", expected_freeze_sha256=None,
                            text_encoder_dir=None, test_transcripts=None,
                            measure_performance=False):
    """Read held-out audio only after all persisted training evidence is verified."""
    directory = Path(evidence_dir)
    encoder_dir = Path(encoder_dir)
    roots = {"speech": encoder_dir}
    if text_encoder_dir is not None:
        roots["text"] = Path(text_encoder_dir)
    digest = verify_bundle(directory, source_revision=source_revision,
                           artifact_roots=roots,
                           expected_freeze_sha256=expected_freeze_sha256)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    encoders = config["encoders"]
    if set(encoders) not in ({"speech"}, {"speech", "text"}):
        raise ValueError("Unsupported frozen encoder combination")
    use_text = "text" in encoders
    if use_text != (test_transcripts is not None):
        raise ValueError("Test transcript input must match frozen text encoder")
    transcripts = None
    if use_text:
        if expected_freeze_sha256 is None:
            raise ValueError("Independent freeze SHA-256 required for text evaluation")
        text_spec = encoders["text"]
        pins = config.get("transcript_sha256")
        if text_spec.get("transcript_sha256") != pins:
            raise ValueError("Text encoder and frozen transcript digests differ")
        if (text_spec.get("family") != "bert"
                or type(text_spec.get("max_length")) is not int
                or text_spec["max_length"] < 2):
            raise ValueError("Invalid frozen text encoder specification")
        transcripts = load_pinned_transcripts(test_transcripts, manifest, "test", pins)
        verify_inventory(roots["text"], text_spec["artifacts"])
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
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected CPU or PyTorch CUDA/ROCm device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested but unavailable")
    if measure_performance and device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    model = model.to(device).eval()
    encoder = FrozenSpeechEncoder(encoder_dir, device=device)
    if encoder.fingerprint != spec["snapshot_sha256"]:
        raise ValueError("Loaded encoder does not match frozen snapshot")
    rows = partition_rows(manifest, "test")
    metadata = {row["utterance_id"]: row for row in manifest["records"]}
    old_precision = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    mapping = {}
    performance = {}
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        text_encoder = (FrozenTextEncoder(
            roots["text"], device=device, max_length=text_spec["max_length"],
            expected_artifacts=text_spec["artifacts"]) if use_text else None)
        if measure_performance and device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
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
            mapping[row.utterance_id] = (
                torch.as_tensor(speech_vector, dtype=torch.float32),
                torch.zeros(architecture["text_dim"], dtype=torch.float32),
                torch.tensor([True, False]))
        if text_encoder is not None:
            mapping = attach_text(
                manifest, "test", mapping, transcripts, text_encoder,
                expected_transcript_sha256=pins["test"])
            if not any(mask[1].item() for _, _, mask in mapping.values()):
                raise ValueError("Multimodal evaluation requires at least one test transcript")
        speech, text, available, labels = (
            tensor.to(device) for tensor in align_embeddings(manifest, "test", mapping))
        if (speech.shape[1] != architecture["speech_dim"]
                or text.shape[1] != architecture["text_dim"]):
            raise ValueError("Held-out embedding dimension differs from checkpoint")
        if architecture["classes"] != len(manifest["labels"]):
            raise ValueError("Held-out class count differs from checkpoint")
        metrics = evaluate_validation(
            model, speech, text, available, labels,
            classes=architecture["classes"])
        if measure_performance:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            performance = {
                "scope": "test audio loading, encoder inference, fusion and metrics",
                "elapsed_seconds": elapsed,
                "mean_seconds_per_utterance": elapsed / len(rows),
                "device": str(device), "torch": str(torch.__version__),
                "cuda_runtime": torch.version.cuda, "hip_runtime": torch.version.hip,
                "gpu_name": (torch.cuda.get_device_name(device)
                             if device.type == "cuda" else None),
                "peak_gpu_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                             if device.type == "cuda" else None),
            }
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    verify_encoder_artifacts(encoder_dir, spec["artifacts"])
    if snapshot_digest(encoder_dir) != spec["snapshot_sha256"]:
        raise ValueError("Encoder snapshot changed during held-out evaluation")
    if use_text:
        verify_inventory(roots["text"], text_spec["artifacts"])
    report = {"scope": ("held-out speech-text fusion-head evaluation" if use_text
                        else "held-out speech-only fusion-head evaluation"),
              "freeze_sha256": digest, "source_revision": source_revision,
              "samples": len(rows), "speakers": len({r.speaker_id for r in rows}),
              "labels": manifest["labels"],
              "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
              "uar": metrics["uar"]}
    if use_text:
        report["text_samples"] = sum(mask[1].item() for _, _, mask in mapping.values())
    if measure_performance:
        report["performance"] = performance
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--text-encoder-dir", type=Path)
    parser.add_argument("--test-transcripts", type=Path)
    parser.add_argument("--measure-performance", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-freeze-sha256", required=True)
    args = parser.parse_args(argv)
    output = args.output_json
    if output.suffix.lower() != ".json" or output.exists() or output.is_symlink():
        parser.error("Choose a new JSON output; never overwrite held-out evidence")
    result = evaluate_heldout_bundle(
        args.evidence_dir, source_revision=args.source_revision,
        encoder_dir=args.encoder_dir, dataset_root=args.dataset_root, device=args.device,
        expected_freeze_sha256=args.expected_freeze_sha256,
        text_encoder_dir=args.text_encoder_dir, test_transcripts=args.test_transcripts,
        measure_performance=args.measure_performance)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print("Held-out evaluation saved:", output)


if __name__ == "__main__":
    main()
