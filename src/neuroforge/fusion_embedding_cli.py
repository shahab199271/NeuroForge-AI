"""Prepare train/validation speech or speech/text embeddings.

Held-out waveforms and test transcripts are never decoded here.
Maintainer: Shahab Baloochi.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from neuroforge.acoustic_baseline import acoustic_vector
from neuroforge.frozen_speech import FrozenSpeechEncoder, SNAPSHOT_FILES
from neuroforge.frozen_text import FrozenTextEncoder, verify_inventory
from neuroforge.fusion_manifest import partition_rows
from neuroforge.fusion_transcripts import attach_text, load_pinned_transcripts
from neuroforge.speech_dataset import load_prepared_audio


REPRESENTATIONS = ("last", "last4", "last+acoustic", "last4+acoustic")


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_development_embeddings(manifest, dataset_root, encoder_dir, *,
                                   representation="last4", device="cpu",
                                   text_encoder_dir=None, text_artifacts=None,
                                   transcript_pins=None, train_transcripts=None,
                                   validation_transcripts=None, text_max_length=128):
    """Read only train/validation waveforms after manifest/snapshot verification."""
    if representation not in REPRESENTATIONS:
        raise ValueError("Unsupported frozen speech representation")
    # Validate all split metadata before touching model files or waveforms.
    rows = {split: partition_rows(manifest, split)
            for split in ("train", "validation")}
    text_options = (text_encoder_dir, text_artifacts, transcript_pins,
                    train_transcripts, validation_transcripts)
    use_text = any(value is not None for value in text_options)
    transcripts = {}
    if use_text:
        if any(value is None for value in text_options):
            raise ValueError("All text encoder, transcript and digest inputs are required")
        transcripts = {
            split: load_pinned_transcripts(path, manifest, split, transcript_pins)
            for split, path in (("train", train_transcripts),
                                ("validation", validation_transcripts))
        }
        verify_inventory(text_encoder_dir, text_artifacts)
    directory = Path(encoder_dir).resolve(strict=True)
    inventories = {filename: _hash_file(directory / filename)
                   for filename in SNAPSHOT_FILES}
    encoder = FrozenSpeechEncoder(directory, device=device)
    if encoder.describe()["snapshot_sha256"] != encoder.fingerprint:
        raise ValueError("Encoder fingerprint changed")
    old_precision = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    result = {}
    metadata = {row["utterance_id"]: row for row in manifest["records"]}
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        text_encoder = (FrozenTextEncoder(
            text_encoder_dir, device=device, max_length=text_max_length,
            expected_artifacts=text_artifacts) if use_text else None)
        for split in ("train", "validation"):
            mapping = {}
            for row in rows[split]:
                samples = load_prepared_audio(metadata[row.utterance_id], dataset_root)
                features = encoder.encode(samples)
                base = "last4" if representation.startswith("last4") else "last"
                vector = np.asarray(features[base], dtype=np.float64)
                if representation.endswith("+acoustic"):
                    vector = np.concatenate((vector, acoustic_vector(samples)))
                if vector.ndim != 1 or not np.isfinite(vector).all():
                    raise ValueError("Non-finite or invalid encoder output")
                mapping[row.utterance_id] = (
                    torch.as_tensor(vector, dtype=torch.float32),
                    torch.zeros(1, dtype=torch.float32),
                    torch.tensor([True, False]))
            if text_encoder is not None:
                mapping = attach_text(
                    manifest, split, mapping, transcripts[split], text_encoder,
                    expected_transcript_sha256=transcript_pins[split])
            result[split] = mapping
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
    if any(_hash_file(directory / name) != checksum
           for name, checksum in inventories.items()):
        raise ValueError("Encoder artifacts changed during extraction")
    metadata = {
        "speech": {"family": encoder.family, "snapshot_sha256": encoder.fingerprint,
                   "representation": representation, "artifacts": inventories}}
    if use_text:
        verify_inventory(text_encoder_dir, text_artifacts)
        metadata["text"] = {
            "family": "bert", "artifacts": dict(text_artifacts),
            "max_length": text_max_length,
            "transcript_sha256": dict(transcript_pins),
        }
    return result, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="last4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--text-encoder-dir", type=Path)
    parser.add_argument("--text-artifacts-json", type=Path)
    parser.add_argument("--transcript-pins-json", type=Path)
    parser.add_argument("--train-transcripts", type=Path)
    parser.add_argument("--validation-transcripts", type=Path)
    parser.add_argument("--text-max-length", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or args.output_dir.is_symlink():
        raise ValueError("Output directory already exists")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    def read_optional(path):
        return json.loads(path.read_text(encoding="utf-8")) if path else None

    embeddings, inventory = extract_development_embeddings(
        manifest, args.dataset_root, args.encoder_dir,
        representation=args.representation, device=args.device,
        text_encoder_dir=args.text_encoder_dir,
        text_artifacts=read_optional(args.text_artifacts_json),
        transcript_pins=read_optional(args.transcript_pins_json),
        train_transcripts=args.train_transcripts,
        validation_transcripts=args.validation_transcripts,
        text_max_length=args.text_max_length)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".embeddings-staging-", dir=output.parent) as tmp:
        stage = Path(tmp)
        for split in ("train", "validation"):
            with (stage / f"{split}.pt").open("xb") as handle:
                torch.save(embeddings[split], handle)
        with (stage / "encoders.json").open("x", encoding="utf-8") as handle:
            json.dump(inventory, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        if output.exists() or args.output_dir.is_symlink():
            raise ValueError("Output directory appeared during extraction")
        stage.rename(output)
    print("Saved train and validation embeddings:", output)


if __name__ == "__main__":
    main()
