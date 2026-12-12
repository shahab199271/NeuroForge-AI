"""Prepare train/validation embeddings from a verified local speech encoder.

This is a speech-only baseline until independently verified text features
are supplied. Held-out waveforms are never decoded here.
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
from neuroforge.fusion_manifest import partition_rows
from neuroforge.speech_dataset import load_prepared_audio


REPRESENTATIONS = ("last", "last4", "last+acoustic", "last4+acoustic")


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_development_embeddings(manifest, dataset_root, encoder_dir, *,
                                   representation="last4", device="cpu"):
    """Read only train/validation waveforms after manifest/snapshot verification."""
    if representation not in REPRESENTATIONS:
        raise ValueError("Unsupported frozen speech representation")
    # Validate all split metadata before touching model files or waveforms.
    rows = {split: partition_rows(manifest, split)
            for split in ("train", "validation")}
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
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for split in ("train", "validation"):
            mapping = {}
            for row in rows[split]:
                samples = load_prepared_audio(
                    next(item for item in manifest["records"]
                         if item["utterance_id"] == row.utterance_id), dataset_root)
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
    return result, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path, required=True)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="last4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or args.output_dir.is_symlink():
        raise ValueError("Output directory already exists")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    embeddings, inventory = extract_development_embeddings(
        manifest, args.dataset_root, args.encoder_dir,
        representation=args.representation, device=args.device)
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
    print("Saved train and validation speech-only embeddings:", output)


if __name__ == "__main__":
    main()
