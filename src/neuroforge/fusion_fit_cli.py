"""Offline fusion training CLI: train/validation only, then immutable freeze.

Maintainer: Shahab Baloochi.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
import time

import torch

from neuroforge.fusion_fit_pipeline import fit_and_freeze


def _embeddings(path):
    # Load only tensors and primitive containers; do not deserialize arbitrary code.
    rows = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("Nonempty embedding mapping required")
    if any(not isinstance(key, str) or not isinstance(value, (tuple, list))
           or len(value) != 3 or not all(isinstance(t, torch.Tensor) for t in value)
           for key, value in rows.items()):
        raise ValueError("Embedding mapping must contain tensor triplets")
    return rows


def _roots(entries):
    roots = {}
    for entry in entries:
        name, delimiter, path = entry.partition("=")
        if not delimiter or not name.strip() or not path.strip() or name in roots:
            raise ValueError("Expected distinct --artifact-root NAME=PATH values")
        roots[name] = Path(path)
    return roots


def _json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-embeddings", type=Path, required=True)
    parser.add_argument("--validation-embeddings", type=Path, required=True)
    parser.add_argument("--encoders-json", type=Path, required=True)
    parser.add_argument("--artifact-root", action="append", required=True,
                        metavar="NAME=PATH")
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--transcript-pins-json", type=Path)
    parser.add_argument("--measure-performance", action="store_true")
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() or args.output_dir.is_symlink():
        raise ValueError("Output directory already exists; choose a fresh path")
    manifest = _json(args.manifest)
    encoders = _json(args.encoders_json)
    if "text" in encoders:
        if (args.transcript_pins_json is None or
                _json(args.transcript_pins_json) != encoders["text"].get("transcript_sha256")):
            raise ValueError("Independent transcript pins must match embedding metadata")
    elif args.transcript_pins_json is not None:
        raise ValueError("Transcript pins require a text encoder")
    dependencies = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": importlib.metadata.version("numpy"),
        "sklearn": importlib.metadata.version("scikit-learn"),
        "transformers": importlib.metadata.version("transformers"),
    }
    device = torch.device(args.device)
    if args.measure_performance and device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA/ROCm device requested but unavailable")
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = fit_and_freeze(
        manifest, _embeddings(args.train_embeddings),
        _embeddings(args.validation_embeddings),
        encoders=encoders, artifact_roots=_roots(args.artifact_root),
        dependencies=dependencies, source_revision=args.source_revision,
        hidden=args.hidden, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed, device=args.device)
    performance = None
    if args.measure_performance:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        performance = {
            "scope": "fit CLI embedding load, fitting, validation and freeze",
            "elapsed_seconds": time.perf_counter() - start,
            "freeze_sha256": result["digest"],
            "source_revision": args.source_revision,
            "device": str(device), "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "hip_runtime": torch.version.hip,
            "gpu_name": (torch.cuda.get_device_name(device) if device.type == "cuda" else None),
            "peak_gpu_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                         if device.type == "cuda" else None),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write all evidence privately before publishing the directory in one rename.
    with tempfile.TemporaryDirectory(prefix=".fusion-staging-", dir=output.parent) as tmp:
        stage = Path(tmp)
        with (stage / "checkpoint.pt").open("xb") as handle:
            handle.write(result["checkpoint"])
        for name, value in (
                ("manifest.json", manifest),
                ("encoders.json", encoders),
                ("freeze.json", result["record"]),
                ("config.json", result["config"]),
                ("dependencies.json", result["dependencies"]),
                ("validation.json", result["fit"]["validation"]),
                ("fit_history.json", result["fit"])):
            _save_json(stage / name, value)
        if performance is not None:
            _save_json(stage / "performance.json", performance)
        with (stage / "freeze.sha256").open("x", encoding="ascii") as handle:
            handle.write(result["digest"] + "\n")
        if output.exists() or args.output_dir.is_symlink():
            raise ValueError("Output directory appeared during training")
        stage.rename(output)
    print("Selected validation epoch:", result["fit"]["selected_epoch"])
    print("Freeze SHA-256:", result["digest"])
    print("Evidence saved:", output)


if __name__ == "__main__":
    main()
