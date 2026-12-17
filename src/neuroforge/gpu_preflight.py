"""Offline environment and device preflight. Maintainer: Shahab Baloochi."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform

from neuroforge.frozen_speech import SNAPSHOT_FILES
from neuroforge.frozen_text import FILES as TEXT_FILES


DEPENDENCIES = {
    "torch": "torch", "numpy": "numpy", "scipy": "scipy", "sklearn": "scikit-learn",
    "transformers": "transformers", "safetensors": "safetensors",
}


def _local_files(directory, names):
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Local model directory not found: {root}")
    missing = [name for name in names if not (root / name).is_file()
               or (root / name).stat().st_size == 0]
    if missing:
        raise ValueError("Missing or empty local model files: " + ", ".join(missing))


def check_environment(device="cuda:0", *, speech_dir=None, text_dir=None):
    """Import speech dependencies and execute a small FP32 operation.

    This does not load model weights, check corpus licensing, or validate model
    accuracy. CUDA and ROCm both use the torch.cuda device API.
    """
    versions = {}
    for module, distribution in DEPENDENCIES.items():
        importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)
    import torch

    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Select CPU or PyTorch CUDA/ROCm device")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable: activate a compatible PyTorch GPU environment")
    if speech_dir is not None:
        _local_files(speech_dir, SNAPSHOT_FILES)
    if text_dir is not None:
        _local_files(text_dir, TEXT_FILES)
    # The result must be exact for this integer-valued FP32 matrix.
    x = torch.tensor([[1., 2.], [3., 4.]], device=target)
    expected = torch.tensor([[7., 10.], [15., 22.]])
    with torch.inference_mode():
        actual = x @ x
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    return {
        "scope": "environment and FP32 device smoke test only",
        "python": platform.python_version(),
        "dependencies": versions,
        "device": str(target),
        "gpu_name": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
        "cuda_runtime": torch.version.cuda,
        "hip_runtime": torch.version.hip,
        "speech_files_checked": speech_dir is not None,
        "text_files_checked": text_dir is not None,
        "status": "passed",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--speech-dir", type=Path)
    parser.add_argument("--text-dir", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(check_environment(args.device, speech_dir=args.speech_dir,
                                       text_dir=args.text_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
