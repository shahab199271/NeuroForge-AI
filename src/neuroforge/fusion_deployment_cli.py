"""Validation-only fusion deployment comparison. Maintainer: Shahab Baloochi."""
import argparse
import copy
import io
import json
import math
from pathlib import Path

import torch

from neuroforge.emotion_fusion import EmotionFusion
from neuroforge.fusion_benchmark import benchmark_fusion
from neuroforge.fusion_compression import quality_gate, quantize_fusion_cpu
from neuroforge.fusion_fit import fit_fusion
from neuroforge.fusion_fit_cli import _embeddings, _roots
from neuroforge.fusion_manifest import align_embeddings
from neuroforge.fusion_validation import evaluate_validation
from neuroforge.fusion_verify_cli import verify_bundle


def compare_deployment(teacher, architecture, manifest, train, validation, *,
                       device="cpu", student_hidden=32, epochs=20,
                       batch_size=32, seed=42, max_drop=0.02,
                       warmup=10, iterations=50, compare_amp=False):
    """Compare only development data; no held-out selection or model promotion."""
    if type(student_hidden) is not int or not 0 < student_hidden < architecture["hidden"]:
        raise ValueError("Student hidden width must be smaller than teacher width")
    if not math.isfinite(max_drop) or not 0 <= max_drop <= 1:
        raise ValueError("Invalid quality tolerance")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid training seed")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected CPU or PyTorch CUDA/ROCm device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested but unavailable")
    if compare_amp and device.type != "cuda":
        raise ValueError("AMP comparison requires a CUDA/ROCm GPU")
    val = tuple(x.to(device) for x in align_embeddings(manifest, "validation", validation))
    classes = architecture["classes"]
    teacher = copy.deepcopy(teacher).to(device).float().eval().requires_grad_(False)
    devices = ([device.index if device.index is not None else torch.cuda.current_device()]
               if device.type == "cuda" else [])
    old_precision = torch.get_float32_matmul_precision()
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            student = EmotionFusion(**{**architecture, "hidden": student_hidden}).to(device)
            optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
            fit = fit_fusion(student, optimizer, manifest, train, validation,
                             epochs=epochs, batch_size=batch_size, seed=seed, teacher=teacher)
        reference = evaluate_validation(teacher, *val, classes=classes)
        distilled = evaluate_validation(student, *val, classes=classes)
        bench_inputs = tuple(x[:1] for x in val[:3])
        profiles = {
            "teacher": benchmark_fusion(teacher, *bench_inputs,
                                        warmup=warmup, iterations=iterations),
            "student": benchmark_fusion(student, *bench_inputs,
                                        warmup=warmup, iterations=iterations),
        }
        amp = {}
        if compare_amp:
            for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
                if dtype == torch.bfloat16:
                    with torch.cuda.device(device):
                        supported = torch.cuda.is_bf16_supported()
                    if not supported:
                        amp[name] = {"status": "unsupported by PyTorch device query"}
                        continue
                with torch.autocast(device_type="cuda", dtype=dtype):
                    metrics = evaluate_validation(teacher, *val, classes=classes)
                    profile = benchmark_fusion(teacher, *bench_inputs,
                                               warmup=warmup, iterations=iterations)
                amp[name] = {
                    "status": "measured", "autocast_dtype": str(dtype),
                    "validation": metrics, "profile": profile,
                    "validation_gate": quality_gate(reference, metrics, max_drop=max_drop),
                }
        cpu_val = tuple(x.cpu() for x in val)
        teacher_cpu = teacher.cpu()
        reference_cpu = evaluate_validation(teacher_cpu, *cpu_val, classes=classes)
        quantized = quantize_fusion_cpu(teacher_cpu)
        int8 = evaluate_validation(quantized, *cpu_val, classes=classes)
        cpu_sample = tuple(x[:1] for x in cpu_val[:3])
        profiles["teacher_cpu"] = benchmark_fusion(
            teacher_cpu, *cpu_sample, warmup=warmup, iterations=iterations)
        profiles["teacher_int8_cpu"] = benchmark_fusion(
            quantized, *cpu_sample, warmup=warmup, iterations=iterations)
        return {
            "scope": "validation-only fusion deployment comparison",
            "device": str(device), "torch": str(torch.__version__),
            "cuda_runtime": torch.version.cuda, "hip_runtime": torch.version.hip,
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "max_macro_f1_and_uar_drop": max_drop,
            "student_hidden": student_hidden, "seed": seed,
            "distillation": {"temperature": 2.0, "alpha": 0.5,
                             "learning_rate": 0.001, "epochs": epochs,
                             "batch_size": batch_size},
            "teacher": reference, "student": distilled,
            "student_validation_gate": quality_gate(reference, distilled, max_drop=max_drop),
            "student_selected_epoch": fit["selected_epoch"],
            "teacher_cpu": reference_cpu, "teacher_int8_cpu": int8,
            "int8_cpu_validation_gate": quality_gate(reference_cpu, int8, max_drop=max_drop),
            "profiles": profiles, "gpu_autocast": amp,
            "promotion": "not frozen; no held-out evaluation authorized by this report",
        }
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--expected-freeze-sha256", required=True)
    parser.add_argument("--artifact-root", action="append", required=True)
    parser.add_argument("--train-embeddings", type=Path, required=True)
    parser.add_argument("--validation-embeddings", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--student-hidden", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-drop", type=float, default=0.02)
    parser.add_argument("--compare-amp", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args(argv)
    output = args.output_json
    if output.suffix.lower() != ".json" or output.exists() or output.is_symlink():
        parser.error("Choose a fresh JSON output")
    directory = args.evidence_dir
    anchor = verify_bundle(directory, source_revision=args.source_revision,
                           expected_freeze_sha256=args.expected_freeze_sha256,
                           artifact_roots=_roots(args.artifact_root))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    architecture = config["architecture"]
    checkpoint = torch.load(io.BytesIO((directory / "checkpoint.pt").read_bytes()),
                            weights_only=True, map_location="cpu")
    if checkpoint.get("architecture") != architecture:
        raise ValueError("Checkpoint architecture does not match frozen config")
    model = EmotionFusion(**architecture)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    report = compare_deployment(
        model, architecture, manifest, _embeddings(args.train_embeddings),
        _embeddings(args.validation_embeddings), device=args.device,
        student_hidden=args.student_hidden, epochs=args.epochs,
        batch_size=args.batch_size, seed=args.seed, max_drop=args.max_drop,
        warmup=args.warmup, iterations=args.iterations, compare_amp=args.compare_amp)
    report["teacher_freeze_sha256"] = anchor
    report["source_revision"] = args.source_revision
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
