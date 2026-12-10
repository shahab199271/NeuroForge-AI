"""Manifest-bound held-out evaluation. Maintainer: Shahab Baloochi."""
from neuroforge.fusion_artifacts import verify_encoder_artifacts
from neuroforge.fusion_freeze import verify_fusion_freeze
from neuroforge.fusion_manifest import align_embeddings, partition_rows
from neuroforge.fusion_validation import evaluate_validation


def evaluate_frozen_corpus(record, expected_digest, *, evidence,
                           load_model, extract_embeddings, artifact_roots=None):
    """Use trusted local callbacks only after verifying frozen evidence.

    The extractor receives ordered test rows and the frozen encoder
    configuration and verified local artifact paths. It must verify audio
    before inference.
    """
    verify_fusion_freeze(record, expected_digest, **evidence)
    manifest = evidence["manifest"]
    rows = partition_rows(manifest, "test")
    config = evidence["config"]
    encoders = config.get("encoders")
    if not isinstance(encoders, dict) or not encoders:
        raise ValueError("Frozen encoder configuration required")
    if not isinstance(artifact_roots, dict) or set(artifact_roots) != set(encoders):
        raise ValueError("Local artifact roots must match frozen encoders")
    verified = {}
    for name, spec in encoders.items():
        if not isinstance(spec, dict) or "artifacts" not in spec:
            raise ValueError("Frozen encoder artifact inventory required")
        verified[name] = verify_encoder_artifacts(
            artifact_roots[name], spec["artifacts"])
    model = load_model(evidence["checkpoint"])
    embeddings = extract_embeddings(rows, encoders, verified)
    speech, text, masks, labels = align_embeddings(manifest, "test", embeddings)
    report = evaluate_validation(model, speech, text, masks, labels,
                                 classes=len(manifest["labels"]))
    report.update(scope="held-out fusion embeddings",
                  freeze_sha256=expected_digest,
                  speakers=len({row.speaker_id for row in rows}))
    return report
