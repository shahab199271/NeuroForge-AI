"""Frozen fusion evaluation. Maintainer: Shahab Baloochi."""
from neuroforge.fusion_freeze import verify_fusion_freeze
from neuroforge.fusion_validation import evaluate_validation, validate_partitions


def evaluate_frozen_embeddings(record, expected_digest, *, evidence,
                               train_speakers, validation_speakers,
                               test_speakers, load_model, load_test, classes):
    """Verify evidence before invoking trusted local model and test loaders.

    Loaders must bind their inputs to the supplied checkpoint and manifest.
    This is an embedding-level orchestration primitive, not a corpus loader.
    """
    verify_fusion_freeze(record, expected_digest, **evidence)
    train = tuple(train_speakers)
    validation = tuple(validation_speakers)
    test = tuple(test_speakers)
    validate_partitions(train, validation)
    validate_partitions(train, test)
    validate_partitions(validation, test)
    model = load_model(evidence["checkpoint"])
    speech, text, available, labels = load_test(evidence["manifest"])
    if len(test) != labels.numel():
        raise ValueError("Held-out speaker count must match embedding rows")
    report = evaluate_validation(model, speech, text, available, labels,
                                 classes=classes)
    report["scope"] = "held-out fusion embeddings"
    report["freeze_sha256"] = expected_digest
    report["speakers"] = len(set(test))
    return report
