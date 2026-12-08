# NeuroForge AI
# Maintainer: Shahab Baloochi
"""Evaluate exactly one frozen candidate using a training-only linear probe."""
import platform

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .acoustic_baseline import acoustic_vector, evaluate, validate_prepared
from .experiment_freeze import verify_freeze
from .frozen_speech import FrozenSpeechEncoder, snapshot_digest
from .speech_dataset import load_prepared_audio


def _dependencies():
    import sklearn
    import transformers
    return dict(torch=str(torch.__version__), transformers=transformers.__version__,
                numpy=np.__version__, sklearn=sklearn.__version__,
                python=platform.python_version())


def _partition(rows, root, representation, encoder):
    vectors = []
    for row in rows:
        samples = load_prepared_audio(row, root)
        if representation == "acoustic":
            vector = acoustic_vector(samples)
        else:
            name = representation.split("+")[0]
            vector = encoder.encode(samples)[name]
            if representation.endswith("+acoustic"):
                vector = np.concatenate((vector, acoustic_vector(samples)))
        vectors.append(vector)
    return np.stack(vectors), np.asarray([row["emotion"] for row in rows])


def evaluate_frozen(manifest, report, record, expected_digest, source_revision,
                    root, *, model_directory=None, device="cpu"):
    """Verify provenance before decoding any audio; fit on train only.

    source_revision identifies the validation run, not the evaluator revision.
    The caller must independently retain the expected digest and revision.
    """
    fingerprint = None if model_directory is None else snapshot_digest(model_directory)
    verify_freeze(record, expected_digest, manifest, report, source_revision,
                  _dependencies(), fingerprint)
    labels = validate_prepared(manifest)
    if labels != report["labels"]:
        raise ValueError("Validation label inventory mismatch")
    chosen = next(row for row in report["candidates"]
                  if row["candidate"] == record["candidate"])
    rows = sorted(manifest["records"], key=lambda row: row["utterance_id"])
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        encoder = None
        if fingerprint is not None:
            encoder = FrozenSpeechEncoder(model_directory, device)
            if encoder.describe() != chosen["encoder"]:
                raise ValueError("Encoder metadata or device mismatch")
            if any(row["sample_count"] < encoder.min_samples for row in train + test):
                raise ValueError("Utterance too short for frozen encoder")
        train_x, train_y = _partition(train, root, record["representation"], encoder)
        if train_x.shape[1] != chosen["dimension"]:
            raise ValueError("Frozen feature dimension mismatch")
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=record["C"], class_weight="balanced", max_iter=3000,
            random_state=record["seed"]))
        model.fit(train_x, train_y)
        if list(model.classes_) != labels:
            raise RuntimeError("Unexpected classifier label order")
        test_x, test_y = _partition(test, root, record["representation"], encoder)
        metrics = evaluate(labels, test_y, model.predict_proba(test_x))
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn
    return {"schema_version": 1, "scope": "single frozen candidate held-out evaluation",
            "freeze_sha256": expected_digest, "candidate": record["candidate"],
            "seed": record["seed"], "test": metrics}
