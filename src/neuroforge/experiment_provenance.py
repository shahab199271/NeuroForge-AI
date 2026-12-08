# NeuroForge AI
# Maintainer: Shahab Baloochi
"""Canonical provenance digests for experiment freeze records."""
import hashlib
import json


def canonical_digest(document):
    """Hash a JSON document using the existing manifest digest convention.

    Reject nonfinite numbers rather than recording nonstandard JSON.
    This digest detects accidental changes, not malicious replacement of
    both a document and its expected digest.
    """
    payload = json.dumps(document, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_digest(document, expected):
    """Reject changed provenance before a caller proceeds to evaluation."""
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Expected a SHA-256 digest")
    if canonical_digest(document) != expected:
        raise ValueError("Experiment provenance digest mismatch")
