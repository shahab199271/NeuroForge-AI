"""Local encoder artifact verification. Maintainer: Shahab Baloochi."""
import hashlib
import re
from pathlib import Path


def verify_encoder_artifacts(root, artifacts):
    """Verify every declared local artifact before constructing an encoder.

    Paths are relative to a trusted local root. No network access is performed.
    The caller must declare all weights, tokenizer and configuration files.
    """
    root = Path(root).resolve(strict=True)
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("Nonempty artifact inventory required")
    verified = {}
    for name, digest in sorted(artifacts.items()):
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            raise ValueError("Relative artifact path required")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid artifact SHA-256")
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Artifact outside root or not a file")
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Artifact digest mismatch: {name}")
        verified[name] = path
    return verified
