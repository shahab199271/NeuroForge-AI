"""Partition-local transcript alignment for frozen fusion. Maintainer: Shahab Baloochi."""
import hashlib
import json
from pathlib import Path

import torch

from neuroforge.fusion_manifest import partition_rows


def transcript_digest(transcripts):
    payload = json.dumps(transcripts, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_transcripts(manifest, split, transcripts, expected_sha256):
    """Check exact partition membership and a separately recorded digest."""
    rows = partition_rows(manifest, split)
    ids = {row.utterance_id for row in rows}
    if not isinstance(transcripts, dict) or set(transcripts) != ids:
        raise ValueError("Transcript IDs must match partition")
    if any(value is not None and (not isinstance(value, str) or not value.strip())
           for value in transcripts.values()):
        raise ValueError("Invalid transcript")
    if transcript_digest(transcripts) != expected_sha256:
        raise ValueError("Transcript digest mismatch")
    return rows


def load_pinned_transcripts(path, manifest, split, pins):
    """Read one partition-local JSON map; reject duplicate JSON keys."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate transcript ID")
            result[key] = value
        return result

    transcripts = json.loads(Path(path).read_text(encoding="utf-8"),
                             object_pairs_hook=unique_pairs)
    expected = frozen_transcript_digest({"transcript_sha256": pins}, split)
    validate_transcripts(manifest, split, transcripts, expected)
    return transcripts


def attach_text(manifest, split, speech_embeddings, transcripts, encoder, *,
                expected_transcript_sha256):
    """Attach explicitly supplied transcripts; never infer text from emotion labels.

    Missing transcripts are represented by None, not by an empty embedding.
    Callers must supply a partition-local, independently pinned transcript map.
    """
    rows = validate_transcripts(manifest, split, transcripts, expected_transcript_sha256)
    if set(speech_embeddings) != {row.utterance_id for row in rows}:
        raise ValueError("Speech IDs must match partition")
    # Fail before any text inference if a late row has an invalid modality mask.
    for row in rows:
        _, _, mask = speech_embeddings[row.utterance_id]
        if mask.dtype != torch.bool or mask.shape != (2,) or mask.tolist() != [True, False]:
            raise ValueError("Expected speech-only input")
    result = {}
    for row in rows:
        key = row.utterance_id
        speech, _, _ = speech_embeddings[key]
        value = transcripts[key]
        vector = (torch.zeros(encoder.hidden_size) if value is None
                  else encoder.encode(value))
        if vector.shape != (encoder.hidden_size,) or not torch.isfinite(vector).all():
            raise ValueError("Invalid text embedding")
        result[key] = (speech, vector.detach().cpu().float(),
                       torch.tensor([True, value is not None]))
    return result


def frozen_transcript_digest(config, split):
    """Read an independently pinned partition digest from frozen configuration."""
    pins = config.get("transcript_sha256")
    if not isinstance(pins, dict) or set(pins) != {"train", "validation", "test"}:
        raise ValueError("All transcript partitions must be pinned")
    if any(not isinstance(value, str) or len(value) != 64
           or any(c not in "0123456789abcdef" for c in value)
           for value in pins.values()):
        raise ValueError("Invalid transcript digest")
    if split not in pins:
        raise ValueError("Unknown transcript partition")
    return pins[split]


def align_frozen_text(manifest, split, speech_embeddings, transcripts, encoder, config):
    """Align a partition using its frozen transcript digest and manifest order."""
    from neuroforge.fusion_manifest import align_embeddings

    embeddings = attach_text(
        manifest, split, speech_embeddings, transcripts, encoder,
        expected_transcript_sha256=frozen_transcript_digest(config, split),
    )
    return align_embeddings(manifest, split, embeddings)
