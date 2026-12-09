"""Manifest-bound embedding alignment. Maintainer: Shahab Baloochi."""
import re

import torch

from neuroforge.speech_dataset import SpeechRecord, assign_splits


def partition_rows(manifest, split):
    """Validate metadata for all partitions before returning ordered rows."""
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    rows = manifest["records"]
    keys = ("utterance_id", "speaker_id", "audio_path", "emotion", "split")
    records = [SpeechRecord(**{key: row[key] for key in keys}) for row in rows]
    if any(record.split is None for record in records):
        raise ValueError("Explicit split required")
    assign_splits(records, manifest["seed"])
    for key in ("source_waveform_sha256", "standardized_waveform_sha256"):
        hashes = [row[key] for row in rows]
        if any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h)
               for h in hashes) or len(set(hashes)) != len(hashes):
            raise ValueError("Invalid or duplicate waveform hash")
    labels = manifest["labels"]
    if labels != sorted({r.emotion for r in records}):
        raise ValueError("Invalid class inventory")
    for name in ("train", "validation", "test"):
        if {r.emotion for r in records if r.split == name} != set(labels):
            raise ValueError("Incomplete partition class coverage")
    return tuple(sorted((r for r in records if r.split == split),
                        key=lambda r: r.utterance_id))


def align_embeddings(manifest, split, embeddings):
    """Require exact utterance IDs and derive labels from frozen metadata.

    Embeddings map utterance ID to (speech, text, modality mask) tensors.
    Feature extraction and encoder provenance are separate responsibilities.
    """
    rows = partition_rows(manifest, split)
    if set(embeddings) != {r.utterance_id for r in rows}:
        raise ValueError("Embedding IDs do not match partition")
    speech, text, masks = (torch.stack(items) for items in zip(
        *(embeddings[r.utterance_id] for r in rows)))
    if speech.ndim != 2 or text.ndim != 2 or masks.shape != (len(rows), 2):
        raise ValueError("Invalid embedding dimensions")
    if masks.dtype != torch.bool or not masks.any(dim=1).all():
        raise ValueError("Invalid modality mask")
    if not torch.isfinite(speech[masks[:, 0]]).all() or not torch.isfinite(
            text[masks[:, 1]]).all():
        raise ValueError("Non-finite available embeddings")
    labels = torch.tensor([manifest["labels"].index(r.emotion) for r in rows],
                          dtype=torch.long, device=speech.device)
    return speech, text, masks, labels
