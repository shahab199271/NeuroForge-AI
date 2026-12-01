# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Prepare local labeled speech with reproducible, speaker-disjoint splits."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

import numpy as np

from .acoustic_features import MAX_SECONDS, _signal, read_pcm16


TARGET_RATE = 16000
LABELS = frozenset({'neutral', 'calm', 'happy', 'sad', 'angry', 'fearful',
                    'disgust', 'surprised'})
SPLITS = ('train', 'validation', 'test')


@dataclass(frozen=True)
class SpeechRecord:
    utterance_id: str
    speaker_id: str
    audio_path: str
    emotion: str
    split: str | None = None

    def __post_init__(self):
        for value in (self.utterance_id, self.speaker_id, self.audio_path, self.emotion):
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError('Manifest fields must be nonempty trimmed strings')
        if self.emotion not in LABELS:
            raise ValueError(f'Unsupported emotion label: {self.emotion}')
        if self.split is not None and self.split not in SPLITS:
            raise ValueError('Unknown split')
        path = PurePosixPath(self.audio_path)
        if (path.is_absolute() or '..' in path.parts or '\\' in self.audio_path
                or ':' in self.audio_path or path.suffix.lower() != '.wav'):
            raise ValueError('Expected a relative WAV path within dataset root')


def read_manifest(path):
    records = []
    with Path(path).open(encoding='utf-8') as source:
        for index, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                records.append(SpeechRecord(**json.loads(line)))
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Invalid manifest line {index}: {exc}') from exc
    return records


def _validate_records(records):
    if not records:
        raise ValueError('Manifest is empty')
    if len({r.utterance_id for r in records}) != len(records):
        raise ValueError('Duplicate utterance ID')
    if len({PurePosixPath(r.audio_path) for r in records}) != len(records):
        raise ValueError('Duplicate audio path')
    if len({r.speaker_id for r in records}) < 3:
        raise ValueError('At least three distinct speakers required')


def assign_splits(records, seed=42):
    """Honor complete explicit assignments, or hash-rank speakers 70/15/15.

    Fractions apply to speaker counts, not utterance counts. Small datasets
    need at least one speaker in each split. No class-balance guarantee.
    """
    records = tuple(records)
    _validate_records(records)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Seed must be a nonnegative signed 64-bit integer')
    explicit = [r.split is not None for r in records]
    if any(explicit) and not all(explicit):
        raise ValueError('Provide split for every record or for none')
    if all(explicit):
        mapping = {}
        for r in records:
            previous = mapping.setdefault(r.speaker_id, r.split)
            if previous != r.split:
                raise ValueError('Speaker leakage between splits')
    else:
        speakers = sorted({r.speaker_id for r in records}, key=lambda s: (
            hashlib.sha256(f'{seed}:{s}'.encode('utf-8')).digest(), s))
        n = len(speakers)
        test_n = max(1, round(0.15 * n))
        val_n = max(1, round(0.15 * n))
        train_n = n - test_n - val_n
        mapping = {s: ('train' if i < train_n else 'validation'
                       if i < train_n + val_n else 'test')
                   for i, s in enumerate(speakers)}
    if set(mapping.values()) != set(SPLITS):
        raise ValueError('Every split must contain at least one speaker')
    train_labels = {r.emotion for r in records if mapping[r.speaker_id] == 'train'}
    missing = {r.emotion for r in records} - train_labels
    if missing:
        raise ValueError(f'Classes absent from training split: {sorted(missing)}; '
                         'choose an appropriate explicit split before training')
    return mapping


def resolve_audio(root, relative):
    root = Path(root).resolve(strict=True)
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Audio path escapes dataset root or is not a regular file')
    return path


def standardize(samples, rate):
    """Anti-aliased polyphase conversion to 16 kHz, without hard clipping."""
    x = _signal(samples, rate)
    if rate == TARGET_RATE:
        return x, 1.0
    from scipy.signal import resample_poly

    gcd = math.gcd(rate, TARGET_RATE)
    y = resample_poly(x, TARGET_RATE // gcd, rate // gcd,
                      window=('kaiser', 5.0), padtype='constant')
    # Polyphase output uses ceil(N * target / source). Keep this convention
    # rather than truncating a short valid recording to zero samples.
    if not 1 <= y.size <= TARGET_RATE * MAX_SECONDS or not np.isfinite(y).all():
        raise ValueError('Invalid resampled waveform')
    peak = float(np.max(np.abs(y)))
    gain = 1.0 / peak if peak > 1.0 else 1.0
    y = y * gain
    # Rounding at full scale must not violate the acoustic input contract.
    return _signal(np.clip(y, -1.0, 1.0), TARGET_RATE), gain


def waveform_digest(samples, rate):
    """Hash decoded mono float64 samples, normalizing signed zero."""
    x = np.asarray(samples, dtype='<f8')
    x = np.where(x == 0, 0.0, x).astype('<f8', copy=False)
    h = hashlib.sha256(f'{rate}:{x.size}:'.encode('ascii'))
    h.update(x.tobytes())
    return h.hexdigest()


def prepare_manifest(records, root, seed=42):
    """Audit all audio before returning metadata; never modify source files.

    Reject identical decoded or standardized waveforms anywhere in the
    corpus, including copies at different paths. This is not a near-duplicate
    detector or verification of the supplied speaker identities.
    """
    records = tuple(records)
    mapping = assign_splits(records, seed)
    seen_source, seen_target, seen_paths = set(), set(), set()
    rows = []
    for r in sorted(records, key=lambda row: row.utterance_id):
        path = resolve_audio(root, r.audio_path)
        if path in seen_paths:
            raise ValueError(f'Duplicate resolved path: {r.utterance_id}')
        seen_paths.add(path)
        x, rate = read_pcm16(path)
        source_hash = waveform_digest(x, rate)
        y, gain = standardize(x, rate)
        target_hash = waveform_digest(y, TARGET_RATE)
        if source_hash in seen_source or target_hash in seen_target:
            raise ValueError(f'Duplicate waveform: {r.utterance_id}')
        seen_source.add(source_hash)
        seen_target.add(target_hash)
        rows.append({
            **asdict(r), 'split': mapping[r.speaker_id],
            'source_rate_hz': rate, 'source_samples': int(x.size),
            'sample_rate_hz': TARGET_RATE, 'sample_count': int(y.size),
            'duration_seconds': y.size / TARGET_RATE,
            'resample_peak_gain': gain, 'source_waveform_sha256': source_hash,
            'standardized_waveform_sha256': target_hash,
        })
    labels = sorted({r.emotion for r in records})
    counts = {}
    for split in SPLITS:
        subset = [r for r in rows if r['split'] == split]
        counts[split] = {
            'utterances': len(subset),
            'speakers': len({r['speaker_id'] for r in subset}),
            'label_counts': dict(sorted(Counter(r['emotion'] for r in subset).items())),
            'missing_labels': sorted(set(labels) - {r['emotion'] for r in subset}),
        }
    import scipy
    return {
        'schema_version': 1, 'target_sample_rate_hz': TARGET_RATE,
        'seed': seed, 'split_policy': ('explicit' if records[0].split is not None
                                      else 'sha256-ranked-speakers-70-15-15'),
        'numpy': np.__version__, 'scipy': scipy.__version__,
        'labels': labels, 'counts': counts, 'records': rows,
    }


def load_prepared_audio(row, root):
    """Reload a prepared utterance, rejecting changed source or target data."""
    record = SpeechRecord(**{key: row[key] for key in
                            ('utterance_id', 'speaker_id', 'audio_path', 'emotion', 'split')})
    x, rate = read_pcm16(resolve_audio(root, record.audio_path))
    if (rate != row['source_rate_hz'] or x.size != row['source_samples']
            or waveform_digest(x, rate) != row['source_waveform_sha256']):
        raise ValueError(f'Source waveform changed: {record.utterance_id}')
    y, gain = standardize(x, rate)
    if (row['sample_rate_hz'] != TARGET_RATE or y.size != row['sample_count']
            or gain != row['resample_peak_gain']
            or waveform_digest(y, TARGET_RATE) != row['standardized_waveform_sha256']):
        raise ValueError(f'Standardized waveform changed: {record.utterance_id}')
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    if args.output_json.suffix.lower() != '.json':
        parser.error('Output must have a .json extension')
    if args.output_json.exists() or args.output_json.is_symlink():
        parser.error('Output already exists; choose a new file to preserve source data')
    report = prepare_manifest(read_manifest(args.manifest), args.root, args.seed)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open('x', encoding='utf-8') as output:
        output.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"Audited {len(report['records'])} labeled utterances")


if __name__ == '__main__':
    main()
