# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Strict local imports of official RAVDESS speech and CREMA-D WAV layouts."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re

from .speech_dataset import SpeechRecord, prepare_manifest


RAVDESS = ('neutral', 'calm', 'happy', 'sad', 'angry', 'fearful',
           'disgust', 'surprised')
CREMA = {'ANG': 'angry', 'DIS': 'disgust', 'FEA': 'fearful',
         'HAP': 'happy', 'NEU': 'neutral', 'SAD': 'sad'}
CREMA_SENTENCES = frozenset('IEO TIE IOM IWW TAI MTI IWL ITH DFA ITS TSI WSI'.split())
RAVDESS_ARCHIVE_MD5 = 'bc696df654c87fed845eb13823edef8a'


def verify_ravdess_archive(path):
    """Check the official published MD5 for transfer integrity, plus SHA-256."""
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != RAVDESS_ARCHIVE_MD5:
        raise ValueError('Archive differs from the official RAVDESS speech release')
    return sha.hexdigest()


def ravdess_record(relative):
    path = Path(relative)
    fields = path.stem.split('-')
    if (path.suffix != '.wav' or len(fields) != 7
            or any(re.fullmatch(r'[0-9]{2}', part) is None for part in fields)):
        raise ValueError(f'Invalid RAVDESS WAV name: {relative}')
    modality, channel, emotion, intensity, statement, repetition, actor = map(int, fields)
    if (modality != 3 or channel != 1 or not 1 <= emotion <= 8
            or intensity not in (1, 2) or (emotion == 1 and intensity != 1)
            or statement not in (1, 2) or repetition not in (1, 2)
            or not 1 <= actor <= 24 or path.parent.name != f'Actor_{actor:02d}'):
        raise ValueError(f'Invalid RAVDESS speech metadata: {relative}')
    return SpeechRecord('ravdess:' + path.stem, f'ravdess:{actor:02d}',
                        path.as_posix(), RAVDESS[emotion - 1])


def crema_record(relative):
    path = Path(relative)
    fields = path.stem.split('_')
    if path.suffix != '.wav' or len(fields) != 4:
        raise ValueError(f'Invalid CREMA-D WAV name: {relative}')
    actor, sentence, emotion, intensity = fields
    if (re.fullmatch(r'[0-9]{4}', actor) is None or not 1001 <= int(actor) <= 1091
            or sentence not in CREMA_SENTENCES or emotion not in CREMA
            or intensity not in ('LO', 'MD', 'HI', 'XX')):
        raise ValueError(f'Invalid CREMA-D metadata: {relative}')
    return SpeechRecord('crema-d:' + path.stem, 'crema-d:' + actor,
                        path.as_posix(), CREMA[emotion])


def scan_corpus(root, corpus, *, expected_count=None):
    """Validate a complete audio release before generating split metadata.

    Do not silently drop malformed files, missing actors, or missing
    RAVDESS trials. CREMA-D expected count must be declared from the exact
    acquired version because distributed versions can differ.
    """
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Corpus root must be a directory')
    if corpus not in ('ravdess', 'crema-d'):
        raise ValueError('Unsupported corpus')
    if corpus == 'ravdess':
        if expected_count not in (None, 1440):
            raise ValueError('Official RAVDESS speech requires 1440 clips')
        parse = ravdess_record
        expected_count = 1440
        expected_speakers = {f'ravdess:{i:02d}' for i in range(1, 25)}
    else:
        if type(expected_count) is not int or expected_count < 91:
            raise ValueError('Declare the expected audio count for the CREMA-D release')
        parse = crema_record
        expected_speakers = {f'crema-d:{i}' for i in range(1001, 1092)}
    files = sorted(path for path in root.rglob('*') if path.suffix.lower() == '.wav')
    rows = [parse(path.relative_to(root)) for path in files]
    if len({r.utterance_id for r in rows}) != len(rows):
        raise ValueError('Repeated corpus utterance identifiers')
    if len(rows) != expected_count:
        raise ValueError(f'Expected {expected_count} audio clips, found {len(rows)}')
    if {r.speaker_id for r in rows} != expected_speakers:
        raise ValueError('Corpus is missing expected speakers')
    if corpus == 'ravdess':
        counts = Counter(r.speaker_id for r in rows)
        if set(counts.values()) != {60}:
            raise ValueError('RAVDESS requires all 60 speech trials per actor')
    return rows


def _balanced_ravdess_records(records, seed):
    """Fixed 8/2/2 actor allocation within each official actor-ID stratum.

    RAVDESS documents odd actor IDs as male and even IDs as female.
    This is release metadata, not an inference from the audio. The caller
    has already validated the complete 24-actor inventory.
    """
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Seed must be a nonnegative signed 64-bit integer')
    assignment = {}
    for parity in (0, 1):
        ids = [f'ravdess:{i:02d}' for i in range(1, 25) if i % 2 == parity]
        ranked = sorted(ids, key=lambda actor: (
            hashlib.sha256(f'{seed}:{actor}'.encode('utf-8')).digest(), actor))
        for index, actor in enumerate(ranked):
            assignment[actor] = ('train' if index < 8 else
                                 'validation' if index < 10 else 'test')
    return [replace(record, split=assignment[record.speaker_id]) for record in records]


def import_corpus(root, corpus, *, source_version, license_acknowledged, seed=42,
                  expected_count=None, archive=None):
    if license_acknowledged is not True:
        raise ValueError('Review the corpus license and explicitly acknowledge permitted use')
    if not isinstance(source_version, str) or not source_version.strip():
        raise ValueError('Record the acquired corpus version or revision')
    if archive is not None and corpus != 'ravdess':
        raise ValueError('Published archive checksum is only defined for RAVDESS')
    archive_sha = verify_ravdess_archive(archive) if archive is not None else None
    records = scan_corpus(root, corpus, expected_count=expected_count)
    if corpus == 'ravdess':
        records = _balanced_ravdess_records(records, seed)
    report = prepare_manifest(records, root, seed)
    if corpus == 'ravdess':
        report['split_policy'] = 'ravdess-actor-parity-stratified-sha256-16-4-4-v1'
        for split, counts in report['counts'].items():
            actors = {r.speaker_id for r in records if r.split == split}
            counts['actor_id_strata'] = dict(sorted(Counter(
                'odd' if int(actor.rsplit(':', 1)[1]) % 2 else 'even'
                for actor in actors).items()))
    expected_labels = set(RAVDESS) if corpus == 'ravdess' else set(CREMA.values())
    if set(report['labels']) != expected_labels:
        raise ValueError('Corpus is missing expected emotion classes')
    if any(v['missing_labels'] for v in report['counts'].values()):
        raise ValueError('Class coverage incomplete; define a speaker-disjoint explicit split')
    report['corpus'] = {
        'name': corpus, 'source_version': source_version.strip(),
        'official_source': ('https://doi.org/10.5281/zenodo.1188976' if corpus == 'ravdess'
                            else 'https://github.com/CheyneyComputerScience/CREMA-D'),
        'license': ('CC-BY-NC-SA-4.0' if corpus == 'ravdess' else 'ODbL-1.0 and DbCL-1.0'),
        'label_source': 'intended acted emotion encoded in the official filename',
        'license_acknowledged_by_caller': True,
        'verified_archive_sha256': archive_sha,
    }
    return records, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', choices=('ravdess', 'crema-d'), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source-version', required=True)
    parser.add_argument('--expected-count', type=int)
    parser.add_argument('--ravdess-archive', type=Path)
    parser.add_argument('--acknowledge-license', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_json
    if output.suffix.lower() != '.json' or output.exists() or output.is_symlink():
        parser.error('Choose a new .json output file')
    _, report = import_corpus(
        args.root, args.corpus, source_version=args.source_version,
        license_acknowledged=args.acknowledge_license, seed=args.seed,
        expected_count=args.expected_count, archive=args.ravdess_archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write('\n')
    print(f"Audited {len(report['records'])} labeled corpus utterances")


if __name__ == '__main__':
    main()
