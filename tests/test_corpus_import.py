# NeuroForge AI
# Maintainer: Shahab Baloochi

import hashlib
import itertools
import json
import wave

import numpy as np
import pytest

from neuroforge import corpus_import
from neuroforge.corpus_import import (
    CREMA, RAVDESS, crema_record, import_corpus, ravdess_record, scan_corpus,
    verify_ravdess_archive,
)


@pytest.mark.parametrize('code,label', list(enumerate(RAVDESS, 1)))
def test_ravdess_emotion_mapping(code, label):
    row = ravdess_record(f'Actor_24/03-01-{code:02d}-01-02-01-24.wav')
    assert row.emotion == label
    assert row.speaker_id == 'ravdess:24'
    assert row.utterance_id == f'ravdess:03-01-{code:02d}-01-02-01-24'
    assert row.split is None


@pytest.mark.parametrize('name', [
    'Actor_01/01-01-03-01-01-01-01.wav', 'Actor_01/03-02-03-01-01-01-01.wav',
    'Actor_01/03-01-01-02-01-01-01.wav', 'Actor_01/03-01-09-01-01-01-01.wav',
    'Actor_02/03-01-03-01-01-01-01.wav', 'Actor_25/03-01-03-01-01-01-25.wav',
    'Actor_01/03-01-03-01-03-01-01.wav', 'Actor_01/03-01-03-01-01-03-01.wav',
    'Actor_01/03-01-03-01-01-01-01.WAV', 'Actor_01/invalid.wav',
])
def test_bad_ravdess_metadata(name):
    with pytest.raises(ValueError):
        ravdess_record(name)


@pytest.mark.parametrize('code,label', sorted(CREMA.items()))
def test_crema_emotion_mapping(code, label):
    row = crema_record(f'AudioWAV/1001_IEO_{code}_XX.wav')
    assert row.emotion == label
    assert row.speaker_id == 'crema-d:1001'
    assert row.utterance_id == f'crema-d:1001_IEO_{code}_XX'


@pytest.mark.parametrize('name', [
    '1000_IEO_ANG_XX.wav', '1092_IEO_ANG_XX.wav', '1001_BAD_ANG_XX.wav',
    '1001_IEO_BAD_XX.wav', '1001_IEO_ANG_NO.wav', '1001_IEO_ANG.wav',
])
def test_bad_crema_metadata(name):
    with pytest.raises(ValueError):
        crema_record(name)


def _ravdess_inventory(root):
    paths = []
    for actor, emotion, statement, repetition in itertools.product(
            range(1, 25), range(1, 9), (1, 2), (1, 2)):
        folder = root / f'Actor_{actor:02d}'
        folder.mkdir(exist_ok=True)
        for intensity in (1,) if emotion == 1 else (1, 2):
            path = folder / (f'03-01-{emotion:02d}-{intensity:02d}-'
                             f'{statement:02d}-{repetition:02d}-{actor:02d}.wav')
            path.touch()
            paths.append(path)
    return paths


def test_full_ravdess_filename_inventory(tmp_path):
    paths = _ravdess_inventory(tmp_path)
    rows = scan_corpus(tmp_path, 'ravdess')
    assert len(rows) == 1440
    assert len({r.speaker_id for r in rows}) == 24
    assert sum(r.emotion == 'neutral' for r in rows) == 96
    assert sum(r.emotion == 'happy' for r in rows) == 192
    paths[-1].unlink()
    with pytest.raises(ValueError, match='Expected 1440'):
        scan_corpus(tmp_path, 'ravdess')


def test_archive_checksum(tmp_path, monkeypatch):
    # A synthetic fixture tests checksum enforcement, not the real archive.
    path = tmp_path / 'fixture.zip'
    data = b'explicitly synthetic fixture'
    path.write_bytes(data)
    with pytest.raises(ValueError, match='official'):
        verify_ravdess_archive(path)
    monkeypatch.setattr(corpus_import, 'RAVDESS_ARCHIVE_MD5',
                        hashlib.md5(data, usedforsecurity=False).hexdigest())
    assert verify_ravdess_archive(path) == hashlib.sha256(data).hexdigest()


def test_import_requires_provenance(tmp_path):
    with pytest.raises(ValueError, match='license'):
        import_corpus(tmp_path, 'ravdess', source_version='fixture',
                      license_acknowledged=False)
    with pytest.raises(ValueError, match='version'):
        import_corpus(tmp_path, 'ravdess', source_version=' ',
                      license_acknowledged=True)
    with pytest.raises(ValueError, match='expected audio count'):
        scan_corpus(tmp_path, 'crema-d')


def test_crema_import_pipeline_synthetic_wav(tmp_path):
    # 91 invented speaker IDs with every class, not the actual CREMA-D data.
    count = 0
    for actor, code in itertools.product(range(1001, 1092), sorted(CREMA)):
        path = tmp_path / f'{actor}_IEO_{code}_XX.wav'
        count += 1
        data = np.arange(64, dtype='<i2') + count
        with wave.open(str(path), 'wb') as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(16000)
            out.writeframes(data.tobytes())
    records, report = import_corpus(
        tmp_path, 'crema-d', source_version='synthetic-fixture',
        license_acknowledged=True, expected_count=count)
    assert len(records) == 546
    assert report['corpus']['label_source'].startswith('intended acted emotion')
    assert report['corpus']['name'] == 'crema-d'
    assert report['corpus']['verified_archive_sha256'] is None
    assert all(not c['missing_labels'] for c in report['counts'].values())
    assert sum(c['speakers'] for c in report['counts'].values()) == 91
    json.dumps(report, allow_nan=False)
    (tmp_path / '1001_IEO_ANG_XX.wav').unlink()
    with pytest.raises(ValueError, match='Expected'):
        scan_corpus(tmp_path, 'crema-d', expected_count=count)
