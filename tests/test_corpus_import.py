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

def _write_pcm(path, value):
    data = np.arange(64, dtype='<i2') + value
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(data.astype('<i2').tobytes())


def test_scan_rejects_non_directory_and_unknown_corpus(tmp_path):
    path = tmp_path / 'file'
    path.touch()
    with pytest.raises(ValueError, match='directory'):
        scan_corpus(path, 'ravdess')
    with pytest.raises(ValueError, match='Unsupported'):
        scan_corpus(tmp_path, 'unknown')
    with pytest.raises(ValueError, match='1440'):
        scan_corpus(tmp_path, 'ravdess', expected_count=1439)


def test_scan_rejects_duplicate_ids_and_missing_crema_actor(tmp_path):
    for actor in range(1001, 1091):
        (tmp_path / f'{actor}_IEO_ANG_XX.wav').touch()
    (tmp_path / '1001_IEO_SAD_XX.wav').touch()
    with pytest.raises(ValueError, match='missing expected speakers'):
        scan_corpus(tmp_path, 'crema-d', expected_count=91)
    folder = tmp_path / 'copy'
    folder.mkdir()
    (folder / '1001_IEO_ANG_XX.wav').touch()
    with pytest.raises(ValueError, match='Repeated corpus'):
        scan_corpus(tmp_path, 'crema-d', expected_count=92)


def test_archive_option_rejected_for_crema(tmp_path):
    with pytest.raises(ValueError, match='only defined'):
        import_corpus(tmp_path, 'crema-d', source_version='fixture',
                      license_acknowledged=True, archive=tmp_path / 'unused.zip')


def test_missing_expected_corpus_labels(tmp_path):
    for actor in range(1001, 1092):
        _write_pcm(tmp_path / f'{actor}_IEO_ANG_XX.wav', actor)
    with pytest.raises(ValueError, match='missing expected emotion'):
        import_corpus(tmp_path, 'crema-d', source_version='fixture',
                      license_acknowledged=True, expected_count=91)


def test_heldout_missing_class_is_rejected(tmp_path):
    from neuroforge.speech_dataset import assign_splits

    # Determine the fixed speaker allocation before constructing the fixture.
    records = [crema_record(f'{actor}_IEO_ANG_XX.wav') for actor in range(1001, 1092)]
    mapping = assign_splits(records, seed=42)
    count = 0
    for actor in range(1001, 1092):
        for code in sorted(CREMA):
            if code == 'SAD' and mapping[f'crema-d:{actor}'] != 'train':
                continue
            count += 1
            _write_pcm(tmp_path / f'{actor}_IEO_{code}_XX.wav', count)
    with pytest.raises(ValueError, match='Class coverage incomplete'):
        import_corpus(tmp_path, 'crema-d', source_version='fixture',
                      license_acknowledged=True, expected_count=count)


def test_ravdess_full_synthetic_audio_cli(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    root = tmp_path / 'audio'
    root.mkdir()
    for i, path in enumerate(_ravdess_inventory(root), 1):
        _write_pcm(path, i)
    output = tmp_path / 'reports' / 'manifest.json'
    # No archive supplied: this is a full synthetic filename/PCM inventory.
    monkeypatch.setattr(sys, 'argv', [
        'corpus_import', '--corpus', 'ravdess', '--root', str(root),
        '--source-version', 'synthetic-fixture', '--acknowledge-license',
        '--output-json', str(output)])
    monkeypatch.delitem(sys.modules, 'neuroforge.corpus_import', raising=False)
    runpy.run_module('neuroforge.corpus_import', run_name='__main__')
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report['corpus']['name'] == 'ravdess'
    assert report['corpus']['license'] == 'CC-BY-NC-SA-4.0'
    assert len(report['records']) == 1440
    assert {key: val['utterances'] for key, val in report['counts'].items()} == {
        'train': 960, 'validation': 240, 'test': 240}
    assert all(not c['missing_labels'] for c in report['counts'].values())
    assert report['split_policy'] == 'ravdess-actor-parity-stratified-sha256-16-4-4-v1'
    for split, count in [('train', 8), ('validation', 2), ('test', 2)]:
        assert report['counts'][split]['actor_id_strata'] == {'odd': count, 'even': count}
        speakers = {r['speaker_id'] for r in report['records'] if r['split'] == split}
        assert len(speakers) == 2 * count
        assert sum(int(actor[-2:]) % 2 for actor in speakers) == count
    assert 'Audited 1440' in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['extension', 'existing', 'dangling'])
def test_corpus_cli_preserves_outputs(tmp_path, monkeypatch, fault):
    output = tmp_path / ('report.txt' if fault == 'extension' else 'report.json')
    if fault == 'existing':
        output.write_text('preserve', encoding='utf-8')
    elif fault == 'dangling':
        output.symlink_to(tmp_path / 'absent')
    monkeypatch.setattr('sys.argv', [
        'corpus_import', '--corpus', 'ravdess', '--root', str(tmp_path),
        '--source-version', 'fixture', '--acknowledge-license',
        '--output-json', str(output)])
    with pytest.raises(SystemExit) as exc:
        corpus_import.main()
    assert exc.value.code == 2
    if fault == 'existing':
        assert output.read_text() == 'preserve'
    elif fault == 'dangling':
        assert output.is_symlink() and not output.exists()
    else:
        assert not output.exists()


def test_invalid_metadata_boundaries():
    for name in ('Actor_00/03-01-03-01-01-01-00.wav',
                 'Actor_01/03-01-03-03-01-01-01.wav',
                 'Actor_01/03-01-00-01-01-01-01.wav',
                 'Actor_01/03-01-03-01-00-01-01.wav',
                 'Actor_01/03-01-03-01-01-00-01.wav',
                 'Actor_01/03-01-3x-01-01-01-01.wav'):
        with pytest.raises(ValueError):
            ravdess_record(name)
    for name in ('a001_IEO_ANG_XX.wav', '1001_IEO_ANG_XX.WAV'):
        with pytest.raises(ValueError):
            crema_record(name)


@pytest.mark.parametrize('seed', [0, 42, 99, 2**63 - 1])
def test_balanced_ravdess_split_invariants(seed):
    from neuroforge.corpus_import import _balanced_ravdess_records
    from neuroforge.speech_dataset import assign_splits

    records = [ravdess_record(f'Actor_{i:02d}/03-01-03-01-01-01-{i:02d}.wav')
               for i in range(1, 25)]
    actual = _balanced_ravdess_records(records, seed)
    reverse = _balanced_ravdess_records(list(reversed(records)), seed)
    expected = {r.speaker_id: r.split for r in actual}
    assert expected == {r.speaker_id: r.split for r in reverse}
    assert assign_splits(actual, seed) == expected
    for split, count in [('train', 8), ('validation', 2), ('test', 2)]:
        ids = [int(actor[-2:]) for actor, part in expected.items() if part == split]
        assert len(ids) == 2 * count
        assert sum(i % 2 for i in ids) == count


@pytest.mark.parametrize('seed', [True, -1, 2**63, 1.5])
def test_balanced_ravdess_rejects_bad_seed(seed):
    from neuroforge.corpus_import import _balanced_ravdess_records

    with pytest.raises(ValueError, match='nonnegative signed'):
        _balanced_ravdess_records([], seed)
