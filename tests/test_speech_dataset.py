# NeuroForge AI
# Maintainer: Shahab Baloochi

import json
import wave
from dataclasses import replace

import numpy as np
import pytest

from neuroforge.speech_dataset import (
    SpeechRecord, assign_splits, prepare_manifest, read_manifest, resolve_audio,
    standardize, waveform_digest, load_prepared_audio,
)


def _records():
    return [SpeechRecord(f'u{i}', f's{i // 2}', f'u{i}.wav',
                         'happy' if i % 2 else 'sad') for i in range(12)]


def _write_audio(path, rate, frequency):
    x = 0.4 * np.sin(2 * np.pi * frequency * np.arange(rate // 10) / rate)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.rint(x * 32767).astype('<i2').tobytes())


def test_speaker_disjoint_reproducibility():
    records = _records()
    mapping = assign_splits(records, seed=7)
    assert mapping == assign_splits(reversed(records), seed=7)
    assert set(mapping.values()) == {'train', 'validation', 'test'}
    assert len(mapping) == 6


def test_explicit_speaker_leakage():
    records = [replace(r, split='train') for r in _records()]
    records[0] = replace(records[0], split='test')
    with pytest.raises(ValueError, match='Speaker leakage'):
        assign_splits(records)


def test_partial_split_rejected():
    records = _records()
    records[0] = replace(records[0], split='train')
    with pytest.raises(ValueError, match='every record'):
        assign_splits(records)


def test_explicit_splits_and_class_coverage():
    records = [SpeechRecord(f'u{i}', f's{i}', f'u{i}.wav', 'sad', split)
               for i, split in enumerate(('train', 'validation', 'test'))]
    assert assign_splits(records) == {'s0': 'train', 's1': 'validation', 's2': 'test'}
    records[-1] = replace(records[-1], emotion='happy')
    with pytest.raises(ValueError, match='Classes absent'):
        assign_splits(records)


@pytest.mark.parametrize('bad', ['../a.wav', '/a.wav', 'x/../../a.wav',
                                'C:/a.wav', r'x\a.wav', 'a.mp3'])
def test_manifest_paths(bad):
    with pytest.raises(ValueError, match='relative WAV'):
        SpeechRecord('u', 's', bad, 'sad')


@pytest.mark.parametrize('fault', ['duplicate_id', 'duplicate_path', 'empty', 'few_speakers'])
def test_manifest_integrity(fault):
    records = _records()
    if fault == 'duplicate_id':
        records[1] = replace(records[1], utterance_id=records[0].utterance_id)
    elif fault == 'duplicate_path':
        records[1] = replace(records[1], audio_path='./u0.wav')
    elif fault == 'empty':
        records = []
    else:
        records = records[:4]
    with pytest.raises(ValueError):
        assign_splits(records)


def test_symlink_escape(tmp_path):
    root = tmp_path / 'root'
    root.mkdir()
    target = tmp_path / 'outside.wav'
    target.touch()
    (root / 'escape.wav').symlink_to(target)
    with pytest.raises(ValueError, match='escapes'):
        resolve_audio(root, 'escape.wav')


@pytest.mark.parametrize('rate', [8000, 16000, 22050, 44100, 48000])
def test_resampling_contract(rate):
    x = 0.4 * np.sin(2 * np.pi * 220 * np.arange(rate // 5) / rate)
    y, gain = standardize(x, rate)
    assert len(y) == (len(x) * 16000 + rate - 1) // rate
    assert np.isfinite(y).all() and np.max(np.abs(y)) <= 1
    assert gain == 1
    assert np.sqrt(np.mean(y[200:-200] ** 2)) == pytest.approx(0.4 / np.sqrt(2), rel=0.02)


def test_downsampling_rejects_out_of_band_tone():
    rate = 48000
    t = np.arange(rate // 4) / rate
    y, _ = standardize(0.5 * np.sin(2 * np.pi * 12000 * t), rate)
    assert np.sqrt(np.mean(y[200:-200] ** 2)) < 0.01


def test_resample_peak_limited_and_short_signal():
    y, gain = standardize(np.ones(400), 8000)
    assert gain <= 1 and np.max(np.abs(y)) <= 1
    assert len(standardize(np.array([0.1]), 48000)[0]) == 1


def test_waveform_hash_includes_rate_and_normalizes_signed_zero():
    assert waveform_digest(np.array([-0.0, 0.2]), 8000) == waveform_digest(
        np.array([0.0, 0.2]), 8000)
    assert waveform_digest(np.zeros(2), 8000) != waveform_digest(np.zeros(2), 16000)


def test_prepare_real_wav_format_synthetic_fixture(tmp_path):
    records = _records()
    for i, r in enumerate(records):
        _write_audio(tmp_path / r.audio_path, [8000, 16000, 48000][i % 3], 200 + 11 * i)
    report = prepare_manifest(records, tmp_path, seed=8)
    assert report == prepare_manifest(list(reversed(records)), tmp_path, seed=8)
    assert report['target_sample_rate_hz'] == 16000
    assert len(report['records']) == len(records)
    assert sum(c['utterances'] for c in report['counts'].values()) == len(records)
    for r in report['records']:
        assert r['sample_count'] == 1600
        assert len(r['source_waveform_sha256']) == 64
        assert len(r['standardized_waveform_sha256']) == 64
    json.dumps(report, allow_nan=False)
    (tmp_path / records[-1].audio_path).write_bytes((tmp_path / records[0].audio_path).read_bytes())
    with pytest.raises(ValueError, match='Duplicate waveform'):
        prepare_manifest(records, tmp_path, seed=8)


def test_read_manifest_and_cli(tmp_path, monkeypatch):
    from dataclasses import asdict
    from neuroforge.speech_dataset import main

    records = _records()
    for i, r in enumerate(records):
        _write_audio(tmp_path / r.audio_path, 16000, 200 + 11 * i)
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('\n'.join(json.dumps(asdict(r)) for r in records), encoding='utf-8')
    assert read_manifest(manifest) == records
    output = tmp_path / 'output' / 'manifest.json'
    monkeypatch.setattr('sys.argv', ['speech_dataset', str(manifest), '--root', str(tmp_path),
                                    '--output-json', str(output)])
    main()
    assert len(json.loads(output.read_text())['records']) == len(records)
    manifest.write_text('{"unknown": 1}', encoding='utf-8')
    with pytest.raises(ValueError, match='line 1'):
        read_manifest(manifest)


def test_reload_integrity(tmp_path):
    records = _records()
    for i, record in enumerate(records):
        _write_audio(tmp_path / record.audio_path, 44100, 200 + 11 * i)
    report = prepare_manifest(records, tmp_path)
    row = report['records'][0]
    y = load_prepared_audio(row, tmp_path)
    assert len(y) == row['sample_count']
    assert waveform_digest(y, 16000) == row['standardized_waveform_sha256']
    with pytest.raises(ValueError, match='Standardized waveform changed'):
        load_prepared_audio({**row, 'sample_count': row['sample_count'] + 1}, tmp_path)
    _write_audio(tmp_path / row['audio_path'], 44100, 900)
    with pytest.raises(ValueError, match='Source waveform changed'):
        load_prepared_audio(row, tmp_path)


def test_cli_preserves_existing_output(tmp_path, monkeypatch):
    from neuroforge.speech_dataset import main

    target = tmp_path / 'already.json'
    target.write_text('preserve me', encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['speech_dataset', str(tmp_path / 'missing.jsonl'),
                                    '--root', str(tmp_path), '--output-json', str(target)])
    with pytest.raises(SystemExit):
        main()
    assert target.read_text(encoding='utf-8') == 'preserve me'
