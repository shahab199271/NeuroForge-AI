# NeuroForge AI
# Maintainer: Shahab Baloochi

import json

import numpy as np
import pytest

from neuroforge.acoustic_benchmark import benchmark, _workload, REFERENCE_HZ


def test_measured_acoustic_report():
    report = benchmark([8000, 16000], [0.1], warmup=1, iterations=2)
    assert report['not_speech_emotion_accuracy'] is True
    assert len(report['results']) == 2
    for row in report['results']:
        assert row['frame_count'] == 4
        assert len(row['samples_wall_ms']) == 2
        assert row['median_wall_ms'] == pytest.approx(np.median(row['samples_wall_ms']))
        assert row['p95_wall_ms'] == pytest.approx(np.percentile(row['samples_wall_ms'], 95))
        assert row['first_call_wall_ms'] > 0
        assert row['real_time_factor'] == pytest.approx(row['median_wall_ms'] / 100)
        assert row['frames_per_second'] == pytest.approx(4000 / row['median_wall_ms'])
        pitch = row['synthetic_pitch']
        assert pitch['reference_hz'] == REFERENCE_HZ
        assert pitch['voiced_frames'] + pitch['missing_pitch_frames'] == row['frame_count']
    json.dumps(report, allow_nan=False)


def test_seeded_signal_reproducibility():
    signal = _workload(16000, 0.1, 42)
    assert np.max(np.abs(signal)) <= 1
    np.testing.assert_array_equal(signal, _workload(16000, 0.1, 42))
    assert not np.array_equal(signal, _workload(16000, 0.1, 43))


@pytest.mark.parametrize('rate,seconds', [(4000, 1), (16000, 0), (16000, 31),
                                         (16000, float('nan')), (16000, 1e-8)])
def test_invalid_workload(rate, seconds):
    with pytest.raises(ValueError):
        _workload(rate, seconds, 42)


@pytest.mark.parametrize('kwargs', [{'warmup': 0}, {'iterations': True},
                                    {'iterations': 101}, {'seed': -1}])
def test_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        benchmark([16000], [0.1], **kwargs)


def test_empty_workloads():
    with pytest.raises(ValueError):
        benchmark([], [0.1])


@pytest.mark.parametrize('name', ['existing.json', 'invalid.txt', 'dangling.json'])
def test_cli_preserves_existing_outputs(tmp_path, monkeypatch, name):
    from neuroforge import acoustic_benchmark as module

    output = tmp_path / name
    if name == 'existing.json':
        output.write_text('original', encoding='utf-8')
    elif name == 'dangling.json':
        output.symlink_to(tmp_path / 'missing.wav')
    monkeypatch.setattr('sys.argv', ['benchmark', '--output-json', str(output)])
    monkeypatch.setattr(module, 'benchmark', lambda *a, **k: pytest.fail('must reject before measurement'))
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    if name == 'existing.json':
        assert output.read_text(encoding='utf-8') == 'original'
    elif name == 'dangling.json':
        assert output.is_symlink() and not output.exists()
    else:
        assert not output.exists()


def test_cli_writes_new_report(tmp_path, monkeypatch):
    from neuroforge import acoustic_benchmark as module

    output = tmp_path / 'new.json'
    monkeypatch.setattr('sys.argv', ['benchmark', '--output-json', str(output)])
    monkeypatch.setattr(module, 'benchmark', lambda *a, **k: {'results': []})
    module.main()
    assert json.loads(output.read_text(encoding='utf-8')) == {'results': []}
