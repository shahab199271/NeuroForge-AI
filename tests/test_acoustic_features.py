# NeuroForge AI
# Maintainer: Shahab Baloochi

import json
import wave

import numpy as np
import pytest

from neuroforge.acoustic_features import extract_features, read_pcm16


def _write_wav(path, data, rate=16000, channels=1, width=2):
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(data)


def test_pcm16_scaling(tmp_path):
    path = tmp_path / 'signal.wav'
    values = np.array([-32768, -1, 0, 1, 32767], dtype='<i2')
    _write_wav(path, values.tobytes())
    x, rate = read_pcm16(path)
    assert rate == 16000
    np.testing.assert_array_equal(x, values.astype(np.float64) / 32768)


def test_stereo_downmix(tmp_path):
    path = tmp_path / 'stereo.wav'
    values = np.array([[32767, -32768], [1000, 3000], [-1234, 1234]], dtype='<i2')
    _write_wav(path, values.tobytes(), channels=2)
    x, _ = read_pcm16(path)
    np.testing.assert_array_equal(x, values.astype(np.float64).mean(axis=1) / 32768)


@pytest.mark.parametrize('rate,channels,width,count', [
    (4000, 1, 2, 1), (96000, 1, 2, 1), (16000, 3, 2, 1),
    (16000, 1, 1, 1), (16000, 1, 2, 0), (8000, 1, 2, 240001),
])
def test_invalid_wav(tmp_path, rate, channels, width, count):
    path = tmp_path / 'invalid.wav'
    _write_wav(path, bytes(count * channels * width), rate, channels, width)
    with pytest.raises(ValueError):
        read_pcm16(path)


def test_truncated_wav(tmp_path):
    path = tmp_path / 'truncated.wav'
    _write_wav(path, bytes(32))
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match='Truncated'):
        read_pcm16(path)


@pytest.mark.parametrize('rate', [8000, 16000, 44100, 48000])
@pytest.mark.parametrize('frequency', [100, 220, 350])
def test_sine_wave_features(rate, frequency):
    x = 0.5 * np.sin(2 * np.pi * frequency * np.arange(rate // 5) / rate)
    report = extract_features(x, rate)
    assert report['duration_seconds'] == pytest.approx(0.2)
    assert report['summary']['rms'] == pytest.approx(0.5 / np.sqrt(2), rel=0.005)
    assert report['summary']['median_pitch_hz'] == pytest.approx(frequency, rel=0.02)
    assert report['summary']['voiced_frame_fraction'] == 1
    for frame in report['frames']:
        assert frame['spectral_centroid_hz'] == pytest.approx(frequency, rel=0.06)
        assert len(frame['log_mel_power']) == 40
    json.dumps(report, allow_nan=False)


def test_silence():
    report = extract_features(np.zeros(1600), 16000)
    assert report['summary']['median_pitch_hz'] is None
    assert report['summary']['voiced_frame_fraction'] == 0
    assert report['summary']['rms'] == 0
    for frame in report['frames']:
        assert frame['pitch_hz'] is None
        assert frame['rms'] == frame['spectral_centroid_hz'] == frame['zero_crossing_rate'] == 0
        np.testing.assert_allclose(frame['log_mel_power'], np.log(1e-12))


def test_constant_signal_not_voiced():
    report = extract_features(np.full(640, 0.5), 16000)
    assert report['summary']['median_pitch_hz'] is None
    assert report['frames'][0]['rms'] == 0.5


@pytest.mark.parametrize('count,expected', [(1, [1]), (639, [639]), (640, [640]),
                                           (641, [640, 321]), (960, [640, 640])])
def test_frame_boundaries(count, expected):
    report = extract_features(np.zeros(count), 16000)
    assert [f['valid_samples'] for f in report['frames']] == expected
    assert [f['start_seconds'] for f in report['frames']] == [
        i * 0.02 for i in range(len(expected))]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('x,rate', [
    (np.array([], dtype=float), 16000), (np.ones((2, 3)), 16000),
    (np.ones(5, dtype=int), 16000), (np.array([np.nan]), 16000),
    (np.array([np.inf]), 16000), (np.array([1.01]), 16000),
    (np.array([-1.01]), 16000), (np.zeros(1), True),
    (np.zeros(1), 16000.0), (np.zeros(240001), 8000),
])
def test_invalid_signal(x, rate):
    with pytest.raises(ValueError):
        extract_features(x, rate)


def test_gain_and_sign_invariants():
    rate = 16000
    x = 0.25 * np.sin(2 * np.pi * 200 * np.arange(1600) / rate)
    a = extract_features(x, rate)
    b = extract_features(-2 * x, rate)
    assert b['summary']['rms'] == pytest.approx(2 * a['summary']['rms'])
    assert b['summary']['median_pitch_hz'] == a['summary']['median_pitch_hz']
    for left, right in zip(a['frames'], b['frames']):
        assert right['spectral_centroid_hz'] == pytest.approx(left['spectral_centroid_hz'])
        assert right['rms'] == pytest.approx(2 * left['rms'])


def test_seeded_noise_not_classified_as_voiced():
    x = np.random.default_rng(42).uniform(-0.2, 0.2, 3200)
    report = extract_features(x, 16000)
    assert report['summary']['median_pitch_hz'] is None
    assert report == extract_features(x, 16000)


def test_fractional_pitch_improves_integer_lag():
    rate, frequency = 8000, 317.3
    x = 0.5 * np.sin(2 * np.pi * frequency * np.arange(rate // 5) / rate)
    actual = extract_features(x, rate)['summary']['median_pitch_hz']
    integer_estimate = rate / round(rate / frequency)
    assert actual == pytest.approx(frequency, rel=0.002)
    assert abs(actual - frequency) < abs(integer_estimate - frequency)


@pytest.mark.parametrize('rate', [8000, 16000, 48000])
def test_batched_spectral_features_match_scalar_reference(rate):
    # Cross the 64-frame block boundary and include a partial final frame.
    from neuroforge.acoustic_features import _mel_filters

    length = round(rate * 0.04)
    hop = round(rate * 0.02)
    x = np.random.default_rng(99).uniform(-0.5, 0.5, length + 65 * hop + 1)
    result = extract_features(x, rate)
    assert len(result['frames']) == 67
    nfft = result['fft_size']
    window = np.hanning(length)
    frequencies = np.fft.rfftfreq(nfft, 1 / rate)
    filters = _mel_filters(rate, nfft)
    for i, frame in enumerate(result['frames']):
        valid = x[i * hop:i * hop + length]
        padded = np.pad(valid, (0, length - valid.size))
        spectrum = np.abs(np.fft.rfft(padded * window, nfft)) ** 2 / np.sum(window ** 2)
        centroid = np.dot(spectrum, frequencies) / spectrum.sum()
        np.testing.assert_allclose(frame['spectral_centroid_hz'], centroid, rtol=1e-12)
        np.testing.assert_allclose(frame['log_mel_power'],
                                   np.log(np.maximum(filters @ spectrum, 1e-12)),
                                   rtol=1e-12, atol=1e-12)
        assert frame['valid_samples'] == valid.size


def test_maximum_duration_is_bounded():
    report = extract_features(np.zeros(30 * 8000), 8000)
    assert report['duration_seconds'] == 30
    assert len(report['frames']) == 1499
    assert report['summary']['voiced_frame_fraction'] == 0


def test_cli_serializes_features(tmp_path, monkeypatch):
    from neuroforge.acoustic_features import main

    source = tmp_path / 'signal.wav'
    target = tmp_path / 'reports' / 'features.json'
    _write_wav(source, bytes(640 * 2))
    monkeypatch.setattr('sys.argv', ['acoustic_features', str(source), '--output-json', str(target)])
    result = main()
    assert result is None
    assert json.loads(target.read_text()) == extract_features(np.zeros(640), 16000)


@pytest.mark.parametrize('rate', [8000, 16000, 22050, 44100, 48000])
@pytest.mark.parametrize('frequency', [60.0, 60.01, 399.8, 400.0])
def test_pitch_range_boundaries(rate, frequency):
    x = 0.5 * np.sin(2 * np.pi * frequency * np.arange(rate // 5) / rate)
    result = extract_features(x, rate)
    assert result['summary']['voiced_frame_fraction'] == 1
    assert result['summary']['median_pitch_hz'] == pytest.approx(frequency, rel=0.003)
    assert all(60 <= frame['pitch_hz'] <= 400 for frame in result['frames'])


@pytest.mark.parametrize('fault', ['source', 'existing', 'dangling', 'hardlink', 'suffix'])
def test_cli_preserves_input_and_existing_files(tmp_path, monkeypatch, fault):
    from neuroforge.acoustic_features import main

    source = tmp_path / 'signal.wav'
    _write_wav(source, bytes(640 * 2))
    original = source.read_bytes()
    target = tmp_path / 'report.json'
    if fault == 'source':
        target = source
    elif fault == 'existing':
        target.write_text('preserve', encoding='utf-8')
    elif fault == 'dangling':
        target.symlink_to(tmp_path / 'missing')
    elif fault == 'hardlink':
        target.hardlink_to(source)
    else:
        target = tmp_path / 'report.txt'
    monkeypatch.setattr('sys.argv', ['acoustic_features', str(source), '--output-json', str(target)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert source.read_bytes() == original
    if fault == 'existing':
        assert target.read_text(encoding='utf-8') == 'preserve'
    elif fault == 'hardlink':
        assert target.read_bytes() == original
    elif fault == 'dangling':
        assert target.is_symlink() and not target.exists()
