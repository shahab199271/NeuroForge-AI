# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Bounded PCM audio input and acoustic features for speech emotion research.

Features describe the signal, not the speaker's emotional state. The pitch
estimator is a heuristic; no trained classifier is included in this stage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import wave

import numpy as np


MIN_RATE = 8000
MAX_RATE = 48000
MAX_SECONDS = 30
MEL_BANDS = 40
FRAME_MS = 40
HOP_MS = 20


def _check_rate(rate: int) -> None:
    if type(rate) is not int or not MIN_RATE <= rate <= MAX_RATE:
        raise ValueError('Sample rate must be an integer from 8000 to 48000 Hz')


def read_pcm16(path: str | Path) -> tuple[np.ndarray, int]:
    """Read bounded mono/stereo signed little-endian PCM16 WAV.

    Stereo is averaged in floating point. No resampling, gain normalization
    or microphone capture is performed. Other codecs are intentionally rejected.
    """
    with wave.open(str(path), 'rb') as source:
        rate = source.getframerate()
        _check_rate(rate)
        channels = source.getnchannels()
        if channels not in (1, 2) or source.getsampwidth() != 2 or source.getcomptype() != 'NONE':
            raise ValueError('Expected mono or stereo uncompressed PCM16 WAV')
        count = source.getnframes()
        if not 1 <= count <= rate * MAX_SECONDS:
            raise ValueError('Audio must be nonempty and no longer than 30 seconds')
        data = source.readframes(count)
    if len(data) != count * channels * 2:
        raise ValueError('Truncated PCM data')
    samples = np.frombuffer(data, dtype='<i2').astype(np.float64) / 32768.0
    return samples.reshape(count, channels).mean(axis=1), rate


def _signal(samples: np.ndarray, rate: int) -> np.ndarray:
    _check_rate(rate)
    x = np.asarray(samples)
    if x.ndim != 1 or x.dtype.kind != 'f':
        raise ValueError('Expected a one-dimensional floating-point mono waveform')
    if not 1 <= x.size <= rate * MAX_SECONDS:
        raise ValueError('Audio must be nonempty and no longer than 30 seconds')
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
        raise ValueError('Waveform must be finite and normalized to [-1, 1]')
    return x.astype(np.float64, copy=False)


def _mel_filters(rate: int, nfft: int) -> np.ndarray:
    frequencies = np.fft.rfftfreq(nfft, 1.0 / rate)
    mel_max = 2595.0 * np.log10(1.0 + (rate / 2) / 700.0)
    edges = 700.0 * (10.0 ** (np.linspace(0, mel_max, MEL_BANDS + 2) / 2595.0) - 1.0)
    left, center, right = edges[:-2], edges[1:-1], edges[2:]
    rising = (frequencies[None, :] - left[:, None]) / (center - left)[:, None]
    falling = (right[:, None] - frequencies[None, :]) / (right - center)[:, None]
    weights = np.maximum(0.0, np.minimum(rising, falling))
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)


def _pitch(frame: np.ndarray, rate: int) -> float | None:
    """Normalized autocorrelation, 60–400 Hz, or null if unvoiced/too short."""
    # A true period at either frequency boundary can round outside the
    # strict integer interval. Include both neighboring integer lags;
    # interpolation below restores the bounded fractional estimate.
    lo, hi = rate // 400, (rate + 59) // 60
    if frame.size < 2 * hi:
        return None
    x = frame - frame.mean()
    if np.sqrt(np.mean(x * x)) < 1e-4:
        return None
    size = 1 << (2 * x.size - 1).bit_length()
    fft = np.fft.rfft(x, size)
    corr = np.fft.irfft(fft * fft.conj(), size)[:hi + 2]
    energy = np.concatenate(([0.0], np.cumsum(x * x)))
    lags = np.arange(lo - 1, hi + 2)
    denominator = np.sqrt(np.maximum(0.0, energy[x.size - lags]
                                     * (energy[-1] - energy[lags])))
    scores = np.divide(corr[lags], denominator, out=np.zeros_like(denominator),
                       where=denominator > 0)
    peaks = np.flatnonzero((scores[1:-1] >= scores[:-2])
                           & (scores[1:-1] > scores[2:])) + 1
    if peaks.size == 0:
        return None
    best = float(scores[peaks].max())
    if best < 0.6:
        return None
    # Prefer the shortest strong period to avoid selecting an octave below.
    index = int(peaks[scores[peaks] >= max(0.6, 0.9 * best)][0])
    # Refine the integer lag using the three-point parabolic peak.
    left, middle, right = scores[index - 1:index + 2]
    curvature = left - 2 * middle + right
    offset = 0.0 if curvature >= 0 else float(0.5 * (left - right) / curvature)
    lag = float(lags[index]) + max(-0.5, min(0.5, offset))
    return float(np.clip(rate / lag, 60.0, 400.0))


def extract_features(samples: np.ndarray, rate: int) -> dict:
    """Return deterministic frame features, with missing pitch encoded as null.

    Frames begin every 20 ms, span 40 ms, and the final incomplete frame is
    right-padded for spectral analysis only. Time-domain features use actual
    samples. Spectral powers are window-normalized, not calibrated SPL.
    """
    x = _signal(samples, rate)
    length = round(rate * FRAME_MS / 1000)
    hop = round(rate * HOP_MS / 1000)
    nfft = 1 << (length - 1).bit_length()
    # Zero padding improves sampling of the narrowest mel triangles.
    nfft = max(nfft, 1024)
    filters = _mel_filters(rate, nfft)
    frequencies = np.fft.rfftfreq(nfft, 1.0 / rate)
    window = np.hanning(length)
    window_energy = np.sum(window * window)
    count = 1 + max(0, (x.size - length + hop - 1) // hop)
    rows = []
    # Bounded batches amortize FFT and mel projection calls without
    # constructing an unbounded frame-by-frequency tensor.
    for first in range(0, count, 64):
        starts = np.arange(first, min(first + 64, count)) * hop
        valid_frames = [x[start:start + length] for start in starts]
        padded = np.zeros((len(starts), length), dtype=np.float64)
        for i, valid in enumerate(valid_frames):
            padded[i, :valid.size] = valid
        spectra = np.abs(np.fft.rfft(padded * window, nfft, axis=1)) ** 2 / window_energy
        total = spectra.sum(axis=1)
        weighted = np.einsum('bf,f->b', spectra, frequencies, optimize=False)
        centroids = np.divide(weighted, total, out=np.zeros_like(total), where=total > 0)
        log_mel = np.log(np.maximum(
            np.einsum('bf,mf->bm', spectra, filters, optimize=False), 1e-12))
        for i, (start, valid) in enumerate(zip(starts, valid_frames)):
            rms = float(np.sqrt(np.mean(valid * valid)))
            zcr = (float(np.mean(np.signbit(valid[1:]) != np.signbit(valid[:-1])))
                   if valid.size > 1 else 0.0)
            rows.append({
                'start_seconds': float(start / rate),
                'valid_samples': int(valid.size),
                'rms': rms,
                'zero_crossing_rate': zcr,
                'spectral_centroid_hz': float(centroids[i]),
                'pitch_hz': _pitch(valid, rate),
                'log_mel_power': log_mel[i].tolist(),
            })
    pitches = [r['pitch_hz'] for r in rows if r['pitch_hz'] is not None]
    return {
        'schema_version': 1,
        'sample_rate_hz': rate,
        'sample_count': int(x.size),
        'duration_seconds': x.size / rate,
        'frame_samples': length,
        'hop_samples': hop,
        'fft_size': nfft,
        'mel_bands': MEL_BANDS,
        'pitch_range_hz': [60, 400],
        'summary': {
            'rms': float(np.sqrt(np.mean(x * x))),
            'peak_amplitude': float(np.max(np.abs(x))),
            'voiced_frame_fraction': len(pitches) / len(rows),
            'median_pitch_hz': float(np.median(pitches)) if pitches else None,
        },
        'frames': rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_wav', type=Path)
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_json
    if output.suffix.lower() != '.json' or output.exists() or output.is_symlink():
        parser.error('Choose a new .json output file')
    samples, rate = read_pcm16(args.input_wav)
    report = extract_features(samples, rate)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as target:
        target.write(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f"Extracted {len(report['frames'])} acoustic frames")


if __name__ == '__main__':
    main()
