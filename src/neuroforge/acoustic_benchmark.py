# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Measured CPU acoustic feature benchmark on explicitly synthetic signals."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np

from .acoustic_features import MAX_SECONDS, _check_rate, extract_features


REFERENCE_HZ = 173.3


def _workload(rate, seconds, seed):
    _check_rate(rate)
    if type(seconds) not in (int, float) or not 0 < seconds <= MAX_SECONDS:
        raise ValueError('Duration must be positive and at most 30 seconds')
    count = round(rate * seconds)
    if count < 1:
        raise ValueError('Duration is shorter than one sample')
    t = np.arange(count, dtype=np.float64) / rate
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * REFERENCE_HZ * t
    # Known fundamental, harmonic structure and bounded seeded noise.
    return (0.5 * np.sin(phase) + 0.2 * np.sin(2 * phase + 0.3)
            + 0.1 * np.sin(3 * phase - 0.7) + rng.uniform(-0.05, 0.05, count))


def _measure(rate, seconds, warmup, iterations, seed):
    signal = _workload(rate, seconds, seed)
    start = time.perf_counter_ns()
    reference = extract_features(signal, rate)
    first_ms = (time.perf_counter_ns() - start) / 1e6
    for _ in range(warmup):
        extract_features(signal, rate)
    raw = []
    for _ in range(iterations):
        start = time.perf_counter_ns()
        actual = extract_features(signal, rate)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if actual != reference:
            raise RuntimeError('Acoustic features changed between repeated runs')
        raw.append(elapsed)
    if any(not math.isfinite(x) or x <= 0 for x in [first_ms, *raw]):
        raise RuntimeError('Invalid measured wall time')
    median = float(np.median(raw))
    frames = reference['frames']
    duration = reference['duration_seconds']
    errors = [abs(row['pitch_hz'] - REFERENCE_HZ) for row in frames
              if row['pitch_hz'] is not None]
    return {
        'sample_rate_hz': rate, 'duration_seconds': duration,
        'sample_count': reference['sample_count'], 'frame_count': len(frames),
        'first_call_wall_ms': first_ms, 'samples_wall_ms': raw,
        'median_wall_ms': median, 'p95_wall_ms': float(np.percentile(raw, 95)),
        'real_time_factor': median / (1000 * duration),
        'frames_per_second': 1000 * len(frames) / median,
        'synthetic_pitch': {
            'reference_hz': REFERENCE_HZ, 'voiced_frames': len(errors),
            'missing_pitch_frames': len(frames) - len(errors),
            'median_absolute_error_hz': float(np.median(errors)) if errors else None,
            'gross_error_frames': sum(error > 0.2 * REFERENCE_HZ for error in errors),
        },
    }


def benchmark(rates, durations, *, warmup=2, iterations=5, seed=42):
    if (type(warmup) is not int or not 1 <= warmup <= 100
            or type(iterations) is not int or not 1 <= iterations <= 100):
        raise ValueError('Warmup and iterations must be integers from 1 to 100')
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Seed must be a nonnegative signed 64-bit integer')
    rates, durations = tuple(rates), tuple(durations)
    if not rates or not durations:
        raise ValueError('At least one sample rate and duration required')
    rows = [_measure(rate, duration, warmup, iterations, seed)
            for rate in rates for duration in durations]
    return {
        'schema_version': 1,
        'scope': 'CPU feature extraction on synthetic harmonics plus seeded noise',
        'not_speech_emotion_accuracy': True,
        'numpy': np.__version__, 'python': platform.python_version(),
        'platform': platform.platform(), 'machine': platform.machine(),
        'logical_cpu_count': os.cpu_count(),
        'thread_environment': {key: os.environ.get(key) for key in
                               ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
        'seed': seed, 'warmup': warmup, 'iterations': iterations, 'results': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rates', nargs='+', type=int, default=[8000, 16000, 48000])
    parser.add_argument('--seconds', nargs='+', type=float, default=[0.25, 1.0])
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_json
    if output.suffix.lower() != '.json' or output.exists() or output.is_symlink():
        parser.error('Choose a new .json output file')
    report = benchmark(args.rates, args.seconds, warmup=args.warmup,
                       iterations=args.iterations, seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write('\n')
    print(f"Measured {len(report['results'])} synthetic acoustic workloads on CPU")


if __name__ == '__main__':
    main()
