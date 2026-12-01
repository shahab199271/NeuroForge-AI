# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Bounded, opt-in INT4 GEMM configuration selection.

The policy has no CUDA dependency. Only the Triton launch layer may supply
real GPU measurements; CPU unit tests use explicitly synthetic trials.
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Callable, Literal


@dataclass(frozen=True)
class KernelConfig:
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int


BASELINE = KernelConfig(16, 32, 32, 4, 2)
CANDIDATES = (
    BASELINE,
    KernelConfig(16, 32, 32, 4, 1),
    KernelConfig(16, 64, 32, 4, 2),
    KernelConfig(32, 64, 32, 4, 2),
    KernelConfig(32, 64, 64, 4, 2),
    KernelConfig(32, 64, 32, 8, 2),
    KernelConfig(16, 32, 32, 4, 3),
)


@dataclass(frozen=True)
class TuningKey:
    device_index: int
    device_name: str
    capability: tuple[int, int]
    multiprocessors: int
    torch_version: str
    cuda_version: str
    triton_version: str
    dtype: str
    m: int
    n: int
    k: int
    group_size: int
    alignment: tuple[int, int, int]


TrialStatus = Literal['accepted', 'numerical_mismatch', 'resource_limit']


@dataclass(frozen=True)
class Trial:
    config: KernelConfig
    status: TrialStatus
    samples_ms: tuple[float, ...] = ()
    reason: str = ''

    @property
    def median_ms(self) -> float | None:
        if not self.samples_ms:
            return None
        ordered = sorted(self.samples_ms)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return float(ordered[mid])
        lo, hi = ordered[mid - 1], ordered[mid]
        # Avoid overflow when averaging two finite positive samples.
        return float(lo + (hi - lo) / 2)


@dataclass(frozen=True)
class TuningResult:
    key: TuningKey
    selected: KernelConfig
    trials: tuple[Trial, ...]
    confirmation: tuple[Trial, ...] = ()


def _checked_trial(config: KernelConfig, measure: Callable[[KernelConfig], Trial]) -> Trial:
    trial = measure(config)
    if not isinstance(trial, Trial):
        raise ValueError('Measurement must return a Trial')
    if trial.config != config:
        raise ValueError('Trial configuration does not match request')
    if type(trial.samples_ms) is not tuple:
        raise ValueError('Trial timing samples must be an immutable tuple')
    if not isinstance(trial.reason, str):
        raise ValueError('Trial reason must be text')
    if trial.status == 'accepted':
        if (not trial.samples_ms or any(type(x) not in (int, float)
                or not 0 < x <= sys.float_info.max for x in trial.samples_ms)):
            raise ValueError('Accepted trials require finite positive timing samples')
    elif trial.status in ('numerical_mismatch', 'resource_limit'):
        if trial.samples_ms or not trial.reason.strip():
            raise ValueError('Rejected trials require a reason and no timings')
    else:
        raise ValueError('Unknown trial status')
    if config == BASELINE and trial.status != 'accepted':
        raise RuntimeError(f'Fixed INT4 baseline failed validation: {trial.reason}')
    return trial


def _latency(trial: Trial) -> float:
    value = trial.median_ms
    assert value is not None
    return value


def _improves(candidate: Trial, baseline: Trial) -> bool:
    # Division avoids underflow when multiplying a tiny positive baseline
    # by the margin. Equal or slower candidates never replace the baseline.
    return _latency(candidate) / _latency(baseline) < 0.97


def select_config(key: TuningKey, measure: Callable[[KernelConfig], Trial]) -> TuningResult:
    """Rank valid trials; confirm an apparent winner in reverse order.

    Require more than 3% improvement in both comparisons. Recheck the
    winner and then the baseline to reduce first-pass timing/order bias.
    This is a conservative heuristic, not a significance test.
    """
    trials = tuple(_checked_trial(config, measure) for config in CANDIDATES)
    baseline = trials[0]
    best = min((t for t in trials if t.status == 'accepted'), key=_latency)
    if best.config == BASELINE or not _improves(best, baseline):
        return TuningResult(key, BASELINE, trials)
    # Reverse the relative order of the first comparison. Do not select
    # a runner-up using unconfirmed timings if the winner is unstable.
    winner_again = _checked_trial(best.config, measure)
    baseline_again = _checked_trial(BASELINE, measure)
    selected = (best.config if winner_again.status == 'accepted'
                and _improves(winner_again, baseline_again) else BASELINE)
    return TuningResult(key, selected, trials, (winner_again, baseline_again))


class Int4Autotuner:
    """Session-owned, bounded LRU cache; no global or on-disk timing cache.

    Cache keys include workload, device and software versions. Validation
    and timing occur on a miss, not on every reuse. Clear between distinct
    measurement conditions or to revalidate representative input values.
    """

    def __init__(self, max_entries: int = 32) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError('max_entries must be a positive integer')
        self._max_entries = max_entries
        self._cache: OrderedDict[TuningKey, TuningResult] = OrderedDict()
        self._lock = RLock()

    def resolve(self, key: TuningKey,
                measure: Callable[[KernelConfig], Trial]) -> TuningResult:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            result = select_config(key, measure)
            self._cache[key] = result
            if len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
            return result

    def reports(self) -> tuple[TuningResult, ...]:
        """Immutable snapshot, ordered from least to most recently used."""
        with self._lock:
            return tuple(self._cache.values())

    def invalidate(self, key: TuningKey) -> bool:
        """Remove one workload so the next call validates and measures again."""
        with self._lock:
            return self._cache.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
