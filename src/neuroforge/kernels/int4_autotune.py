# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Bounded, opt-in INT4 GEMM configuration selection.

The policy has no CUDA dependency. Only the Triton launch layer may supply
real GPU measurements; CPU unit tests use explicitly synthetic trials.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from statistics import median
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
        return float(median(self.samples_ms)) if self.samples_ms else None


@dataclass(frozen=True)
class TuningResult:
    key: TuningKey
    selected: KernelConfig
    trials: tuple[Trial, ...]


def select_config(key: TuningKey, measure: Callable[[KernelConfig], Trial]) -> TuningResult:
    """Require the fixed baseline to pass, then rank numerically valid trials.

    A candidate must improve the baseline by more than 3% to replace it.
    This conservative margin is a noise guard, not a significance test.
    Unexpected runtime failures propagate to the caller.
    """
    trials = []
    for config in CANDIDATES:
        trial = measure(config)
        if trial.config != config:
            raise ValueError('Trial configuration does not match request')
        if trial.status == 'accepted':
            if (not trial.samples_ms
                    or any(not math.isfinite(x) or x <= 0 for x in trial.samples_ms)):
                raise ValueError('Accepted trials require finite positive timing samples')
        elif trial.status in ('numerical_mismatch', 'resource_limit'):
            if trial.samples_ms or not trial.reason:
                raise ValueError('Rejected trials require a reason and no timings')
        else:
            raise ValueError('Unknown trial status')
        if config == BASELINE and trial.status != 'accepted':
            raise RuntimeError(f'Fixed INT4 baseline failed validation: {trial.reason}')
        trials.append(trial)
    baseline_ms = trials[0].median_ms
    assert baseline_ms is not None
    valid = [trial for trial in trials if trial.status == 'accepted']
    best = min(valid, key=lambda t: float(median(t.samples_ms)))
    best_ms = best.median_ms
    assert best_ms is not None
    chosen = best.config if best_ms < 0.97 * baseline_ms else BASELINE
    return TuningResult(key, chosen, tuple(trials))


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

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
