# NeuroForge AI
# Maintainer: Shahab Baloochi

"""CPU policy tests use synthetic timing samples, never GPU measurements."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
import torch

from neuroforge.kernels.int4 import quantize_int4
from neuroforge.kernels.int4_autotune import (
    BASELINE, CANDIDATES, Int4Autotuner, Trial, TuningKey, select_config,
)
from neuroforge.kernels.int4_gemm import int4_matmul
from neuroforge.kernels.mixed_precision import mixed_int4_matmul


def _key():
    return TuningKey(0, 'synthetic-device', (8, 0), 80, 'test', 'test', 'test',
                     'torch.float16', 3, 5, 7, 3, (0, 0, 0))


def _accepted(config, ms=1.0):
    return Trial(config, 'accepted', (ms, ms, ms))


def test_config_space_and_median():
    assert CANDIDATES[0] == BASELINE
    assert len(set(CANDIDATES)) == 7
    for config in CANDIDATES:
        assert all(v >= 16 and v & (v-1) == 0
                   for v in (config.block_m, config.block_n, config.block_k))
        assert config.num_warps in (4, 8)
        assert config.num_stages in (1, 2, 3)
    assert Trial(BASELINE, 'accepted', (3., 1., 2.)).median_ms == 2.
    assert Trial(BASELINE, 'resource_limit', reason='test').median_ms is None


def test_reject_incorrect_and_resource_limited_trials():
    def measure(config):
        if config == CANDIDATES[1]:
            return Trial(config, 'numerical_mismatch', reason='synthetic mismatch')
        if config == CANDIDATES[2]:
            return Trial(config, 'resource_limit', reason='synthetic resource limit')
        if config == CANDIDATES[3]:
            return Trial(config, 'accepted', (0.6, 0.5, 9.0))
        return _accepted(config)

    result = select_config(_key(), measure)
    assert result.selected == CANDIDATES[3]
    assert len(result.trials) == len(CANDIDATES)
    assert result.trials[1].status == 'numerical_mismatch'
    assert result.trials[2].status == 'resource_limit'


@pytest.mark.parametrize('ms', [0.97, 0.98, 1.0, 1.1])
def test_keep_baseline_when_gain_is_small(ms):
    def measure(config):
        return _accepted(config, 1.0 if config == BASELINE else ms)
    assert select_config(_key(), measure).selected == BASELINE


@pytest.mark.parametrize('status', ['numerical_mismatch', 'resource_limit'])
def test_bad_baseline_fails_closed(status):
    def measure(config):
        return Trial(config, status, reason='synthetic rejection')
    with pytest.raises(RuntimeError, match='baseline'):
        select_config(_key(), measure)


@pytest.mark.parametrize('samples', [(), (0.,), (-1.,), (float('nan'),), (float('inf'),)])
def test_invalid_timing(samples):
    with pytest.raises(ValueError, match='timing'):
        select_config(_key(), lambda c: Trial(c, 'accepted', samples))


def test_invalid_trial_contracts():
    with pytest.raises(ValueError, match='configuration'):
        select_config(_key(), lambda c: _accepted(CANDIDATES[1]))
    with pytest.raises(ValueError, match='reason'):
        select_config(_key(), lambda c: Trial(c, 'resource_limit'))
    with pytest.raises(ValueError, match='reason'):
        select_config(_key(), lambda c: Trial(c, 'resource_limit', (1.,), 'bad'))
    with pytest.raises(ValueError, match='Unknown'):
        select_config(_key(), lambda c: Trial(c, 'unexpected'))


@pytest.mark.parametrize('capacity', [0, -1, True, 1.5])
def test_invalid_cache_capacity(capacity):
    with pytest.raises(ValueError):
        Int4Autotuner(capacity)


def test_lru_cache_and_clear():
    tuner = Int4Autotuner(2)
    key1 = _key()
    key2 = replace(key1, n=17)
    key3 = replace(key1, group_size=7)
    calls = []

    def measure(config):
        calls.append(config)
        return _accepted(config)

    first = tuner.resolve(key1, measure)
    second = tuner.resolve(key2, measure)
    assert len(calls) == 2 * len(CANDIDATES)
    assert tuner.resolve(key1, measure) is first
    assert len(calls) == 2 * len(CANDIDATES)
    third = tuner.resolve(key3, measure)
    assert tuner.reports() == (first, third)
    assert second not in tuner.reports()
    tuner.resolve(key2, measure)
    assert len(calls) == 4 * len(CANDIDATES)
    tuner.clear()
    assert tuner.reports() == ()


@pytest.mark.parametrize('change', [
    {'device_index': 1}, {'device_name': 'another'},
    {'capability': (9, 0)}, {'multiprocessors': 100},
    {'torch_version': 'another'}, {'cuda_version': 'another'},
    {'triton_version': 'another'}, {'dtype': 'torch.float32'},
    {'m': 1}, {'n': 33}, {'k': 65}, {'group_size': 32},
    {'alignment': (2, 0, 0)},
])
def test_cache_key_isolation(change):
    tuner = Int4Autotuner()
    first = tuner.resolve(_key(), _accepted)
    second = tuner.resolve(replace(_key(), **change), _accepted)
    assert first is not second
    assert len(tuner.reports()) == 2


def test_unexpected_error_is_not_swallowed_or_cached():
    tuner = Int4Autotuner()

    def measure(config):
        raise RuntimeError('synthetic illegal access')

    with pytest.raises(RuntimeError, match='illegal access'):
        tuner.resolve(_key(), measure)
    assert tuner.reports() == ()


def test_explicit_opt_in_and_cpu_contract():
    a = torch.ones(2, 5)
    packed, scales = quantize_int4(torch.ones(3, 5), 3, backend='torch')
    expected = torch.full((2, 3), 5.)
    torch.testing.assert_close(int4_matmul(a, packed, scales, 3), expected)
    tuner = Int4Autotuner()
    for backend in ('auto', 'torch'):
        with pytest.raises(ValueError, match='explicit'):
            int4_matmul(a, packed, scales, 3, backend=backend, autotuner=tuner)
        with pytest.raises(ValueError, match='explicit'):
            mixed_int4_matmul(a, packed, scales, 3, precision='fp16',
                              backend=backend, autotuner=tuner)
    with pytest.raises(TypeError, match='Int4Autotuner'):
        int4_matmul(a, packed, scales, 3, autotuner=True)
    with pytest.raises(RuntimeError, match='Triton'):
        int4_matmul(a, packed, scales, 3, backend='triton', autotuner=tuner)
    assert tuner.reports() == ()


def test_even_median_avoids_overflow():
    trial = Trial(BASELINE, 'accepted', (1.6e308, 1.7e308))
    assert trial.median_ms == pytest.approx(1.65e308)
    assert Trial(BASELINE, 'accepted', (5e-324, 5e-324)).median_ms == 5e-324


def test_confirmation_reverses_order_and_records_both_trials():
    calls = []
    winner = CANDIDATES[2]

    def measure(config):
        calls.append(config)
        return _accepted(config, 0.8 if config == winner else 1.0)

    result = select_config(_key(), measure)
    assert calls == list(CANDIDATES) + [winner, BASELINE]
    assert result.selected == winner
    assert tuple(t.config for t in result.confirmation) == (winner, BASELINE)
    assert result.confirmation[0].median_ms == 0.8


@pytest.mark.parametrize('second_pass', ['slow', 'numerical_mismatch', 'resource_limit',
                                         'baseline_faster', 'tie'])
def test_unstable_winner_keeps_baseline(second_pass):
    winner = CANDIDATES[1]
    calls = []

    def measure(config):
        calls.append(config)
        if len(calls) <= len(CANDIDATES):
            return _accepted(config, 0.5 if config == winner else 1.)
        if config == BASELINE:
            return _accepted(config, 0.4 if second_pass == 'baseline_faster' else 1.)
        if second_pass in ('numerical_mismatch', 'resource_limit'):
            return Trial(config, second_pass, reason='synthetic rejection')
        return _accepted(config, {'slow': 1.1, 'tie': 1.,
                                  'baseline_faster': 0.5}[second_pass])

    result = select_config(_key(), measure)
    assert result.selected == BASELINE
    assert len(result.confirmation) == 2


def test_confirmation_baseline_failure_does_not_cache():
    tuner = Int4Autotuner()
    calls = []

    def measure(config):
        calls.append(config)
        if len(calls) > len(CANDIDATES) and config == BASELINE:
            return Trial(config, 'numerical_mismatch', reason='synthetic confirmation failure')
        return _accepted(config, 0.5 if config == CANDIDATES[1] else 1.)

    with pytest.raises(RuntimeError, match='baseline'):
        tuner.resolve(_key(), measure)
    assert tuner.reports() == ()
    assert tuner.resolve(_key(), _accepted).selected == BASELINE


def test_equal_candidates_prefer_baseline_without_confirmation():
    result = select_config(_key(), _accepted)
    assert result.selected == BASELINE
    assert result.confirmation == ()


def test_tied_faster_candidates_use_stable_candidate_order():
    result = select_config(_key(), lambda c: _accepted(c, 1. if c == BASELINE else 0.5))
    assert result.selected == CANDIDATES[1]


def test_small_positive_timings_do_not_change_equal_baseline():
    result = select_config(_key(), lambda c: _accepted(c, 5e-324))
    assert result.selected == BASELINE


def test_targeted_cache_invalidation():
    tuner = Int4Autotuner()
    other = replace(_key(), n=99)
    first = tuner.resolve(_key(), _accepted)
    second = tuner.resolve(other, _accepted)
    assert tuner.invalidate(_key())
    assert not tuner.invalidate(_key())
    assert tuner.reports() == (second,)
    assert tuner.resolve(other, _accepted) is second
    assert tuner.resolve(_key(), _accepted) is not first


def test_concurrent_same_key_is_tuned_only_once():
    tuner = Int4Autotuner()
    barrier = Barrier(4)
    calls = []

    def measure(config):
        calls.append(config)
        return _accepted(config)

    def resolve():
        barrier.wait(timeout=10)
        return tuner.resolve(_key(), measure)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(resolve) for _ in range(4)]
        results = [f.result(timeout=10) for f in futures]
    assert calls == list(CANDIDATES)
    assert all(r is results[0] for r in results)
    assert len(tuner.reports()) == 1


@pytest.mark.parametrize('samples', [[1.0], (True,), ('1.0',), (10**1000,), (None,)])
def test_malformed_timing_evidence_not_cached(samples):
    tuner = Int4Autotuner()
    with pytest.raises(ValueError, match='timing'):
        tuner.resolve(_key(), lambda c: Trial(c, 'accepted', samples))
    assert tuner.reports() == ()


@pytest.mark.parametrize('reason', [None, 42, '   '])
def test_invalid_rejection_reason_not_cached(reason):
    tuner = Int4Autotuner()
    with pytest.raises(ValueError, match='reason'):
        tuner.resolve(_key(), lambda c: Trial(c, 'resource_limit', reason=reason))
    assert tuner.reports() == ()


def test_wrong_measurement_type_not_cached():
    tuner = Int4Autotuner()
    with pytest.raises(ValueError, match='Trial'):
        tuner.resolve(_key(), lambda c: None)
    assert tuner.reports() == ()
