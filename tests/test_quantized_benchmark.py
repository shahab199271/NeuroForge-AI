# NeuroForge AI
# Maintainer: Shahab Baloochi

import json
import math

import pytest
import torch

from neuroforge.quantized_benchmark import Workload, benchmark, summarize


def test_latency_summary():
    summary = summarize([4., 1., 3., 2.])
    assert summary['samples_ms'] == [4., 1., 3., 2.]
    assert summary['median_ms'] == 2.5
    assert summary['p95_ms'] == pytest.approx(3.85)
    assert summary['mean_ms'] == 2.5
    assert summarize([2.])['p95_ms'] == 2.


@pytest.mark.parametrize('samples', [[], [0.], [-1.], [math.nan], [math.inf]])
def test_invalid_samples(samples):
    with pytest.raises(ValueError):
        summarize(samples)


@pytest.mark.parametrize('args', [(0, 3, 5, 2, 'fp32'), (1, 3, 5, 0, 'fp32'),
                                  (1, 3, 5, 2, 'invalid'), (True, 3, 5, 2, 'fp32'),
                                  (1, 3, 5, 2, 'fp32', -1)])
def test_invalid_workloads(args):
    with pytest.raises(ValueError):
        Workload(*args)


@pytest.mark.parametrize('precision', ['fp32', 'fp16', 'bf16'])
@pytest.mark.parametrize('group', [3, 99])
def test_cpu_matched_benchmark(precision, group):
    before_precision = torch.get_float32_matmul_precision()
    before_tf32 = torch.backends.cuda.matmul.allow_tf32
    report = benchmark([Workload(2, 3, 5, group, precision)], warmup=1, iterations=2)
    assert torch.get_float32_matmul_precision() == before_precision
    assert torch.backends.cuda.matmul.allow_tf32 == before_tf32
    assert report['device'] == 'cpu' and report['gpu'] is None
    rows = {r['method']: r for r in report['results'][0]['methods']}
    assert set(rows) == {'dense_rounded_cached', 'int8_decoded_cached',
                         'int8_reconstruct_each_call', 'int4_decoded_cached',
                         'int4_reconstruct_each_call', 'int4_checked_torch'}
    for row in rows.values():
        assert row['cuda_events'] is None and row['cuda_allocator'] is None
        assert row['tuning'] == []
        assert len(row['wall']['samples_ms']) == 2
        assert row['wall']['median_ms'] > 0
        assert row['first_call_wall_ms'] > 0
        assert row['matrix_products_per_second'] > 0
        assert row['execution_error']['max_abs'] < 2e-4
        assert row['fp32_weight_bytes'] == 60
    scales = 3 * ((5 + group - 1) // group) * 4
    assert rows['int4_checked_torch']['resident_weight_bytes'] == 9 + scales
    assert rows['int8_reconstruct_each_call']['encoded_weight_bytes'] == 15 + scales
    assert rows['int4_decoded_cached']['resident_weight_bytes'] == (60 if precision == 'fp32' else 30)
    assert rows['int4_checked_torch']['total_error'] == rows['int4_reconstruct_each_call']['total_error']
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize('kwargs', [{'warmup': 0}, {'iterations': False},
                                    {'device': 'meta'}, {'include_tuned': True}])
def test_invalid_benchmark_options(kwargs):
    with pytest.raises(ValueError):
        benchmark([Workload(1, 1, 1, 1, 'fp32')], **kwargs)


def test_empty_workloads():
    with pytest.raises(ValueError):
        benchmark([])


def test_cuda_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='no CPU fallback'):
        benchmark([Workload(1, 1, 1, 1, 'fp32')], device='cuda')
