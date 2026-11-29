# NeuroForge AI
# Maintainer: Shahab Baloochi

import copy
import json

import pytest

from neuroforge.quantized_benchmark import Workload, benchmark
from neuroforge.quantized_benchmark_report import build_summary, write_plots


@pytest.fixture(scope='module')
def measured_cpu():
    return benchmark([Workload(2, 3, 5, 3, 'fp32')], warmup=1, iterations=2)


def test_matched_report_and_plots(measured_cpu, tmp_path):
    summary = build_summary(measured_cpu)
    assert summary['source_device'] == 'cpu'
    assert summary['workload_count'] == 1
    rows = {r['method']: r for r in summary['rows']}
    dense = rows['dense_rounded_cached']
    packed = rows['int4_checked_torch']
    assert dense['dense_over_method_wall_ratio'] == 1
    assert packed['dense_over_method_wall_ratio'] == pytest.approx(
        dense['median_wall_ms'] / packed['median_wall_ms'])
    assert packed['encoded_weight_bytes'] == 33
    assert packed['encoded_fraction_of_fp32'] == pytest.approx(33 / 60)
    assert all(r['median_cuda_event_ms'] is None for r in rows.values())
    assert all(r['incremental_peak_allocated_bytes'] is None for r in rows.values())
    assert all(r['fixed_over_tuned_wall_ratio'] is None for r in rows.values())
    json.dumps(summary, allow_nan=False)
    write_plots(summary, tmp_path)
    for name in ('001-latency.png', '001-storage.png'):
        assert (tmp_path / name).read_bytes().startswith(b'\x89PNG\r\n\x1a\n')


@pytest.mark.parametrize('fault', ['schema', 'device', 'gpu_metadata', 'duplicate_workload',
                                    'duplicate_method', 'missing_method', 'timing_count',
                                    'timing_value', 'median', 'weight_bytes',
                                    'relative_error', 'fake_cuda', 'empty'])
def test_invalid_report(measured_cpu, fault):
    report = copy.deepcopy(measured_cpu)
    case = report['results'][0]
    row = case['methods'][0]
    if fault == 'schema':
        report['schema_version'] = 999
    elif fault == 'device':
        report['device'] = 'meta'
    elif fault == 'gpu_metadata':
        report['gpu'] = {'name': 'synthetic'}
    elif fault == 'duplicate_workload':
        report['results'].append(case)
    elif fault == 'duplicate_method':
        case['methods'].append(row)
    elif fault == 'missing_method':
        case['methods'].pop()
    elif fault == 'timing_count':
        row['wall']['samples_ms'].pop()
    elif fault == 'timing_value':
        row['wall']['samples_ms'][0] = float('nan')
    elif fault == 'median':
        row['wall']['median_ms'] *= 10
    elif fault == 'weight_bytes':
        row['fp32_weight_bytes'] = 1
    elif fault == 'relative_error':
        row['total_error']['relative_l2'] = -1
    elif fault == 'fake_cuda':
        row['cuda_events'] = row['wall']
    else:
        report['results'] = []
    with pytest.raises(ValueError):
        build_summary(report)
