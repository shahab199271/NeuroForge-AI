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
    assert summary['source_metadata']['torch'] == measured_cpu['torch']
    assert summary['source_metadata']['measurement_order'] == measured_cpu['measurement_order']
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


@pytest.mark.parametrize('method,field', [
    ('dense_rounded_cached', 'encoded_weight_bytes'),
    ('int4_checked_torch', 'encoded_weight_bytes'),
    ('int8_reconstruct_each_call', 'resident_weight_bytes'),
    ('int4_decoded_cached', 'resident_weight_bytes'),
])
def test_exact_storage_accounting(measured_cpu, method, field):
    report = copy.deepcopy(measured_cpu)
    row = next(r for r in report['results'][0]['methods'] if r['method'] == method)
    row[field] += 1
    with pytest.raises(ValueError, match='storage accounting'):
        build_summary(report)


def _synthetic_cuda_report(measured_cpu):
    # Schema fixture only: these are deliberately invented GPU metadata and
    # timings to exercise the parser on CPU, never benchmark evidence.
    report = copy.deepcopy(measured_cpu)
    report['device'] = 'cuda:0'
    report['gpu'] = {'name': 'synthetic-parser-fixture'}
    rows = report['results'][0]['methods']
    fixed = copy.deepcopy(next(r for r in rows if r['method'] == 'int4_checked_torch'))
    fixed['method'] = 'int4_fixed_triton'
    tuned = copy.deepcopy(fixed)
    tuned['method'] = 'int4_autotuned_triton'
    tuned['tuning'] = [{'synthetic_fixture': True}]
    rows.extend((fixed, tuned))
    for row in rows:
        row['cuda_events'] = copy.deepcopy(row['wall'])
        row['cuda_allocator'] = {
            'allocated_before_bytes': 100, 'reserved_before_bytes': 200,
            'peak_allocated_bytes': 160, 'peak_reserved_bytes': 220,
            'incremental_peak_allocated_bytes': 60,
            'incremental_peak_reserved_bytes': 20,
        }
    return report


def test_synthetic_cuda_summary_contract(measured_cpu):
    summary = build_summary(_synthetic_cuda_report(measured_cpu))
    rows = {r['method']: r for r in summary['rows']}
    assert summary['source_device'] == 'cuda:0'
    assert rows['int4_autotuned_triton']['fixed_over_tuned_wall_ratio'] == 1.0
    assert rows['int4_fixed_triton']['fixed_over_tuned_wall_ratio'] is None
    assert all(r['incremental_peak_allocated_bytes'] == 60 for r in rows.values())


@pytest.mark.parametrize('fault', ['device_index', 'gpu_type', 'alloc_delta',
                                    'reserved_delta', 'live_over_reserved',
                                    'peak_over_reserved', 'missing_tuning', 'extra_tuning'])
def test_synthetic_cuda_inconsistency(measured_cpu, fault):
    report = _synthetic_cuda_report(measured_cpu)
    rows = report['results'][0]['methods']
    mem = rows[0]['cuda_allocator']
    if fault == 'device_index':
        report['device'] = 'cuda:'
    elif fault == 'gpu_type':
        report['gpu'] = 'synthetic'
    elif fault == 'alloc_delta':
        mem['incremental_peak_allocated_bytes'] += 1
    elif fault == 'reserved_delta':
        mem['incremental_peak_reserved_bytes'] += 1
    elif fault == 'live_over_reserved':
        mem.update(allocated_before_bytes=210, peak_allocated_bytes=270)
    elif fault == 'peak_over_reserved':
        mem.update(peak_allocated_bytes=230, incremental_peak_allocated_bytes=130)
    elif fault == 'missing_tuning':
        rows[-1]['tuning'] = []
    else:
        rows[0]['tuning'] = [{'synthetic_fixture': True}]
    with pytest.raises(ValueError):
        build_summary(report)
