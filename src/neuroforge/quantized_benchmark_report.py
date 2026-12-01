# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Summarize measured, matched benchmark rows without pooling devices."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .quantized_benchmark import Workload, summarize


BASELINE = 'dense_rounded_cached'
CPU_METHODS = frozenset({
    BASELINE, 'int8_decoded_cached', 'int8_reconstruct_each_call',
    'int4_decoded_cached', 'int4_reconstruct_each_call', 'int4_checked_torch',
})
GPU_METHODS = CPU_METHODS | {'int4_fixed_triton'}


def _positive(value, label):
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
        raise ValueError(f'Invalid positive {label}')
    return value


def _bytes(value):
    if type(value) is not int or value < 0:
        raise ValueError('Byte counts must be nonnegative integers')
    return value


def _timings(stats, iterations):
    samples = stats['samples_ms']
    if not isinstance(samples, list) or len(samples) != iterations:
        raise ValueError('Timing sample count does not match iterations')
    for sample in samples:
        _positive(sample, 'timing')
    checked = summarize(samples)
    for name in ('median_ms', 'p95_ms', 'min_ms', 'max_ms', 'mean_ms'):
        value = _positive(stats[name], name)
        if not math.isclose(value, checked[name], rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f'Inconsistent timing summary: {name}')
    return checked


def _expected_storage(workload, method):
    n, k = workload.n, workload.k
    dense = n * k * (4 if workload.precision == 'fp32' else 2)
    if method == BASELINE:
        return dense, dense
    scale_bytes = n * ((k + workload.group - 1) // workload.group) * 4
    encoded = n * (k if method.startswith('int8_') else (k + 1) // 2) + scale_bytes
    resident = dense if method.endswith('_decoded_cached') else encoded
    return encoded, resident


def _allocator_peak(mem):
    allocated = _bytes(mem['allocated_before_bytes'])
    reserved = _bytes(mem['reserved_before_bytes'])
    peak_alloc = _bytes(mem['peak_allocated_bytes'])
    peak_res = _bytes(mem['peak_reserved_bytes'])
    delta_alloc = _bytes(mem['incremental_peak_allocated_bytes'])
    delta_res = _bytes(mem['incremental_peak_reserved_bytes'])
    if (allocated > reserved or peak_alloc > peak_res
            or peak_alloc - allocated != delta_alloc or peak_res - reserved != delta_res):
        raise ValueError('Inconsistent allocator peak')
    return delta_alloc


def build_summary(report):
    """Compare only within one workload and one measured device report."""
    if type(report['schema_version']) is not int or report['schema_version'] != 1:
        raise ValueError('Unsupported benchmark schema')
    device = report['device']
    if not isinstance(device, str) or (device != 'cpu' and not (device.startswith('cuda:') and device[5:].isascii() and device[5:].isdigit())):
        raise ValueError('Unsupported measurement device')
    gpu = device != 'cpu'
    if (report['gpu'] is not None) != gpu or (gpu and not isinstance(report['gpu'], dict)):
        raise ValueError('Inconsistent device metadata')
    iterations = report['iterations']
    if type(iterations) is not int or iterations < 1:
        raise ValueError('Invalid iteration count')
    seen = set()
    rows = []
    for case in report['results']:
        workload = Workload(**case['workload'])
        if workload in seen:
            raise ValueError('Duplicate workload in report')
        seen.add(workload)
        methods = {r['method']: r for r in case['methods']}
        if len(methods) != len(case['methods']):
            raise ValueError('Duplicate method within workload')
        allowed = GPU_METHODS if gpu else CPU_METHODS
        if set(methods) not in (allowed, allowed | {'int4_autotuned_triton'} if gpu else allowed):
            raise ValueError('Missing or unexpected methods for device')
        stats = {name: _timings(row['wall'], iterations) for name, row in methods.items()}
        baseline_ms = stats[BASELINE]['median_ms']
        fixed_ms = stats['int4_fixed_triton']['median_ms'] if gpu else None
        for name, row in methods.items():
            wall = stats[name]
            median = wall['median_ms']
            encoded = _bytes(row['encoded_weight_bytes'])
            resident = _bytes(row['resident_weight_bytes'])
            fp32_bytes = _bytes(row['fp32_weight_bytes'])
            if (fp32_bytes != 4 * workload.n * workload.k
                    or (encoded, resident) != _expected_storage(workload, name)):
                raise ValueError('Invalid weight storage accounting')
            error = row['total_error']['relative_l2']
            if error is not None and (type(error) not in (float, int)
                                      or not math.isfinite(error) or error < 0):
                raise ValueError('Invalid relative L2 error')
            event_ms = None
            peak = None
            if gpu:
                event_ms = _timings(row['cuda_events'], iterations)['median_ms']
                mem = row['cuda_allocator']
                peak = _allocator_peak(mem)
            elif row['cuda_events'] is not None or row['cuda_allocator'] is not None:
                raise ValueError('CPU report must not include CUDA measurements')
            if (name == 'int4_autotuned_triton') != bool(row['tuning']):
                raise ValueError('Inconsistent tuning evidence')
            rows.append({
                'workload': case['workload'], 'method': name, 'median_wall_ms': median,
                'p95_wall_ms': wall['p95_ms'], 'median_cuda_event_ms': event_ms,
                'first_call_wall_ms': _positive(row['first_call_wall_ms'], 'first call'),
                'dense_over_method_wall_ratio': baseline_ms / median,
                'fixed_over_tuned_wall_ratio': (
                    fixed_ms / median if name == 'int4_autotuned_triton' and fixed_ms is not None
                    else None),
                'resident_weight_bytes': resident, 'encoded_weight_bytes': encoded,
                'resident_fraction_of_fp32': resident / fp32_bytes,
                'encoded_fraction_of_fp32': encoded / fp32_bytes,
                'incremental_peak_allocated_bytes': peak,
                'total_relative_l2': error,
            })
    if not rows:
        raise ValueError('Empty benchmark report')
    result = {
        'schema_version': 1, 'source_device': device, 'gpu': report['gpu'],
        'scope': 'Within-workload comparisons of measured synthetic GEMM wrappers',
        'iterations': iterations, 'workload_count': len(seen), 'rows': rows,
        'source_metadata': {key: report[key] for key in (
            'torch', 'python', 'platform', 'cpu_threads', 'warmup',
            'fp32_matmul_precision', 'tf32', 'measurement_order')},
    }
    # Reject nonfinite derived ratios rather than publish an invalid report.
    json.dumps(result, allow_nan=False)
    return result


def write_plots(summary, directory):
    """Plot each matched workload without pooling unlike configurations."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = summary['rows']
    workloads = list(dict.fromkeys(json.dumps(r['workload'], sort_keys=True) for r in rows))
    for index, key in enumerate(workloads, start=1):
        case = [r for r in rows if json.dumps(r['workload'], sort_keys=True) == key]
        w = case[0]['workload']
        title = (f"{summary['source_device']} | M={w['m']} N={w['n']} K={w['k']} | "
                 f"{w['precision']} | group={w['group']} | seed={w['seed']}")
        names = [r['method'].replace('_', ' ') for r in case]
        for field, xlabel, filename in (
            ('median_wall_ms', 'Median synchronized wall time (ms)', 'latency'),
            ('resident_weight_bytes', 'Logical resident weight bytes', 'storage'),
        ):
            fig, ax = plt.subplots(figsize=(9, max(3.2, 0.48 * len(case) + 1.5)))
            try:
                ax.barh(names, [r[field] for r in case])
                ax.invert_yaxis()
                ax.set_xlabel(xlabel)
                ax.set_title(title, fontsize=10)
                fig.tight_layout()
                fig.savefig(directory / f'{index:03d}-{filename}.png', dpi=140)
            finally:
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_json', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    summary = build_summary(json.loads(args.input_json.read_text(encoding='utf-8')))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if not args.no_plots:
        write_plots(summary, args.output_dir)
    print(f"Summarized {summary['workload_count']} measured workloads from {summary['source_device']}")


if __name__ == '__main__':
    main()
