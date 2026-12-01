# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Validation-only comparison of frozen speech encoders and acoustic fusion."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .acoustic_baseline import acoustic_vector, evaluate, validate_prepared
from .frozen_speech import FrozenSpeechEncoder
from .speech_dataset import load_prepared_audio


def _probe(labels, train_x, train_y, val_x, val_y, candidates, seed):
    trials = []
    for c in candidates:
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight='balanced', max_iter=3000, random_state=seed))
        model.fit(train_x, train_y)
        if list(model.classes_) != labels:
            raise RuntimeError('Unexpected classifier label order')
        metrics = evaluate(labels, val_y, model.predict_proba(val_x))
        trials.append({'C': c, 'validation': metrics})
    # Smaller regularization parameter wins an exact tie.
    best = max(trials, key=lambda t: (t['validation']['macro_f1'],
                                     t['validation']['uar'], -t['C']))
    return {'dimension': int(train_x.shape[1]), 'trials': trials,
            'selected_C': best['C'], 'validation': best['validation']}


def _features(rows, root, encoder=None):
    columns = {}
    labels = []
    for row in rows:
        samples = load_prepared_audio(row, root)
        acoustic = acoustic_vector(samples)
        values = {'acoustic': acoustic}
        if encoder is not None:
            embeddings = encoder.encode(samples)
            for name in ('last', 'last4'):
                values[name] = embeddings[name]
                values[name + '+acoustic'] = np.concatenate((embeddings[name], acoustic))
        for key, vector in values.items():
            columns.setdefault(key, []).append(vector)
        labels.append(row['emotion'])
    return {key: np.stack(vectors) for key, vectors in columns.items()}, np.asarray(labels)


def compare_frozen(report, root, model_directories, *, device='cpu',
                   regularization=(0.01, 0.1, 1., 10.), seed=42):
    """Fit the same linear probe and C grid to every candidate on train only.

    The test partition is never decoded or scored. This produces a research
    comparison, not a deployment checkpoint or a final test-set result.
    """
    labels = validate_prepared(report)
    paths = tuple(Path(p).resolve() for p in model_directories)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError('Provide distinct local encoder directories')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Seed must be an unsigned 32-bit integer')
    candidates = tuple(regularization)
    if not candidates or any(type(c) not in (int, float)
                             or not np.isfinite(c) or c <= 0 for c in candidates):
        raise ValueError('Regularization candidates must be finite and positive')
    candidates = sorted(set(candidates))
    rows = sorted(report['records'], key=lambda row: row['utterance_id'])
    train = [r for r in rows if r['split'] == 'train']
    validation = [r for r in rows if r['split'] == 'validation']
    # Audit minimum lengths before spending time on an encoder.
    train_features, train_y = _features(train, root)
    val_features, val_y = _features(validation, root)
    baseline = _probe(labels, train_features['acoustic'], train_y,
                      val_features['acoustic'], val_y, candidates, seed)
    results = [{'candidate': 'acoustic', 'encoder': None, 'representation': 'acoustic',
                **baseline}]
    del train_features, val_features
    seen = set()
    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        for path in paths:
            encoder = FrozenSpeechEncoder(path, device)
            metadata = encoder.describe()
            fingerprint = metadata['snapshot_sha256']
            if fingerprint in seen:
                raise ValueError('Duplicate encoder snapshot')
            seen.add(fingerprint)
            if any(row['sample_count'] < metadata['minimum_samples']
                   for row in train + validation):
                raise ValueError('A development utterance is too short for this encoder')
            train_features, actual_train = _features(train, root, encoder)
            val_features, actual_val = _features(validation, root, encoder)
            if not np.array_equal(train_y, actual_train) or not np.array_equal(val_y, actual_val):
                raise RuntimeError('Label order changed during extraction')
            for name in ('last', 'last4', 'last+acoustic', 'last4+acoustic'):
                probe = _probe(labels, train_features[name], train_y, val_features[name],
                               val_y, candidates, seed)
                results.append({'candidate': f"{metadata['family']}:{fingerprint}:{name}",
                                'encoder': metadata, 'representation': name, **probe})
            del encoder, train_features, val_features
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
    # Stable deterministic tie-breaker, independent of encoder input order.
    ranked = sorted(results, key=lambda r: (-r['validation']['macro_f1'],
                                             -r['validation']['uar'],
                                             r['dimension'], r['candidate']))
    import sklearn
    import transformers

    return {
        'schema_version': 1, 'scope': 'validation-only frozen-encoder comparison',
        'labels': labels, 'seed': seed, 'regularization_candidates': candidates,
        'manifest_sha256': hashlib.sha256(json.dumps(
            report, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        'torch': str(torch.__version__), 'transformers': transformers.__version__,
        'numpy': np.__version__, 'sklearn': sklearn.__version__,
        'python': platform.python_version(),
        'precision_policy': 'float32 encoder; TF32 disabled during comparison',
        'selection': 'validation macro-F1, then UAR, smaller dimension, candidate ID',
        'selected_candidate': ranked[0]['candidate'],
        'candidates': ranked, 'test': None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared_manifest', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--models', nargs='+', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-json', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_json
    if output.suffix.lower() != '.json' or output.exists() or output.is_symlink():
        parser.error('Choose a new .json output file')
    report = json.loads(args.prepared_manifest.read_text(encoding='utf-8'))
    result = compare_frozen(report, args.root, args.models, device=args.device, seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write('\n')
    print(f"Compared {len(result['candidates'])} candidates on validation only")


if __name__ == '__main__':
    main()
