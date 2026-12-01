# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Speaker-independent acoustic baseline; no test-set model selection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .acoustic_features import extract_features
from .speech_dataset import SpeechRecord, SPLITS, TARGET_RATE, assign_splits, load_prepared_audio


def validate_prepared(report):
    if report['schema_version'] != 1 or report['target_sample_rate_hz'] != TARGET_RATE:
        raise ValueError('Unsupported prepared manifest')
    rows = report['records']
    records = [SpeechRecord(**{k: row[k] for k in (
        'utterance_id', 'speaker_id', 'audio_path', 'emotion', 'split')}) for row in rows]
    if any(r.split is None for r in records):
        raise ValueError('Prepared manifest must contain explicit splits')
    assign_splits(records, report['seed'])
    labels = sorted({r.emotion for r in records})
    if len(labels) < 2 or labels != report['labels']:
        raise ValueError('Expected at least two classes and consistent label inventory')
    for split in SPLITS:
        if {r.emotion for r in records if r.split == split} != set(labels):
            raise ValueError(f'Class-complete evaluation requires all labels in {split}')
    for key in ('source_waveform_sha256', 'standardized_waveform_sha256'):
        hashes = [row[key] for row in rows]
        if (any(not isinstance(h, str) or len(h) != 64
                or any(c not in '0123456789abcdef' for c in h) for h in hashes)
                or len(set(hashes)) != len(hashes)):
            raise ValueError('Invalid or duplicate waveform hashes')
    return labels


def acoustic_vector(samples):
    """Fixed-dimensional descriptor: robust temporal summaries and pitch mask."""
    report = extract_features(samples, TARGET_RATE)
    frames = report['frames']
    mel = np.asarray([f['log_mel_power'] for f in frames], dtype=np.float64)
    scalars = np.asarray([[f['rms'], f['zero_crossing_rate'],
                           f['spectral_centroid_hz']] for f in frames])
    # Pool frame statistics separately; no global normalization or test fit.
    values = np.column_stack((mel, scalars))
    stats = [values.mean(axis=0), values.std(axis=0)]
    stats.extend(np.percentile(values, [10, 50, 90], axis=0))
    voiced = np.asarray([f['pitch_hz'] for f in frames if f['pitch_hz'] is not None])
    pitch = ([voiced.mean(), voiced.std(), *np.percentile(voiced, [10, 50, 90])]
             if voiced.size else [0.] * 5)
    delta = np.diff(mel, axis=0)
    # First-order temporal changes retain information about prosody dynamics.
    dynamic = np.mean(np.abs(delta), axis=0) if delta.size else np.zeros(mel.shape[1])
    vector = np.concatenate((*stats, pitch,
                             [report['summary']['voiced_frame_fraction']], dynamic))
    if not np.isfinite(vector).all():
        raise ValueError('Nonfinite acoustic descriptor')
    return vector


def evaluate(labels, truth, probabilities):
    labels = list(labels)
    truth = np.asarray(truth)
    p = np.asarray(probabilities, dtype=np.float64)
    if (len(labels) < 2 or labels != sorted(set(labels))
            or truth.ndim != 1 or not truth.size or set(truth) != set(labels)
            or p.shape != (truth.size, len(labels)) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0)):
        raise ValueError('Expected class-complete labels and normalized probabilities')
    predicted = np.asarray(labels)[p.argmax(axis=1)]
    cm = confusion_matrix(truth, predicted, labels=labels)
    recall = np.diag(cm) / cm.sum(axis=1)
    return {
        'accuracy': float(np.mean(truth == predicted)),
        'macro_f1': float(f1_score(truth, predicted, labels=labels, average='macro',
                                  zero_division=0)),
        'uar': float(recall.mean()),
        'log_loss': float(log_loss(truth, p, labels=labels)),
        'confusion_matrix': cm.tolist(),
        'per_class_recall': dict(zip(labels, recall.tolist())),
        'support': dict(zip(labels, cm.sum(axis=1).tolist())),
    }


def _partition(rows, root):
    features = np.stack([acoustic_vector(load_prepared_audio(row, root)) for row in rows])
    truth = np.asarray([row['emotion'] for row in rows])
    return features, truth


def train_baseline(report, root, *, regularization=(0.01, 0.1, 1., 10.), seed=42,
                   evaluate_test=False):
    labels = validate_prepared(report)
    if type(evaluate_test) is not bool:
        raise ValueError('evaluate_test must be a boolean')
    regularization = tuple(regularization)
    if (not regularization or any(type(c) not in (int, float) or not np.isfinite(c)
                                  or c <= 0 for c in regularization)):
        raise ValueError('Regularization candidates must be finite and positive')
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('Seed must be an unsigned 32-bit integer')
    rows = sorted(report['records'], key=lambda row: row['utterance_id'])
    train_x, train_y = _partition([r for r in rows if r['split'] == 'train'], root)
    val_x, val_y = _partition([r for r in rows if r['split'] == 'validation'], root)
    trials = []
    best = None
    best_score = (-1., -1.)
    for c in sorted(set(regularization)):
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=c, class_weight='balanced', max_iter=3000, random_state=seed))
        model.fit(train_x, train_y)
        if list(model.classes_) != labels:
            raise RuntimeError('Unexpected classifier label order')
        metrics = evaluate(labels, val_y, model.predict_proba(val_x))
        trials.append({'C': c, 'validation': metrics})
        score = (metrics['macro_f1'], metrics['uar'])
        if score > best_score:
            best, best_score = model, score
            selected_c = c
    # Development runs leave the held-out waveforms untouched. Only request
    # test evaluation after the candidate and hyperparameters are frozen.
    test = None
    if evaluate_test:
        test_x, test_y = _partition([r for r in rows if r['split'] == 'test'], root)
        test = evaluate(labels, test_y, best.predict_proba(test_x))
    import sklearn
    manifest_hash = hashlib.sha256(json.dumps(report, sort_keys=True,
                                              allow_nan=False).encode()).hexdigest()
    result = {
        'schema_version': 1, 'model': 'standardized-class-balanced-logistic-regression',
        'selection': 'validation macro-F1, then UAR, then smaller C',
        'labels': labels, 'feature_dimension': train_x.shape[1],
        'manifest_sha256': manifest_hash, 'seed': seed,
        'numpy': np.__version__, 'sklearn': sklearn.__version__,
        'python': platform.python_version(),
        'trials': trials, 'selected_C': selected_c,
        'selected_validation': next(t['validation'] for t in trials if t['C'] == selected_c),
        'test': test,
    }
    return best, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared_manifest', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-json', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--evaluate-test', action='store_true',
                        help='Only after model selection and protocol are frozen')
    args = parser.parse_args()
    if (args.output_json.suffix.lower() != '.json' or args.output_json.exists()
            or args.output_json.is_symlink()):
        parser.error('Choose a new .json output file')
    report = json.loads(args.prepared_manifest.read_text(encoding='utf-8'))
    _, result = train_baseline(report, args.root, seed=args.seed, evaluate_test=args.evaluate_test)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print('Wrote evaluation report; results apply only to the supplied corpus')


if __name__ == '__main__':
    main()
