# NeuroForge AI
# Maintainer: Shahab Baloochi

import copy
import json
import wave

import numpy as np
import pytest

from neuroforge.acoustic_baseline import acoustic_vector, evaluate, train_baseline, validate_prepared
from neuroforge.speech_dataset import SpeechRecord, prepare_manifest


@pytest.fixture
def prepared(tmp_path):
    records = []
    # Invented acoustic classes exercise the plumbing, not emotion accuracy.
    for i, split in enumerate(('train', 'train', 'validation', 'test')):
        for j, label in enumerate(('happy', 'sad')):
            path = f'u{i}-{j}.wav'
            rate = 16000
            t = np.arange(1600) / rate
            x = 0.4 * np.sin(2 * np.pi * (180 + j * 500 + i * 7) * t)
            with wave.open(str(tmp_path / path), 'wb') as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(np.rint(x * 32767).astype('<i2').tobytes())
            records.append(SpeechRecord(f'u{i}-{j}', f's{i}', path, label, split))
    return prepare_manifest(records, tmp_path), tmp_path


def test_feature_dimension_and_silence():
    vector = acoustic_vector(np.zeros(1))
    assert vector.shape == (261,)
    assert np.isfinite(vector).all()
    assert vector[215:221].tolist() == [0.] * 6


def test_metric_known_confusion():
    report = evaluate(['happy', 'sad'], ['happy', 'happy', 'happy', 'sad'],
                      [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.2, 0.8]])
    assert report['accuracy'] == 0.75
    assert report['uar'] == pytest.approx((2/3 + 1)/2)
    assert report['confusion_matrix'] == [[2, 1], [0, 1]]
    assert report['macro_f1'] == pytest.approx((0.8 + 2/3)/2)
    assert report['log_loss'] > 0


@pytest.mark.parametrize('p', [[[0.5, 0.4], [0.2, 0.8]], [[1.1, -0.1], [0.2, 0.8]],
                              [[float('nan'), 0.2], [0.2, 0.8]], [[1.], [1.]]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        evaluate(['happy', 'sad'], ['happy', 'sad'], p)


def test_missing_class_metric_rejected():
    with pytest.raises(ValueError):
        evaluate(['happy', 'sad'], ['happy'], [[0.8, 0.2]])


def test_train_baseline_reproducibility_and_train_only_scaler(prepared):
    report, root = prepared
    model, metrics = train_baseline(report, root, regularization=(0.1, 1.), evaluate_test=True)
    _, again = train_baseline(report, root, regularization=(1., 0.1), evaluate_test=True)
    assert metrics == again
    assert len(metrics['trials']) == 2
    assert metrics['selected_C'] in (0.1, 1.)
    assert metrics['feature_dimension'] == 261
    assert set(metrics['test']['support']) == {'happy', 'sad'}
    assert sum(metrics['test']['support'].values()) == 2
    assert model.named_steps['standardscaler'].n_samples_seen_ == 4
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize('fault', ['schema', 'leakage', 'unassigned', 'missing_class',
                                    'hash_duplicate', 'hash_malformed', 'label_inventory'])
def test_manifest_revalidation(prepared, fault):
    report, _ = prepared
    report = copy.deepcopy(report)
    rows = report['records']
    if fault == 'schema':
        report['schema_version'] = 2
    elif fault == 'leakage':
        rows[-1]['speaker_id'] = rows[0]['speaker_id']
    elif fault == 'unassigned':
        rows[-1]['split'] = None
    elif fault == 'missing_class':
        rows[-1]['emotion'] = rows[-2]['emotion']
    elif fault == 'hash_duplicate':
        rows[-1]['source_waveform_sha256'] = rows[0]['source_waveform_sha256']
    elif fault == 'hash_malformed':
        rows[-1]['standardized_waveform_sha256'] = 'z' * 64
    else:
        report['labels'] = ['sad']
    with pytest.raises(ValueError):
        validate_prepared(report)


@pytest.mark.parametrize('values', [(), (0,), (float('nan'),), (True,)])
def test_bad_regularization(prepared, values):
    report, root = prepared
    with pytest.raises(ValueError):
        train_baseline(report, root, regularization=values)


def test_development_does_not_read_heldout_audio(prepared):
    report, root = prepared
    for row in report['records']:
        if row['split'] == 'test':
            (root / row['audio_path']).unlink()
    _, result = train_baseline(report, root, regularization=(1.,))
    assert result['test'] is None
    assert result['selected_validation'] == result['trials'][0]['validation']
    with pytest.raises(FileNotFoundError):
        train_baseline(report, root, regularization=(1.,), evaluate_test=True)
