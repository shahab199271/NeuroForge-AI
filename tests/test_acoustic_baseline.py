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


@pytest.mark.parametrize('seed', [-1, 2**32, True, 1.5])
def test_invalid_training_seed(prepared, seed):
    report, root = prepared
    with pytest.raises(ValueError, match='unsigned 32-bit'):
        train_baseline(report, root, seed=seed)


@pytest.mark.parametrize('flag', [None, 0, 1, 'yes'])
def test_invalid_heldout_flag(prepared, flag):
    report, root = prepared
    with pytest.raises(ValueError, match='boolean'):
        train_baseline(report, root, evaluate_test=flag)


def test_nonfinite_descriptor_is_rejected(monkeypatch):
    from neuroforge import acoustic_baseline as baseline

    actual = baseline.extract_features(np.zeros(640), 16000)
    actual['frames'][0]['log_mel_power'][0] = float('nan')
    monkeypatch.setattr(baseline, 'extract_features', lambda *args: actual)
    with pytest.raises(ValueError, match='Nonfinite acoustic descriptor'):
        acoustic_vector(np.zeros(640))


def test_classifier_label_order_mismatch(prepared, monkeypatch):
    from neuroforge import acoustic_baseline as baseline

    real_factory = baseline.make_pipeline

    class ReversedClasses:
        def fit(self, x, y):
            fitted = real_factory(baseline.StandardScaler(),
                                  baseline.LogisticRegression()).fit(x, y)
            self.classes_ = fitted.classes_[::-1]
            return self

        def predict_proba(self, x):
            pytest.fail('A classifier with the wrong column order must not predict')

    monkeypatch.setattr(baseline, 'make_pipeline', lambda *args: ReversedClasses())
    report, root = prepared
    with pytest.raises(RuntimeError, match='classifier label order'):
        train_baseline(report, root, regularization=(1.,))


@pytest.mark.parametrize('labels,truth', [
    (['sad', 'happy'], ['happy', 'sad']),
    (['happy', 'happy'], ['happy', 'happy']),
    (['happy'], ['happy']),
    (['happy', 'sad'], []),
    (['happy', 'sad'], [['happy'], ['sad']]),
    (['happy', 'sad'], ['happy', 'angry']),
])
def test_metric_label_and_shape_contracts(labels, truth):
    with pytest.raises(ValueError, match='class-complete'):
        evaluate(labels, truth, np.full((len(truth), len(labels)), 0.5))


def test_validation_ranking_and_tie_break(prepared, monkeypatch):
    from neuroforge import acoustic_baseline as baseline

    report, root = prepared
    # Controlled scores isolate the selection rule from classifier accuracy.
    scores = iter([(0.6, 0.7), (0.6, 0.8), (0.6, 0.8), (0.59, 0.99)])
    def controlled_metrics(labels, truth, probabilities):
        assert len(truth) == 2  # validation only
        f1, uar = next(scores)
        return {'macro_f1': f1, 'uar': uar}

    monkeypatch.setattr(baseline, 'evaluate', controlled_metrics)
    model, metrics = train_baseline(report, root, regularization=(10., 1., 0.1, 0.01))
    assert metrics['selected_C'] == 0.1
    assert model.named_steps['logisticregression'].C == 0.1
    assert [trial['C'] for trial in metrics['trials']] == [0.01, 0.1, 1., 10.]
    assert metrics['test'] is None


def test_prepared_audio_tampering_is_rejected(prepared):
    report, root = prepared
    row = next(r for r in report['records'] if r['split'] == 'train')
    path = root / row['audio_path']
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match='Source waveform changed'):
        train_baseline(report, root, regularization=(1.,))


@pytest.mark.parametrize('evaluate_test', [False, True])
def test_cli_module_entrypoint(prepared, monkeypatch, capsys, evaluate_test):
    import runpy
    import sys

    report, root = prepared
    manifest = root / 'prepared.json'
    manifest.write_text(json.dumps(report), encoding='utf-8')
    output = root / 'nested' / 'evaluation.json'
    argv = ['acoustic_baseline', str(manifest), '--root', str(root),
            '--output-json', str(output), '--seed', '17']
    if evaluate_test:
        argv.append('--evaluate-test')
    monkeypatch.setattr(sys, 'argv', argv)
    # Execute the real module guard while preserving the original import.
    monkeypatch.delitem(sys.modules, 'neuroforge.acoustic_baseline', raising=False)
    runpy.run_module('neuroforge.acoustic_baseline', run_name='__main__')
    result = json.loads(output.read_text(encoding='utf-8'))
    assert result['seed'] == 17
    assert result['feature_dimension'] == 261
    assert len(result['trials']) == 4
    assert len(result['manifest_sha256']) == 64
    assert (result['test'] is not None) == evaluate_test
    assert 'Wrote evaluation report' in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['wrong_extension', 'exists', 'dangling_symlink'])
def test_cli_rejects_unsafe_output(prepared, monkeypatch, fault):
    from neuroforge.acoustic_baseline import main

    _, root = prepared
    output = root / ('report.txt' if fault == 'wrong_extension' else 'report.json')
    if fault == 'exists':
        output.write_text('preserve', encoding='utf-8')
    elif fault == 'dangling_symlink':
        output.symlink_to(root / 'missing-target')
    monkeypatch.setattr('sys.argv', ['acoustic_baseline', str(root / 'unused.json'),
                                    '--root', str(root), '--output-json', str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    if fault == 'exists':
        assert output.read_text(encoding='utf-8') == 'preserve'
    elif fault == 'dangling_symlink':
        assert output.is_symlink() and not output.exists()
    else:
        assert not output.exists()


def test_multiclass_metrics_against_independent_manual_oracle():
    labels = ['angry', 'happy', 'sad']
    truth = ['angry', 'angry', 'angry', 'happy', 'happy', 'sad']
    probabilities = np.array([
        [0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.2, 0.7, 0.1],
        [0.1, 0.8, 0.1], [0.1, 0.2, 0.7], [0.1, 0.2, 0.7],
    ])
    result = evaluate(labels, truth, probabilities)
    expected_cm = np.array([[2, 1, 0], [0, 1, 1], [0, 0, 1]])
    np.testing.assert_array_equal(result['confusion_matrix'], expected_cm)
    assert result['accuracy'] == pytest.approx(4 / 6)
    assert result['uar'] == pytest.approx((2/3 + 1/2 + 1) / 3)
    assert result['macro_f1'] == pytest.approx((4/5 + 2/4 + 2/3) / 3)
    correct_label_columns = [0, 0, 0, 1, 1, 2]
    expected_nll = -np.log(probabilities[np.arange(6), correct_label_columns]).mean()
    assert result['log_loss'] == pytest.approx(expected_nll)
    assert result['support'] == {'angry': 3, 'happy': 2, 'sad': 1}


def test_majority_prediction_does_not_hide_minority_failure():
    result = evaluate(['happy', 'sad'], ['happy'] * 9 + ['sad'],
                      np.tile([0.9, 0.1], (10, 1)))
    assert result['accuracy'] == pytest.approx(0.9)
    assert result['uar'] == 0.5
    assert result['macro_f1'] == pytest.approx(9/19)
    assert result['per_class_recall']['sad'] == 0.0


def test_repeated_candidates_are_deduplicated(prepared):
    report, root = prepared
    _, result = train_baseline(report, root, regularization=(1., 0.1, 1., 0.1))
    assert [trial['C'] for trial in result['trials']] == [0.1, 1.]
