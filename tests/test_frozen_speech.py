# NeuroForge AI
# Maintainer: Shahab Baloochi

import hashlib
import json
import wave

import numpy as np
import pytest
import torch

from neuroforge.frozen_speech import FrozenSpeechEncoder, minimum_samples, snapshot_digest, statistics_pool
from neuroforge.speech_dataset import SpeechRecord, prepare_manifest
from neuroforge.speech_encoder_comparison import compare_frozen


def _tiny_export(root, family):
    # Real architecture execution with randomly initialized tiny weights.
    # These are not pretrained checkpoints or speech-accuracy evidence.
    from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

    torch.manual_seed(7)
    config = AutoConfig.for_model(
        family, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=24, conv_dim=(8, 8), conv_stride=(4, 4), conv_kernel=(8, 4),
        num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=2,
        feat_extract_norm='layer' if family == 'hubert' else 'group',
        mask_time_prob=0., apply_spec_augment=False, layerdrop=0.,
    )
    AutoModel.from_config(config).save_pretrained(root, safe_serialization=True)
    Wav2Vec2FeatureExtractor(sampling_rate=16000, do_normalize=True,
                             return_attention_mask=True).save_pretrained(root)
    return root


def test_minimum_samples_matches_convolution():
    for frames in (1, 2, 7):
        n = minimum_samples((8, 4), (4, 4), frames)
        x = torch.zeros(1, 1, n)
        x = torch.nn.functional.conv1d(x, torch.ones(1, 1, 8), stride=4)
        x = torch.nn.functional.conv1d(x, torch.ones(1, 1, 4), stride=4)
        assert x.shape[-1] == frames


@pytest.mark.parametrize('kernels,strides,frames', [
    ((), (), 2), ((3,), (2, 2), 2), ((0,), (2,), 1),
    ((3,), (True,), 2), ((3,), (2,), 0), ((3,), (2,), True),
])
def test_bad_geometry(kernels, strides, frames):
    with pytest.raises(ValueError, match='geometry'):
        minimum_samples(kernels, strides, frames)


def test_statistics_pool_independent_numpy():
    x = np.array([[[1., 5.], [3., 1.], [2., 3.]]])
    expected = np.concatenate((x.mean(axis=1), x.std(axis=1)), axis=1)[0]
    np.testing.assert_allclose(statistics_pool(torch.tensor(x)), expected, rtol=1e-6)
    np.testing.assert_array_equal(statistics_pool(torch.ones(1, 1, 2)), [1, 1, 0, 0])


@pytest.mark.parametrize('x', [torch.zeros(2, 3, 4), torch.zeros(1, 0, 2),
                               torch.ones(1, 2, 3, dtype=torch.int64),
                               torch.full((1, 2, 3), float('nan'))])
def test_bad_hidden_states(x):
    with pytest.raises(ValueError):
        statistics_pool(x)


def test_snapshot_fingerprint(tmp_path):
    with pytest.raises(ValueError, match='existing local'):
        snapshot_digest(tmp_path / 'missing')
    with pytest.raises(ValueError, match='Missing local'):
        snapshot_digest(tmp_path)
    for name in ('config.json', 'preprocessor_config.json', 'model.safetensors'):
        (tmp_path / name).write_bytes(name.encode())
    first = snapshot_digest(tmp_path)
    assert len(first) == 64
    assert first == snapshot_digest(tmp_path)
    (tmp_path / 'model.safetensors').write_bytes(b'changed')
    assert first != snapshot_digest(tmp_path)


@pytest.mark.parametrize('family', ['wavlm', 'hubert', 'wav2vec2'])
def test_local_encoder_real_architecture(tmp_path, family):
    model_path = _tiny_export(tmp_path / family, family)
    encoder = FrozenSpeechEncoder(model_path)
    meta = encoder.describe()
    assert meta['family'] == family
    assert meta['hidden_size'] == 16
    assert meta['transformer_layers'] == 2
    assert meta['unused_checkpoint_keys'] == []
    assert not encoder.model.training
    assert all(not p.requires_grad for p in encoder.model.parameters())
    samples = np.sin(np.arange(320) * 0.1)
    actual = encoder.encode(samples)
    again = encoder.encode(samples)
    for key in ('last', 'last4'):
        assert actual[key].shape == (32,)
        assert np.isfinite(actual[key]).all()
        np.testing.assert_array_equal(actual[key], again[key])
    with pytest.raises(ValueError, match='too short'):
        encoder.encode(np.zeros(encoder.min_samples - 1))


def test_device_and_extractor_contract(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='Only CPU'):
        FrozenSpeechEncoder(tmp_path, 'meta')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='unavailable'):
        FrozenSpeechEncoder(tmp_path, 'cuda')
    root = _tiny_export(tmp_path / 'wav2vec2', 'wav2vec2')
    config = root / 'preprocessor_config.json'
    data = json.loads(config.read_text())
    data['sampling_rate'] = 8000
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='16 kHz'):
        FrozenSpeechEncoder(root)


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / 'audio'
    root.mkdir()
    records = []
    for i, split in enumerate(('train', 'train', 'validation', 'test')):
        for j, label in enumerate(('happy', 'sad')):
            path = f'u{i}-{j}.wav'
            rate = 16000
            t = np.arange(1600) / rate
            x = 0.4 * np.sin(2 * np.pi * (180 + j * 500 + i * 7) * t)
            with wave.open(str(root / path), 'wb') as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(rate)
                out.writeframes(np.rint(x * 32767).astype('<i2').tobytes())
            records.append(SpeechRecord(f'u{i}-{j}', f's{i}', path, label, split))
    return prepare_manifest(records, root), root


def test_frozen_comparison_does_not_read_test(prepared, tmp_path):
    report, root = prepared
    for row in report['records']:
        if row['split'] == 'test':
            (root / row['audio_path']).unlink()
    model = _tiny_export(tmp_path / 'encoder', 'wav2vec2')
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    result = compare_frozen(report, root, [model], regularization=(0.1, 1.))
    assert result['test'] is None
    assert torch.get_float32_matmul_precision() == precision
    assert torch.backends.cuda.matmul.allow_tf32 == tf32
    assert torch.backends.cudnn.allow_tf32 == cudnn
    expected = hashlib.sha256(json.dumps(report, sort_keys=True,
                                         allow_nan=False).encode()).hexdigest()
    assert result['manifest_sha256'] == expected
    assert len(result['candidates']) == 5
    assert result['selected_candidate'] == result['candidates'][0]['candidate']
    dimensions = {c['representation']: c['dimension'] for c in result['candidates']}
    assert dimensions == {'acoustic': 261, 'last': 32, 'last4': 32,
                          'last+acoustic': 293, 'last4+acoustic': 293}
    for c in result['candidates']:
        assert len(c['trials']) == 2
        assert sum(c['validation']['support'].values()) == 2
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('paths', [[], ['same', 'same']])
def test_invalid_model_paths(prepared, paths):
    report, root = prepared
    with pytest.raises(ValueError, match='distinct'):
        compare_frozen(report, root, paths)


@pytest.mark.parametrize('seed', [-1, True, 2**32])
def test_invalid_seed(prepared, seed):
    report, root = prepared
    with pytest.raises(ValueError, match='unsigned 32-bit'):
        compare_frozen(report, root, ['unused'], seed=seed)


@pytest.mark.parametrize('values', [(), (0,), (float('nan'),), (True,)])
def test_invalid_c(prepared, values):
    report, root = prepared
    with pytest.raises(ValueError, match='Regularization'):
        compare_frozen(report, root, ['unused'], regularization=values)


def test_comparison_cli(prepared, tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    report, root = prepared
    model = _tiny_export(tmp_path / 'encoder', 'hubert')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(report), encoding='utf-8')
    output = tmp_path / 'results' / 'comparison.json'
    monkeypatch.setattr(sys, 'argv', ['speech_encoder_comparison', str(manifest),
                                    '--root', str(root), '--models', str(model),
                                    '--output-json', str(output)])
    monkeypatch.delitem(sys.modules, 'neuroforge.speech_encoder_comparison', raising=False)
    runpy.run_module('neuroforge.speech_encoder_comparison', run_name='__main__')
    result = json.loads(output.read_text())
    assert len(result['candidates']) == 5
    assert result['test'] is None
    assert 'validation only' in capsys.readouterr().out


def test_cli_preserves_existing_file(tmp_path, monkeypatch):
    from neuroforge.speech_encoder_comparison import main

    output = tmp_path / 'existing.json'
    output.write_text('preserve', encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['speech_encoder_comparison', 'unused.json',
                                    '--root', str(tmp_path), '--models', 'unused',
                                    '--output-json', str(output)])
    with pytest.raises(SystemExit):
        main()
    assert output.read_text() == 'preserve'

@pytest.fixture
def local_encoder(tmp_path):
    return FrozenSpeechEncoder(_tiny_export(tmp_path / 'local', 'wav2vec2'))


@pytest.mark.parametrize('fault', ['unsupported', 'adapter', 'zero_layers'])
def test_reject_unsupported_encoder_configuration(tmp_path, fault):
    root = _tiny_export(tmp_path / 'model', 'wav2vec2')
    path = root / 'config.json'
    config = json.loads(path.read_text())
    if fault == 'unsupported':
        config['model_type'] = 'bert'
        expected = 'Unsupported speech encoder'
    elif fault == 'adapter':
        config['add_adapter'] = True
        expected = 'Adapter-equipped'
    else:
        config['num_hidden_layers'] = 0
        expected = 'at least one transformer layer'
    path.write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match=expected):
        FrozenSpeechEncoder(root)


def test_missing_checkpoint_parameter_is_rejected(tmp_path):
    from safetensors.torch import load_file, save_file

    root = _tiny_export(tmp_path / 'model', 'hubert')
    path = root / 'model.safetensors'
    state = load_file(str(path))
    name = next(k for k in state if 'encoder.layers.0.attention.q_proj.weight' in k)
    del state[name]
    save_file(state, str(path), metadata={'format': 'pt'})
    with pytest.raises(ValueError, match='Incomplete encoder'):
        FrozenSpeechEncoder(root)


def test_snapshot_change_during_load(tmp_path, monkeypatch):
    from neuroforge import frozen_speech

    root = _tiny_export(tmp_path / 'model', 'wav2vec2')
    real_digest = snapshot_digest(root)
    digests = iter([real_digest, '0' * 64])
    monkeypatch.setattr(frozen_speech, 'snapshot_digest', lambda _: next(digests))
    with pytest.raises(ValueError, match='changed during loading'):
        FrozenSpeechEncoder(root)


@pytest.mark.parametrize('fault', ['length', 'nan', 'mask_shape', 'mask_zero'])
def test_encoder_rejects_corrupted_extractor_output(local_encoder, monkeypatch, fault):
    def bad_extract(samples, **kwargs):
        values = torch.zeros(1, len(samples))
        mask = torch.ones_like(values, dtype=torch.long)
        if fault == 'length':
            values = values[:, :-1]
        elif fault == 'nan':
            values[0, 0] = float('nan')
        elif fault == 'mask_shape':
            mask = mask[:, :-1]
        else:
            mask[0, -1] = 0
        return {'input_values': values, 'attention_mask': mask}

    monkeypatch.setattr(local_encoder, 'extractor', bad_extract)
    expected = 'Feature extractor' if fault in ('length', 'nan') else 'Unexpected padding'
    with pytest.raises(ValueError, match=expected):
        local_encoder.encode(np.zeros(320))


def test_encoder_no_mask_path(local_encoder, monkeypatch):
    original = local_encoder.extractor

    def no_mask(*args, **kwargs):
        result = original(*args, **kwargs)
        result.pop('attention_mask', None)
        return result

    samples = np.sin(np.arange(320) * 0.1)
    expected = local_encoder.encode(samples)
    monkeypatch.setattr(local_encoder, 'extractor', no_mask)
    actual = local_encoder.encode(samples)
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize('fault', ['layer_count', 'hidden_width'])
def test_encoder_rejects_wrong_hidden_state_contract(local_encoder, monkeypatch, fault):
    from types import SimpleNamespace

    original = local_encoder.model.forward

    def bad_forward(**kwargs):
        result = original(**kwargs)
        states = result.hidden_states
        if fault == 'layer_count':
            states = states[:-1]
        else:
            states = (*states[:-1], states[-1][..., :-1])
        return SimpleNamespace(hidden_states=states)

    monkeypatch.setattr(local_encoder.model, 'forward', bad_forward)
    expected = 'number of encoder hidden states' if fault == 'layer_count' else 'hidden width'
    with pytest.raises(RuntimeError, match=expected):
        local_encoder.encode(np.zeros(320))


def test_pool_rejects_overflow_from_finite_input():
    # Finite FP32 inputs whose reduction is not representable in FP32.
    extreme = torch.full((1, 4, 2), torch.finfo(torch.float32).max)
    with pytest.raises(ValueError, match='Nonfinite pooled'):
        statistics_pool(extreme)


def test_pool_shape_guards():
    for value in (torch.zeros(2, 4), torch.zeros(1, 2, 0)):
        with pytest.raises(ValueError, match='frame sequence'):
            statistics_pool(value)


def test_duplicate_snapshot_and_precision_restoration(prepared, tmp_path):
    import shutil

    report, root = prepared
    first = _tiny_export(tmp_path / 'first', 'wav2vec2')
    second = tmp_path / 'second'
    shutil.copytree(first, second)
    original = (torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32)
    with pytest.raises(ValueError, match='Duplicate encoder snapshot'):
        compare_frozen(report, root, [first, second], regularization=(1.,))
    assert (torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32) == original


def test_comparison_rejects_short_utterance(prepared, tmp_path):
    report, root = prepared
    records = [SpeechRecord(**{k: row[k] for k in (
        'utterance_id', 'speaker_id', 'audio_path', 'emotion', 'split')})
        for row in report['records']]
    short = next(r for r in records if r.split == 'train')
    with wave.open(str(root / short.audio_path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(np.arange(16, dtype='<i2').tobytes())
    prepared_report = prepare_manifest(records, root)
    model = _tiny_export(tmp_path / 'encoder', 'wav2vec2')
    with pytest.raises(ValueError, match='too short'):
        compare_frozen(prepared_report, root, [model], regularization=(1.,))


def test_comparison_rejects_label_order_change(prepared, tmp_path, monkeypatch):
    from neuroforge import speech_encoder_comparison as comparison

    report, root = prepared
    model = _tiny_export(tmp_path / 'encoder', 'wav2vec2')
    original = comparison._features

    def changed_features(rows, root, encoder=None):
        features, labels = original(rows, root, encoder)
        if encoder is not None:
            labels = labels[::-1]
        return features, labels

    monkeypatch.setattr(comparison, '_features', changed_features)
    with pytest.raises(RuntimeError, match='Label order changed'):
        compare_frozen(report, root, [model], regularization=(1.,))


def test_linear_probe_checks_probability_column_order(monkeypatch):
    from neuroforge import speech_encoder_comparison as comparison

    class WrongOrder:
        classes_ = ['sad', 'happy']

        def fit(self, x, y):
            return self

        def predict_proba(self, x):
            pytest.fail('Wrong class order must fail before prediction')

    monkeypatch.setattr(comparison, 'make_pipeline', lambda *args: WrongOrder())
    x = np.zeros((2, 3))
    y = np.array(['happy', 'sad'])
    with pytest.raises(RuntimeError, match='classifier label order'):
        comparison._probe(['happy', 'sad'], x, y, x, y, [1.], 42)


@pytest.mark.parametrize('fault', ['suffix', 'symlink'])
def test_comparison_cli_rejects_invalid_output(tmp_path, monkeypatch, fault):
    from neuroforge.speech_encoder_comparison import main

    output = tmp_path / ('report.txt' if fault == 'suffix' else 'report.json')
    if fault == 'symlink':
        output.symlink_to(tmp_path / 'missing')
    monkeypatch.setattr('sys.argv', ['speech_encoder_comparison', 'unused.json',
                                    '--root', str(tmp_path), '--models', 'unused',
                                    '--output-json', str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not output.exists()
