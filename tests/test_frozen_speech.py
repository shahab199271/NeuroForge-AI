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
