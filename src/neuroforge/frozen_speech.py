# NeuroForge AI
# Maintainer: Shahab Baloochi

"""Offline, full-precision frozen speech representations for model comparison."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .acoustic_features import _signal
from .speech_dataset import TARGET_RATE


FAMILIES = ('wavlm', 'hubert', 'wav2vec2')
SNAPSHOT_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')


def snapshot_digest(directory):
    """Fingerprint the exact supported, unsharded local model export."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError('Provide an existing local model directory')
    digest = hashlib.sha256()
    for name in SNAPSHOT_FILES:
        path = root / name
        if not path.is_file():
            raise ValueError(f'Missing local model file: {name}')
        file_hash = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                file_hash.update(chunk)
        digest.update(name.encode('ascii') + b':' + file_hash.digest())
    return digest.hexdigest()


def minimum_samples(kernels, strides, frames=2):
    if (not kernels or len(kernels) != len(strides) or type(frames) is not int
            or frames < 1 or any(type(v) is not int or v < 1
                                 for v in (*kernels, *strides))):
        raise ValueError('Invalid convolution geometry')
    length = frames
    for kernel, stride in reversed(list(zip(kernels, strides))):
        length = (length - 1) * stride + kernel
    return length


def statistics_pool(hidden):
    """Mean and population standard deviation of an unpadded frame sequence."""
    if (hidden.ndim != 3 or hidden.shape[0] != 1
            or hidden.shape[1] < 1 or hidden.shape[2] < 1
            or not torch.is_floating_point(hidden)):
        raise ValueError('Expected one nonempty floating-point frame sequence')
    h = hidden.float()
    if not bool(torch.isfinite(h).all()):
        raise ValueError('Nonfinite hidden states')
    result = torch.cat((h.mean(dim=1), h.std(dim=1, unbiased=False)), dim=-1)[0]
    if not bool(torch.isfinite(result).all()):
        raise ValueError('Nonfinite pooled representation')
    return result.detach().cpu().double().numpy()


class FrozenSpeechEncoder:
    """Load a verified local export; one utterance at a time without padding.

    Keeping native sequence lengths avoids group-normalization contamination
    from padded input. It deliberately trades batching throughput for a
    clean reference. No gradient, quantization or remote code is used.
    """

    def __init__(self, directory, device='cpu'):
        from transformers import AutoConfig, AutoFeatureExtractor, AutoModel

        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError('Only CPU and CUDA are supported')
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.fingerprint = snapshot_digest(directory)
        local = str(Path(directory).resolve())
        options = dict(local_files_only=True, trust_remote_code=False)
        config = AutoConfig.from_pretrained(local, **options)
        if config.model_type not in FAMILIES:
            raise ValueError('Unsupported speech encoder family')
        if getattr(config, 'add_adapter', False):
            raise ValueError('Adapter-equipped encoders are not supported')
        self.family = config.model_type
        self.hidden_size = config.hidden_size
        self.layers = config.num_hidden_layers
        if self.layers < 1:
            raise ValueError('Encoder must have at least one transformer layer')
        self.extractor = AutoFeatureExtractor.from_pretrained(local, **options)
        if self.extractor.sampling_rate != TARGET_RATE:
            raise ValueError('Encoder feature extractor must use 16 kHz')
        self.min_samples = minimum_samples(config.conv_kernel, config.conv_stride)
        self.model, info = AutoModel.from_pretrained(
            local, config=config, use_safetensors=True,
            output_loading_info=True, **options)
        if any(info.get(key) for key in ('missing_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError('Incomplete encoder weight loading; no random fallback')
        self.unused_checkpoint_keys = sorted(info.get('unexpected_keys', []))
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval()
        self.model.requires_grad_(False)
        if snapshot_digest(directory) != self.fingerprint:
            raise ValueError('Model snapshot changed during loading')

    def describe(self):
        return {
            'family': self.family, 'snapshot_sha256': self.fingerprint,
            'hidden_size': self.hidden_size, 'transformer_layers': self.layers,
            'minimum_samples': self.min_samples,
            'unused_checkpoint_keys': self.unused_checkpoint_keys,
            'device': str(self.device), 'precision': 'float32',
            'padding': 'none-single-utterance',
        }

    def encode(self, samples):
        x = _signal(samples, TARGET_RATE)
        if x.size < self.min_samples:
            raise ValueError(f'Utterance too short for encoder: need {self.min_samples} samples')
        inputs = self.extractor(x.astype(np.float32), sampling_rate=TARGET_RATE,
                                padding=False, return_tensors='pt')
        values = inputs['input_values']
        if values.shape != (1, x.size) or not bool(torch.isfinite(values).all()):
            raise ValueError('Feature extractor changed waveform length or returned nonfinite data')
        kwargs = {'input_values': values.to(self.device, dtype=torch.float32)}
        # Some checkpoints were trained with no attention mask. If the
        # extractor supplies one for an unpadded waveform, require all ones.
        if 'attention_mask' in inputs:
            mask = inputs['attention_mask']
            if mask.shape != values.shape or not bool((mask == 1).all()):
                raise ValueError('Unexpected padding in singleton encoder input')
            if self.model.config.feat_extract_norm == 'layer':
                kwargs['attention_mask'] = mask.to(self.device)
        with torch.inference_mode(), torch.autocast(self.device.type, enabled=False):
            output = self.model(**kwargs, output_hidden_states=True, return_dict=True)
            states = output.hidden_states
            if len(states) != self.layers + 1:
                raise RuntimeError('Unexpected number of encoder hidden states')
            last = states[-1]
            if last.shape[-1] != self.hidden_size:
                raise RuntimeError('Unexpected encoder hidden width')
            # Exclude the pre-transformer representation for shallow models.
            average = torch.stack(states[-min(4, self.layers):]).mean(dim=0)
            return {'last': statistics_pool(last),
                    'last4': statistics_pool(average)}
