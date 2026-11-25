"""Experiment-only DPK input; use the exact inspector geometry and peak selection."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from preprocess.dpk_spectra import Spectra, sky_mean, VELOCITY_RESOLUTION
from preprocess.radarpreprocess_skyrelay import AlgCfg, StructParam, SignalProcessConfig
from run.utils.segmented_pipeline import SegmentedCollator

HERE = Path(__file__).resolve().parent
SHAPE = (70, 64, 64, 32)


def cache_path(sample):
    key = json.dumps([sample['group_id'], np.asarray(sample['bin_frame_index']).tolist(),
                      sample['base_frame_names'], np.asarray(sample['timestamps_ns']).tolist()], ensure_ascii=False)
    digest = hashlib.sha256(key.encode()).hexdigest()
    return HERE.parent / 'cache/dpk' / digest[:2] / (digest + '.npz')


class DPKCollator(SegmentedCollator):
    def __init__(self, tracking_cache_dir=None):
        super().__init__(tracking_cache_dir)
        sky = AlgCfg(StructParam())
        self.signal = SignalProcessConfig()
        self.signal.init_winVel(sky)
        self.signal.init_steeringMatrix(sky)
        args = SimpleNamespace(device='cpu', angle_bins=[128, 32],
                               xyz_limits=[0, 6, -3, 3, -2, 2], cube_size=list(SHAPE[1:]), max_velocity=1.5)
        self.spectra = Spectra(args, sky)
        self.channels = np.flatnonzero(abs((np.arange(64) - 32) * VELOCITY_RESOLUTION) <= 1.5)
        self.channels = np.r_[self.channels, np.arange(64, 70)]

    def encode(self, sample):
        indices = np.asarray(sample['bin_frame_index'])
        if indices.shape != (7,) or (np.diff(indices) != 1).any():
            raise ValueError('DPK experiment requires T=1 plus six consecutive BIN frames')
        path = cache_path(sample)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                flat, values = saved['indices'], saved['values']
        else:
            cubes = np.asarray(sample['radar_high_bin'])
            if (cubes.shape != (7, 256, 64, 16) or not np.iscomplexobj(cubes)
                    or not np.isfinite(cubes).all()):
                raise ValueError('DPK requires finite complex BIN cubes [7,256,64,16]')
            means = [sky_mean(cube, self.signal) for cube in cubes]
            dxyz, kxyz, _, _ = self.spectra.process(cubes[-1], means, self.signal)
            volume = np.concatenate((dxyz, kxyz))
            nonzero = np.nonzero(volume)
            flat = np.ravel_multi_index((self.channels[nonzero[0]], *nonzero[1:]), SHAPE).astype(np.int32)
            values = np.log1p(volume[nonzero]).astype(np.float32)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f'.{os.getpid()}.tmp')
            with temporary.open('wb') as stream:
                np.savez(stream, indices=flat, values=values)
            temporary.replace(path)
        if (flat.ndim != 1 or flat.dtype != np.int32 or values.shape != flat.shape
                or not np.isfinite(values).all() or (values < 0).any()
                or (flat < 0).any() or (flat >= np.prod(SHAPE)).any()):
            raise ValueError(f'invalid DPK cache: {path}')
        return flat, values

    def __call__(self, batch):
        encoded = [self.encode(sample) for sample in batch]
        # BIN preprocessing stays in CPU workers; transfer only nonzero voxels to GPU.
        result = super().__call__([{k: v for k, v in sample.items() if k != 'radar_high_bin'} for sample in batch])
        result['dpk_indices'] = torch.from_numpy(np.concatenate([
            indices.astype(np.int64) + b * np.prod(SHAPE) for b, (indices, _) in enumerate(encoded)]))
        result['dpk_values'] = torch.from_numpy(np.concatenate([values for _, values in encoded]))
        return result


@torch.no_grad()
def prepare_input(samples, input_key, device, model, data, model_config, radar):
    assert model_config['name'] == 'ResNet3D' and data['T'] == 1
    assert data['include_kxyz'] and data['cube_size'] == list(SHAPE[1:])
    shape = (len(samples['metadata']), 1, *SHAPE)
    result = torch.zeros(shape, device=device)
    result.view(-1)[samples['dpk_indices'].to(device, non_blocking=True)] = samples['dpk_values'].to(device, non_blocking=True)
    return result
