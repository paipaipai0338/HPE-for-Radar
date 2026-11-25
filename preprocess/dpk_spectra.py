from copy import copy
import numpy as np
import torch
from preprocess.radarpreprocess_skyrelay import (
    fft1dMeanCalc, fft2dCalc, fft2dAbsSum, RadarUserCfg, CfarRst, angleCalcD, framePoints2pc,
)

RANGE_RESOLUTION = 0.025
VELOCITY_RESOLUTION = 0.1252

def sky_mean(cube, signal):
    fft1d = cube.transpose(1, 2, 0).reshape(64, 4, 4, 256)
    return fft1dMeanCalc(fft1d * signal.winVel.T[:, :, None, None]).astype(np.complex64)

class Spectra:
    def __init__(self, args, sky):
        self.args = args
        self.sky = sky
        self.limits = np.asarray(args.xyz_limits).reshape(3, 2)

    def dpk_xyz(self, snapshots, signal):
        """每个 RD/RK 单元仅保留 DPK 有效峰，以平方幅度作为功率分配到 XYZ。"""
        data = snapshots.detach().cpu().numpy()
        ranges, dopplers, _ = data.shape
        detections = [CfarRst(r, d, 0) for r in range(ranges) for d in range(dopplers)]
        cfg = copy(self.sky)
        cfg.pc_gen_method = 1
        peaks = angleCalcD(data.reshape(-1, 16), detections, cfg, signal)
        result = np.zeros((dopplers, *self.args.cube_size), dtype=np.float32)
        if not peaks:
            return result
        # 复用点云坐标约定，速度列此处不使用，D bin 由检测索引保留。
        cloud = framePoints2pc(peaks, cfg, RANGE_RESOLUTION, VELOCITY_RESOLUTION)
        bins = np.array([int(p.d2Idx) for p in peaks if int(p.d1Idx) >= cfg.minRangeBin])
        power = (cloud[:, 4] / cfg.numAntA) ** 2
        return self.splat_peaks(cloud[:, :3], bins, power, dopplers)

    def splat_peaks(self, positions, bins, power, dopplers):
        """峰值功率按三线性权重分给相邻体素；范围外的峰直接丢弃。"""
        shape = np.asarray(self.args.cube_size)
        limits = np.asarray(self.limits)
        valid = ((positions >= limits[:, 0]) & (positions <= limits[:, 1])).all(axis=1)
        positions, bins, power = positions[valid], bins[valid], power[valid]
        coordinates = (positions - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) * (shape - 1)
        lower = np.floor(coordinates).astype(int)
        fraction = coordinates - lower
        result = np.zeros((dopplers, *shape), dtype=np.float32)
        for offset in np.ndindex(2, 2, 2):
            offset = np.asarray(offset)
            indices = np.minimum(lower + offset, shape - 1)
            weight = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
            np.add.at(result, (bins, indices[:, 0], indices[:, 1], indices[:, 2]), power * weight)
        return result

    @torch.inference_mode()
    def snapshots(self, cube, means, signal):
        fft1d = cube.transpose(1, 2, 0).reshape(64, 4, 4, 256)
        doppler = fft2dCalc(fft1d, fft1dMeanCalc(fft1d), RadarUserCfg(), signal, self.sky)
        rd = fft2dAbsSum(doppler).T.copy()
        doppler = doppler.reshape(64, 16, 256).transpose(2, 0, 1)
        velocity = (np.arange(64) - 32) * VELOCITY_RESOLUTION
        selected = abs(velocity) <= self.args.max_velocity
        gain = signal.winVel.sum(axis=1).repeat(4)
        doppler = torch.as_tensor((doppler[:, selected] / gain).astype(np.complex64),
                                 device=self.args.device)
        gain = signal.winVel.mean(axis=1).repeat(4)
        differences = np.stack([means[-1] - old for old in means[-2::-1]])
        snapshots = differences.reshape(-1, 16, 256).transpose(2, 0, 1)
        snapshots = torch.as_tensor((snapshots / gain).astype(np.complex64), device=self.args.device)
        return doppler, snapshots, velocity[selected], rd

    @torch.inference_mode()
    def process(self, cube, means, signal):
        doppler, difference, velocity, rd = self.snapshots(cube, means, signal)
        return self.dpk_xyz(doppler, signal), self.dpk_xyz(difference, signal), velocity, rd

