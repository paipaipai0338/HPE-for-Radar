"""Single-track batching and augmentation. No identity decisions or window deletion."""
import json
from pathlib import Path

import numpy as np
import torch

from preprocess.gtprocess import get_gt_boxes
from run.utils.process_one_epoch import (
    adapt_coordinate_frame, jitter_bbox_mask, resample_cropped_pointcloud,
    prepare_pose_target, validate_coordinate_frame, validate_center_xy_in_low,
)


class SegmentedCollator:
    def __init__(self, tracking_cache_dir=None):
        self.directory = Path(tracking_cache_dir) if tracking_cache_dir else None
        if self.directory is not None and not self.directory.is_dir():
            raise ValueError(f'missing tracking cache directory: {self.directory}')
        self.tracking = {}

    def _tracking_boxes(self, sample):
        group = sample['group_id']
        if self.directory is None:
            return {}
        if group not in self.tracking:
            path = self.directory / (group.replace('/', '_') + '.npz')
            lookup = {}
            if path.exists():
                with np.load(path, allow_pickle=False) as data:
                    metadata = json.loads(str(data['metadata']))
                    boxes, stems, gt_stems = data['boxes'], data['stems'], data['gt_stems']
                if (metadata['group'] != group or boxes.shape != (len(stems), 6)
                        or gt_stems.shape != stems.shape or len(set(stems)) != len(stems)
                        or not np.isfinite(boxes).all() or not (boxes[:, 3:] > boxes[:, :3]).all()
                        or not np.allclose(metadata['rotation'], sample['gt_to_high_R'], rtol=0, atol=1e-5)
                        or not np.allclose(np.asarray(metadata['translation']).reshape(3),
                                           sample['gt_to_high_t'], rtol=0, atol=1e-5)):
                    raise ValueError(f'invalid tracking cache/calibration: {path}')
                lookup = {str(s): (str(g), b) for s, g, b in zip(stems, gt_stems, boxes)}
            self.tracking[group] = lookup
        return self.tracking[group]

    def __call__(self, batch):
        if not batch or any(s['crop_pointcloud'] for s in batch):
            raise ValueError('training collate requires nonempty, uncropped single-track samples')
        B, T = len(batch), len(batch[0]['gt_for_high'])
        result = {}
        if 'radar_high_pc' in batch[0]:
            C = batch[0]['radar_high_pc'][0].shape[1]
            N = max(len(p) for s in batch for p in s['radar_high_pc'])
            points = torch.zeros(B, T, N, C)
            mask = torch.zeros(B, T, N, dtype=torch.bool)
            current = torch.zeros_like(mask)
            baseline = torch.zeros_like(mask)
            tracking = torch.zeros(B, 1, T, N, dtype=torch.bool)
            for b, s in enumerate(batch):
                if len(s['radar_high_pc']) != T:
                    raise ValueError('inconsistent window length')
                lookup = self._tracking_boxes(s)
                for t, p in enumerate(s['radar_high_pc']):
                    if p.ndim != 2 or p.shape[1] != C:
                        raise ValueError('inconsistent point feature dimensions')
                    n, count = len(p), int(s['radar_high_pc_current_count'][t])
                    if not 0 < count <= n:
                        raise ValueError('invalid current point count')
                    points[b, t, :n] = torch.from_numpy(p.astype(np.float32))
                    mask[b, t, :n] = True
                    current[b, t, n-count:n] = True
                    pose = s['gt_for_high'][t, 0]
                    inside = ((p[:, :3] >= pose.min(0) - .3) & (p[:, :3] <= pose.max(0) + .3)).all(1)
                    baseline[b, t, :n] = torch.from_numpy(inside)
                    match = lookup.get(Path(s['pc_frame_names'][t]).stem)
                    # Existing cache has no person IDs: only original single-person GT is unambiguous.
                    if s['finite_people'][t] == 1 and match is not None and match[0] == Path(s['gt_frame_names'][t]).stem:
                        box = match[1]
                        tracking[b, 0, t, :n] = torch.from_numpy(
                            ((p[:, :3] >= box[:3]) & (p[:, :3] <= box[3:])).all(1))
            if not ((baseline & current).sum(-1) >= 10).all():
                raise ValueError('indexed sample lost its current-frame 10-point invariant')
            result = dict(radar_high_pc=dict(padded=points, mask=mask, current_mask=current,
                                            baseline_mask=baseline, tracking_mask=tracking))
        for key in ('gt', 'gt_for_high', 'gt_for_low'):
            pose = torch.from_numpy(np.stack([s[key] for s in batch])).float()
            valid = torch.ones(B, T, 1, dtype=torch.bool)
            result[key] = dict(padded=pose, mask=valid, bbox=get_gt_boxes(pose, valid, threshold=.3))
        for key in ('high_to_low_R', 'high_to_low_t'):
            value = np.stack([s[key] for s in batch])
            result[key] = torch.from_numpy(np.repeat(value[:, None], T, axis=1)).float()
        result['metadata'] = [{k: s[k] for k in (
            'group_id', 'scene_id', 'track_id', 'frame_indices', 'history_frame_indices',
            'original_slots', 'timestamps_ns', 'base_frame_names', 'signal_history_frame_indices')} for s in batch]
        result['group_id'] = [s['group_id'] for s in batch]
        if 'radar_high_bin' in batch[0]:
            result['radar_high_bin'] = torch.from_numpy(np.stack([s['radar_high_bin'] for s in batch]))
            result['bin_frame_index'] = torch.from_numpy(np.stack([s['bin_frame_index'] for s in batch]))
        return result


@torch.no_grad()
def prepare_segmented_batch(samples, task, data, device, stage):
    """Reuse all existing augmentation primitives, with non-destructive fallbacks."""
    validate_coordinate_frame(task, data)
    validate_center_xy_in_low(task, data)
    transformed = adapt_coordinate_frame(samples, task, data, stage)
    cloud, target = transformed['radar_high_pc'], transformed['gt_for_high']
    points = cloud['padded'].to(device)
    valid, current = cloud['mask'].to(device), cloud['current_mask'].to(device)
    pose = target['padded'].to(device)
    bounds = target['bbox'].to(device).permute(0, 2, 1, 3)
    xyz = points[:, None, ..., :3]
    crop = (((xyz >= bounds[..., :3].unsqueeze(-2)) &
             (xyz <= bounds[..., 3:].unsqueeze(-2))).all(-1)) & valid[:, None]
    # Rotation changes axis-aligned boxes. Retain the transformed original membership
    # if that change removes required current points (equivalent to an oriented crop).
    failed = (crop & current[:, None]).sum(-1) < 10
    original = cloud['baseline_mask'].to(device)[:, None]
    crop = torch.where(failed[..., None], original, crop)
    jitter = data.get('augmentation', {}).get('bbox_jitter', {})
    jitter_fallback = torch.zeros_like(failed)
    if jitter.get(f'enabled_{stage}', False):
        candidate = jitter_bbox_mask(xyz, bounds, valid[:, None], crop, jitter,
                                     cloud['tracking_mask'].to(device))
        jitter_fallback = (candidate & current[:, None]).sum(-1) < 10
        crop = torch.where(jitter_fallback[..., None], crop, candidate)
    if not ((crop & current[:, None]).sum(-1) >= 10).all():
        raise AssertionError('augmentation must not delete an indexed person/frame')
    center = points.new_zeros(points.shape[0], points.shape[1], 1, 3)
    if task.get('center_on_pointcloud', False) or task.get('center_xy_in_low', False):
        center[:, :, 0] = (points[..., :3] * crop[:, 0, ..., None]).sum(-2) / crop[:, 0].sum(-1)[..., None]
        if task.get('center_xy_in_low', False):
            center[..., 2] = 0
        points = torch.cat((points[..., :3] - center, points[..., 3:]), dim=-1)
        pose = pose - center.unsqueeze(-2)
    sampled, sampled_mask = resample_cropped_pointcloud(
        points, crop[:, 0], data.get('person_max_points', 200), random=stage == 'train')
    dropout = data.get('augmentation', {}).get('point_dropout', {})
    rescued = torch.zeros(sampled_mask.shape[:2], dtype=torch.bool, device=device)
    if dropout.get(f'enabled_{stage}', False):
        keep = torch.rand(sampled_mask.shape, device=device) >= dropout.get('probability', 0.)
        keep &= sampled_mask
        rescued = ~keep.any(-1)
        keep[rescued] = sampled_mask[rescued]
        sampled_mask = keep
        sampled = sampled.masked_fill(~keep[..., None], 0.)
    gt_mask = torch.ones(pose.shape[:3], dtype=torch.bool, device=device)
    gt = prepare_pose_target(dict(padded=pose, mask=gt_mask,
                                 bbox=get_gt_boxes(pose, gt_mask, threshold=.3)), task.get('pose_format', 'coco'))
    diagnostics = dict(coordinate_crop_fallback=int(failed.sum()),
                       jitter_fallback=int(jitter_fallback.sum()), dropout_fallback=int(rescued.sum()),
                       tracking_candidate_frames=int(cloud['tracking_mask'].any(-1).sum()),
                       current_min=int((crop & current[:, None]).sum(-1).min()))
    return dict(input=sampled, mask=sampled_mask), gt, center, diagnostics


@torch.no_grad()
def prepare_segmented_bin_batch(samples, cfg, device, model, radar):
    """Reuse legacy model-specific spectra; association remains in the Dataset."""
    task, data = cfg['task'], cfg['data']
    gt = prepare_pose_target({k: v.to(device) for k, v in samples['gt_for_high'].items()},
                             task.get('pose_format', 'coco'))
    from preprocess.dpk_input import prepare_input
    value = prepare_input(samples, 'radar_high_bin', device, model, data, cfg['model'], radar)
    return dict(input=value, bbox=gt['bbox'], bbox_mask=gt['mask']), gt, None, {}
