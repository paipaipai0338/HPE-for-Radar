import torch
from preprocess.gtprocess import get_gt_boxes
from utils.MOCAP21 import coco_to_mocap
from utils.skeleton import get_pose_layout


def prepare_pose_target(gt, pose_format='coco'):
    get_pose_layout(pose_format)
    if pose_format == 'mocap':
        pose = gt['padded'].masked_fill(~gt['mask'][..., None, None], 0.)
        return {**gt, 'padded': coco_to_mocap(pose)}
    return gt


def validate_coordinate_frame(cfg_task, cfg_data):
    if cfg_task.get('coordinate', 'high') not in ('high', 'low'):
        raise ValueError('coordinate 必须为 high 或 low')
    count = cfg_data.get('person_max_points', 200)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError('person_max_points 必须为正整数')
    augmentation = cfg_data.get('augmentation', {})
    for name, keys in (('radar_rotation', ('roll_range_deg', 'pitch_range_deg', 'yaw_range_deg')),
                       ('radar_height', ('delta_height_range_m',))):
        config = augmentation.get(name, {})
        for key in keys:
            limits = torch.as_tensor(config.get(key, [0., 0.]), dtype=torch.float32)
            if limits.shape != (2,) or not torch.isfinite(limits).all() or limits[0] > limits[1]:
                raise ValueError(f'{name}.{key} 必须为有限的 [min,max]')
    drop = augmentation.get('point_dropout', {})
    probability = drop.get('probability', 0.)
    if not 0 <= probability <= 1:
        raise ValueError('point_dropout.probability 必须在 [0,1]')
    jitter = augmentation.get('bbox_jitter', {})
    for stage in ('train', 'val'):
        if type(jitter.get(f'enabled_{stage}', False)) is not bool:
            raise ValueError(f'bbox_jitter.enabled_{stage} 必须为布尔值')
    for key, default in (('translation_max_m', [0.1] * 3), ('rotation_max_deg', [3.] * 3)):
        limits = torch.as_tensor(jitter.get(key, default), dtype=torch.float32)
        if limits.shape != (3,) or not torch.isfinite(limits).all() or (limits < 0).any():
            raise ValueError(f'bbox_jitter.{key} 必须为三个有限的非负数')
    scale = torch.as_tensor(jitter.get('scale_range', [0.9, 1.1]), dtype=torch.float32)
    if scale.shape != (2,) or not torch.isfinite(scale).all() or scale[0] <= 0 or scale[0] > scale[1]:
        raise ValueError('bbox_jitter.scale_range 必须为有限的正数 [min,max]')
    for key, default in (('probability', 0.7), ('min_point_iou', 0.7), ('tracking_probability', 0.5)):
        value = jitter.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f'bbox_jitter.{key} 必须在 [0,1]')
    if jitter.get('min_point_iou', 0.7) == 0:
        raise ValueError('bbox_jitter.min_point_iou 必须大于 0')
    attempts = jitter.get('max_attempts', 4)
    if type(attempts) is not int or attempts <= 0:
        raise ValueError('bbox_jitter.max_attempts 必须为正整数')
    if cfg_task.get('center_on_pointcloud', False) and cfg_task.get('center_xy_in_low', False):
        raise ValueError('两种中心化不能同时开启')
    height = augmentation.get('radar_height', {})
    if cfg_task.get('center_on_pointcloud', False) and any(height.get(f'enabled_{stage}', False) for stage in ('train', 'val')):
        raise ValueError('XYZ 中心化会抵消高度增广，不能同时开启')
    enabled_augmentation = any(augmentation.get(name, {}).get(f'enabled_{stage}', False)
                               for name in ('radar_rotation', 'radar_height', 'point_dropout', 'bbox_jitter')
                               for stage in ('train', 'val'))
    if enabled_augmentation or cfg_task.get('coordinate', 'high') == 'low':
        if cfg_task['input'] != 'radar_high_pc' or cfg_task['output'] != 'gt_for_high':
            raise ValueError('坐标转换和点云增广要求 radar_high_pc / gt_for_high')


def validate_center_xy_in_low(cfg_task, cfg_data):
    if cfg_task.get('center_xy_in_low', False) and cfg_task.get('coordinate', 'high') != 'low':
        raise ValueError('center_xy_in_low 要求 coordinate: low')


@torch.no_grad()
def adapt_coordinate_frame(samples, cfg_task, cfg_data=None, stage='val'):
    """共享场景变换：高度在原始 low 中施加，角度在 high 中施加。"""
    if 'pc' not in cfg_task['input']:
        return samples
    augmentation = (cfg_data or {}).get('augmentation', {})
    cloud, target = samples[cfg_task['input']], samples[cfg_task['output']]
    rotation, translation = samples['high_to_low_R'], samples['high_to_low_t']
    batch_size = cloud['padded'].shape[0]
    height = augmentation.get('radar_height', {})
    angles = augmentation.get('radar_rotation', {})
    matrices = torch.eye(3).repeat(batch_size, 1, 1)
    if angles.get(f'enabled_{stage}', False):
        from data2datasets.segmented_dataset import SegmentedHPE_Dataset
        for index in range(batch_size):
            values = [torch.empty(()).uniform_(*angles[key]).item()
                      for key in ('roll_range_deg', 'pitch_range_deg', 'yaw_range_deg')]
            matrices[index] = torch.from_numpy(SegmentedHPE_Dataset._rotation_matrix_from_euler_deg(*values))
    delta = torch.zeros(batch_size, 1, 1, 3)
    if height.get(f'enabled_{stage}', False):
        delta[..., 2].uniform_(*height['delta_height_range_m'])

    def transform(xyz, mask):
        original_shape = xyz.shape
        xyz = xyz.reshape(batch_size, xyz.shape[1], -1, 3)
        # high -> 原始 low -> 高度偏移 -> high。
        low = xyz @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)
        xyz = (low - delta - translation.unsqueeze(-2)) @ rotation
        xyz = xyz @ matrices[:, None].transpose(-1, -2)
        if cfg_task.get('coordinate', 'high') == 'low':
            # 使用原始外参，保留角度与高度扰动。
            xyz = xyz @ rotation.transpose(-1, -2) + translation.unsqueeze(-2)
        return xyz.reshape(original_shape).masked_fill(~mask, 0.)

    points = cloud['padded'].clone()
    points[..., :3] = transform(points[..., :3], cloud['mask'][..., None])
    pose = transform(target['padded'], target['mask'][..., None, None])
    bbox = get_gt_boxes(pose, target['mask'], threshold=0.3).masked_fill(~target['mask'][..., None], 0.)
    return {**samples, cfg_task['input']: {**cloud, 'padded': points},
            cfg_task['output']: {**target, 'padded': pose, 'bbox': bbox}}


def resample_cropped_pointcloud(points, mask, max_points=200, random=True):
    """固定点数；空帧保留零输入，不借用其他帧。"""
    output = points.new_zeros(*points.shape[:-2], max_points, points.shape[-1])
    output_mask = mask.new_zeros(*mask.shape[:-1], max_points)
    for instance_idx in range(points.shape[0]):
        for time_idx in range(points.shape[1]):
            valid = points[instance_idx, time_idx, mask[instance_idx, time_idx]]
            count = len(valid)
            if not count:
                continue
            if random:
                if count >= max_points:
                    indices = torch.randperm(count, device=points.device)[:max_points]
                else:
                    indices = torch.cat((torch.arange(count, device=points.device),
                                         torch.randint(count, (max_points-count,), device=points.device)))
                    indices = indices[torch.randperm(max_points, device=points.device)]
            elif count >= max_points:
                indices = torch.linspace(0, count-1, max_points, device=points.device).long()
            else:
                indices = torch.arange(max_points, device=points.device) % count
            output[instance_idx, time_idx] = valid[indices]
            output_mask[instance_idx, time_idx] = True
    return output, output_mask


@torch.no_grad()
def jitter_bbox_mask(xyz, bounds, valid_mask, original_mask, config, tracking_mask=None):
    """每人每帧独立选择、采样和重试框扰动，不达标的帧保留原框。"""
    probability = config.get('probability', 0.7)
    if probability == 0:
        return original_mask
    counts = original_mask.sum(-1)
    eligible = counts >= 10
    if not eligible.any():
        return original_mask
    pending = eligible & (torch.rand(eligible.shape, device=xyz.device) < probability)
    result = original_mask.clone()
    if tracking_mask is not None:
        if tracking_mask.shape != original_mask.shape or tracking_mask.dtype != torch.bool:
            raise ValueError('tracking_mask 必须是与 original_mask 同形的布尔张量')
        tracking_mask = tracking_mask & valid_mask
        use_tracking = pending & tracking_mask.any(-1)
        use_tracking &= torch.rand(eligible.shape, device=xyz.device) < config.get('tracking_probability', 0.5)
        intersection = (tracking_mask & original_mask).sum(-1)
        union = (tracking_mask | original_mask).sum(-1)
        accepted = (use_tracking & (tracking_mask.sum(-1) >= 10) &
                    (intersection >= config.get('min_point_iou', 0.7) * union))
        result[accepted] = tracking_mask[accepted]
        # 跟踪框是最终候选，不叠加随机扰动；不达标时保留该帧 GT 框。
        pending &= ~use_tracking
    translation_max = xyz.new_tensor(config.get('translation_max_m', [0.1] * 3))
    rotation_max = xyz.new_tensor(config.get('rotation_max_deg', [3.] * 3))
    scale_min, scale_max = config.get('scale_range', [0.9, 1.1])
    for _ in range(config.get('max_attempts', 4)):
        batch, person, frame = pending.nonzero(as_tuple=True)
        if not len(batch):
            break
        values = torch.rand(len(batch), 9, device=xyz.device, dtype=xyz.dtype)
        delta = (2 * values[:, :3] - 1) * translation_max
        scale = scale_min + values[:, 3:6] * (scale_max - scale_min)
        angles = torch.deg2rad((2 * values[:, 6:] - 1) * rotation_max)
        sr, sp, sy = angles.sin().unbind(-1)
        cr, cp, cy = angles.cos().unbind(-1)
        rotation = torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                                sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                                -sp, cp * sr, cp * cr), dim=-1).reshape(-1, 3, 3)
        box = bounds[batch, person, frame]
        center = (box[..., :3] + box[..., 3:]) / 2 + delta
        half_size = (box[..., 3:] - box[..., :3]) / 2 * scale
        # 仅用框局部坐标判断归属；输入点和监督标签不做框变换。
        local = (xyz[batch, 0, frame] - center[:, None]) @ rotation
        candidate = (local.abs() <= half_size[:, None]).all(-1) & valid_mask[batch, person, frame]
        original = original_mask[batch, person, frame]
        intersection = (candidate & original).sum(-1)
        union = (candidate | original).sum(-1)
        accepted = ((intersection >= config.get('min_point_iou', 0.7) * union) &
                    (candidate.sum(-1) >= 10))
        result[batch[accepted], person[accepted], frame[accepted]] = candidate[accepted]
        pending[batch[accepted], person[accepted], frame[accepted]] = False
    return result


def get_autocast_dtype(precision):
    precision = str(precision).upper()
    try:
        return {
            'FP32': None,
            'FP16': torch.float16,
            'BF16': torch.bfloat16,
        }[precision]
    except KeyError as error:
        raise ValueError(
            f"precision 必须为 FP32、FP16 或 BF16，当前为: {precision}"
        ) from error

