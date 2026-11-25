"""Independent segmented radar train/validation entry; legacy main is untouched."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Subset

from data2datasets.segmented_dataset import SegmentedHPE_Dataset
from run.utils.segmented_pipeline import SegmentedCollator, prepare_segmented_batch, prepare_segmented_bin_batch
from run.utils.load_config import load_config
from run.utils.build_model import build_model
from metrics.pose import get_mpjpe, get_bone_length
from run.utils.model_init import model_init
from run.utils.set_seed import set_seed
from run.utils.get_cosine_schedule_with_warmup import get_cosine_schedule_with_warmup
from run.utils.process_one_epoch import get_autocast_dtype
from utils.skeleton import get_pose_layout
from preprocess.dpk_input import DPKCollator
from preprocess.radarprocess import Radar_Config
from run.utils.process_one_epoch import validate_coordinate_frame, validate_center_xy_in_low


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default=str(ROOT / 'configs/pc.yaml'))
    p.add_argument('--stage', choices=['train', 'val'])
    p.add_argument('--checkpoint')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--model-source', help='saved model .py; defaults to checkpoint experiment snapshot if present')
    p.add_argument('--model-config', help='architecture yaml associated with model-source')
    p.add_argument('--pose-format', choices=['coco', 'mocap'])
    p.add_argument('--device', default=None, help='cpu or cuda:N')
    p.add_argument('--groups', nargs='+', help='explicit diagnostic groups; overrides split selection')
    p.add_argument('--batch-size', type=int)
    p.add_argument('--workers', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--train-steps', type=int, help='cap batches per epoch for training smoke tests')
    p.add_argument('--max-windows-per-group', type=int, help='evenly spaced diagnostic subset; default all')
    p.add_argument('--output', help='new training checkpoint directory')
    p.add_argument('--no-save', action='store_true', help='in-memory training smoke test; do not save weights')
    p.add_argument('--quiet-events', action='store_true')
    p.add_argument('--include-prone', action='store_true', help='explicit diagnostic override')
    p.add_argument('--precision', choices=['FP32', 'FP16', 'BF16'])
    return p.parse_args()


def load_model(cfg, args, device):
    checkpoint_path = args.checkpoint or (cfg['model'].get('init_checkpoint') if args.stage == 'train'
                                         else cfg['task']['val'].get('checkpoint_path'))
    if args.resume and not checkpoint_path:
        checkpoint_path = cfg['task']['train'].get('resume', {}).get('checkpoint_path')
    if args.stage == 'val' and not checkpoint_path:
        raise ValueError('validation requires a checkpoint')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False) if checkpoint_path else None
    source = Path(args.model_source) if args.model_source else None
    architecture = None
    if source is None and checkpoint_path:
        candidate = Path(checkpoint_path).resolve().parents[1] / 'config' / (cfg['model']['name'] + '.py')
        if candidate.is_file():
            source = candidate
    if source is None and checkpoint is not None and checkpoint.get('segmented_model_source'):
        source = Path(checkpoint['segmented_model_source'])
    if args.model_config:
        architecture = load_config(args.model_config)
    elif source is not None:
        architecture = load_config(source.with_name('model_config.yaml'))
    if checkpoint is not None and checkpoint.get('segmented_model_config') and not args.model_config:
        architecture = checkpoint['segmented_model_config']
    if architecture is None:
        architecture = load_config(ROOT / 'models' / cfg['model']['name'] / 'model_config.yaml')
        architecture.update(cfg['model'].get('options', {}))
        architecture['num_joints'] = len(get_pose_layout(cfg['task']['pose_format'])['names'])
    if cfg['task']['input'] == 'radar_high_bin':
        if 'xyz_limits' in architecture and architecture['xyz_limits'] != cfg['data']['xyz_limits']:
            raise ValueError('model and data xyz_limits must agree')
        if cfg['model']['name'] == 'RPM2':
            if architecture.get('time_window') != cfg['data']['T'] or architecture.get('map_size') != cfg['data']['map_size']:
                raise ValueError('RPM2 time_window/map_size must match data.T/map_size')
    if cfg['model']['name'] == 'ResNet3D':
        channels = radar_from_config(cfg).num_chirp + (6 if cfg['data'].get('include_kxyz') else 0)
        if architecture.get('inchannels') != channels:
            raise ValueError(f'ResNet3D requires inchannels={channels}')
    expected = len(get_pose_layout(cfg['task']['pose_format'])['names'])
    if architecture.get('num_joints', expected) != expected:
        raise ValueError('checkpoint architecture and pose format differ; select the matching --pose-format')
    if source is not None:
        spec = importlib.util.spec_from_file_location('segmented_saved_model', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = getattr(module, cfg['model']['name'])(**architecture)
    else:
        model = build_model(cfg['model']['name'], **architecture)
    if checkpoint is not None:
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    else:
        model_init(model)
    model.to(device)
    return model, checkpoint, dict(checkpoint=checkpoint_path, model_source=str(source) if source else None,
                                   architecture=architecture)


def radar_from_config(cfg):
    radar = Radar_Config()
    for key, value in cfg.get('radar', {}).items():
        if key not in Radar_Config.__dataclass_fields__:
            raise ValueError(f'unknown Radar_Config field: {key}')
        setattr(radar, key, value)
    radar.__post_init__()
    return radar


def validate_data_config(cfg):
    data, task = cfg['data'], cfg['task']
    source = data.get('pointcloud_source', 'files')
    raw = task['input'] == 'radar_high_bin'
    if source not in ('files', 'fftgen', 'skyrelay'):
        raise ValueError('pointcloud_source must be files / fftgen / skyrelay')
    if task['input'] not in ('radar_high_pc', 'radar_high_bin') or task['output'] != 'gt_for_high':
        raise ValueError('segmented entry requires high radar input / gt_for_high')
    if data.get('enable_action') or any(v for k, v in data.get('sensor_config', {}).items()
                                      if k not in ('radar_high_pc', 'radar_high_bin', 'gt')):
        raise ValueError('action and multi-sensor input are not supported')
    expected_base = 'radar_high_bin' if raw or source in ('skyrelay', 'fftgen') else 'radar_high_pc'
    if data.get('base_source', expected_base) != expected_base:
        raise ValueError(f'{source}/{task["input"]} requires base_source={expected_base}')
    data['base_source'] = expected_base
    backend = data.get('bin_backend', 'legacy')
    if backend not in ('legacy', 'range_angle'):
        raise ValueError('bin_backend must be legacy or range_angle')
    angle = cfg.get('radar', {}).get('angle_method', 'bartlett')
    if angle not in ('bartlett', 'mvdr', 'music'):
        raise ValueError('angle_method must be bartlett / mvdr / music')
    if raw:
        if source != 'files' or cfg['model']['name'] not in ('ResNet3D', 'RPM2', 'HRRadarPose'):
            raise ValueError('raw BIN requires files and ResNet3D / RPM2 / HRRadarPose')
        if backend == 'range_angle' and cfg['model']['name'] != 'RPM2':
            raise ValueError('range_angle backend produces RPM2 maps only')
        if backend == 'legacy' and angle != 'bartlett':
            raise ValueError('legacy training spectra use fixed DBF; select RPM2 / bin_backend=range_angle for MVDR/MUSIC')
        if task.get('coordinate', 'high') != 'high' or task.get('center_on_pointcloud') or task.get('center_xy_in_low'):
            raise ValueError('BIN spectra require high coordinates without point-cloud centering')
        if data.get('include_kxyz') and (cfg['model']['name'] != 'ResNet3D' or data.get('acc_frame', 0)):
            raise ValueError('KXYZ requires ResNet3D and acc_frame=0')
        if cfg['model']['name'] == 'HRRadarPose':
            for stage in ('train', 'val'):
                weights = task.get(stage, {}).get('metrics', {})
                if not any(weights.get(k, 0) > 0 for k in ('hrradarpose_body_center', 'hrradarpose_keypoint_offset')):
                    raise ValueError('HRRadarPose requires its heatmap/offset losses in train and val; it does not decode pose')
        if data.get('acc_frame', 0):
            raise ValueError('raw BIN spectra require acc_frame=0; point accumulation applies to PC branches only')
    elif data.get('include_kxyz') or backend != 'legacy':
        raise ValueError('KXYZ / bin_backend applies only to raw BIN')
    validate_coordinate_frame(task, data)
    validate_center_xy_in_low(task, data)


def build_dataset(cfg, args, mode):
    d = cfg['data']
    ds = SegmentedHPE_Dataset(
        root_path=d['root_path'], packed_data_root=d.get('packed_data_root'), mode=mode,
        base_source=d.get('base_source', 'radar_high_pc'), radar_config=radar_from_config(cfg),
        pointcloud_source=d.get('pointcloud_source', 'files'), include_kxyz=d.get('include_kxyz', False),
        skyrelay_options=d.get('skyrelay_options'),
        groups=args.groups, T=d['T'], acc_frame=d.get('acc_frame', 0),
        window_stride=d.get('window_stride', 1),
        match_threshold=d.get('association_mpjpe', .15),
        ambiguity_margin=d.get('association_ambiguity_margin', .02),
        crop_pointcloud=False, include_prone=d.get('include_prone', True),
        train_groups=d.get('train_groups'), log_fn=None if args.quiet_events else print)
    if not len(ds):
        raise ValueError(f'{mode}: no usable single-track windows')
    return ds


def select_windows(ds, limit=None, sparse_stride=1):
    groups = defaultdict(list)
    for i, (ti, start) in enumerate(ds.samples):
        if start % sparse_stride == 0:
            groups[ds.tracks[ti].group].append(i)
    indices = []
    for values in groups.values():
        if limit is not None and len(values) > limit:
            values = [values[j] for j in np.linspace(0, len(values)-1, limit, dtype=int)]
        indices.extend(values)
    return Subset(ds, indices)


def make_loader(ds, cfg, args, stage, epoch=0):
    d, task = cfg['data'], cfg['task']
    dense = task['train'].get('dense_window_start_epoch')
    sparse = max(1, ds.T // 2) if stage == 'train' and dense and epoch + 1 < dense else 1
    selected = select_windows(ds, args.max_windows_per_group, sparse)
    batch_size = args.batch_size or (task['val'].get('batch_size', task['batch_size'])
                                     if stage == 'val' else task['batch_size'])
    workers = args.workers if args.workers is not None else d['num_workers']
    jitter = d.get('augmentation', {}).get('bbox_jitter', {})
    cache = (jitter.get('tracking_cache_dir') if jitter.get(f'enabled_{stage}', False)
             and d.get('pointcloud_source', 'files') == 'files' and cfg['task']['input'] == 'radar_high_pc' else None)
    steps = task['train'].get('steps_per_epoch') if stage == 'train' else None
    sampler = RandomSampler(selected, replacement=True, num_samples=steps * batch_size) if steps else None
    options = dict(batch_size=batch_size, num_workers=workers,
                   collate_fn=DPKCollator(cache) if task['input'] == 'radar_high_bin' else SegmentedCollator(cache), pin_memory=str(args.device).startswith('cuda'),
                   shuffle=stage == 'train' and sampler is None and task['train'].get('shuffle', True), sampler=sampler)
    if workers:
        options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(selected, **options)


def run_epoch(model, loader, cfg, device, stage, optimizer=None, scaler=None, max_steps=None):
    model.train(stage == 'train')
    task, data = cfg['task'], cfg['data']
    losses = {'Positive_MPJPE': get_mpjpe, 'Bone_Length': get_bone_length}
    weights = task[stage]['metrics']
    if not weights or not weights.keys() <= losses.keys():
        raise ValueError(f'Expected one or both of {list(losses)} in metrics')
    dtype = get_autocast_dtype(task['precision'])
    radar = radar_from_config(cfg) if task['input'] == 'radar_high_bin' else None
    frame_errors, diagnostics = defaultdict(lambda: [0., 0]), Counter()
    group_windows = Counter()
    errors, loss_sum, windows, batches = [], 0., 0, 0
    for step, samples in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        if radar is None:
            model_input, gt, center, info = prepare_segmented_batch(samples, task, data, device, stage)
        else:
            model_input, gt, center, info = prepare_segmented_bin_batch(samples, cfg, device, model, radar)
        diagnostics.update({k: v for k, v in info.items() if k != 'current_min'})
        if 'current_min' in info:
            diagnostics['current_min'] = min(diagnostics.get('current_min', info['current_min']), info['current_min'])
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(stage == 'train'):
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                prediction = model(model_input)
            if 'pose' in prediction and prediction['pose'].shape != gt['padded'].shape:
                raise ValueError(f'single-person model output mismatch: {prediction["pose"].shape} vs {gt["padded"].shape}')
            if any(not torch.isfinite(v).all() for v in prediction.values() if isinstance(v, torch.Tensor)):
                raise FloatingPointError('nonfinite predictions')
            mask = gt['mask'].bool()
            predicted = prediction['pose'].masked_fill(~mask[..., None, None], 0)
            target = gt['padded'].masked_fill(~mask[..., None, None], 0)
            loss = sum(weight * losses[name](predicted, target, task['pose_format'])[mask].sum()
                       for name, weight in weights.items()) / mask.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            if optimizer is not None:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('nonfinite gradients')
                if scaler is not None:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
        if 'pose' in prediction:
            err = torch.linalg.vector_norm(prediction['pose'].detach().float() - gt['padded'], dim=-1).mean(-1)[..., 0].cpu().numpy()
            errors.extend(err.ravel().tolist())
            for b, meta in enumerate(samples['metadata']):
                group_windows[meta['group_id']] += 1
                for t, frame in enumerate(meta['frame_indices']):
                    key = (meta['group_id'], meta['scene_id'], meta['track_id'], int(frame))
                    item = frame_errors[key]
                    item[0] += float(err[b, t]); item[1] += 1
        size = len(samples['metadata'])
        windows += size; batches += 1; loss_sum += float(loss.detach()) * size
        if batches == 1 or batches % 20 == 0:
            value = f'MPJPE={np.mean(errors)*100:.3f} cm' if errors else f'loss={loss_sum/windows:.6f} (no decoded pose)'
            print(f'{stage} batches={batches}/{len(loader)} windows={windows} {value}', flush=True)
    if not windows:
        raise ValueError('epoch has no evaluated windows')
    per_group = defaultdict(list)
    for key, (total, count) in frame_errors.items():
        per_group[key[0]].append(total / count)
    unique = np.array([total / count for total, count in frame_errors.values()])
    return dict(stage=stage, windows=windows, batches=batches, loss=loss_sum/windows,
                window_mpjpe_cm=float((np.mean(errors)*100 if errors else float("nan"))),
                unique_person_frames=len(unique), unique_mpjpe_cm=float(unique.mean()*100 if len(unique) else float('nan')),
                unique_p95_cm=float(np.quantile(unique, .95)*100 if len(unique) else float('nan')), augmentation=dict(diagnostics),
                groups={g: dict(windows=group_windows[g], person_frames=len(v), mpjpe_cm=float(np.mean(v)*100),
                                p95_cm=float(np.quantile(v, .95)*100)) for g, v in per_group.items()})


def main():
    args = parse_args()
    cfg = load_config(args.config)
    args.stage = args.stage or cfg['task']['stage']
    if args.stage not in ('train', 'val'):
        raise ValueError('stage must be train or val')
    args.resume = args.resume or (args.stage == 'train' and cfg['task']['train'].get('resume', {}).get('enabled', False))
    cfg['task']['stage'] = args.stage
    if args.pose_format:
        cfg['task']['pose_format'] = args.pose_format
    cfg['task'].setdefault('pose_format', 'coco')
    if args.precision:
        cfg['task']['precision'] = args.precision
    if args.include_prone:
        cfg['data']['include_prone'] = True
    for name in ('batch_size', 'epochs', 'train_steps', 'max_windows_per_group'):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if args.workers is not None and args.workers < 0:
        raise ValueError('workers must be nonnegative')
    d, task = cfg['data'], cfg['task']
    validate_data_config(cfg)
    dense = task['train'].get('dense_window_start_epoch')
    if dense is not None and (type(dense) is not int or dense < 1 or d.get('window_stride', 1) != 1):
        raise ValueError('dense_window_start_epoch requires a positive epoch and window_stride=1')
    args.device = args.device or f'cuda:{task.get("device", 0)}'
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; run in a GPU-enabled environment')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    set_seed(task['seed'])
    torch.set_num_threads(2)
    model, checkpoint, model_info = load_model(cfg, args, device)
    datasets = {'val': build_dataset(cfg, args, 'val')}
    val_loader = make_loader(datasets['val'], cfg, args, 'val')
    results = []
    if args.stage == 'val':
        results.append(run_epoch(model, val_loader, cfg, device, 'val'))
    else:
        datasets['train'] = build_dataset(cfg, args, 'train')
        optimizer = torch.optim.AdamW(
            params=model.parameters(), lr=task['train']['init_lr'], betas=(0.9, 0.999))
        epochs = args.epochs or task['train']['epoch']
        scheduler = get_cosine_schedule_with_warmup(optimizer, epochs,
                    min(task['train'].get('warmup_epoch', 0), max(0, epochs-1)))
        scaler = torch.amp.GradScaler('cuda') if task['precision'] == 'FP16' and device.type == 'cuda' else None
        start, best = 0, float('inf')
        if args.resume:
            if checkpoint is None or 'optimizer_state_dict' not in checkpoint:
                raise ValueError('--resume requires a training checkpoint')
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if scaler is not None and 'scaler_state_dict' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            start, best = checkpoint['epoch'] + 1, checkpoint['best_metric']
        if start >= epochs:
            raise ValueError(f'no training epochs left: start={start}, total epochs={epochs}')
        output = Path(args.output) if args.output else ROOT / 'outputs' / datetime.now().strftime('%Y%m%d_%H%M%S')
        if not args.no_save:
            output.mkdir(parents=True, exist_ok=False)
        for epoch in range(start, epochs):
            loader = make_loader(datasets['train'], cfg, args, 'train', epoch)
            results.append(run_epoch(model, loader, cfg, device, 'train', optimizer, scaler, args.train_steps))
            val = run_epoch(model, val_loader, cfg, device, 'val')
            results.append(val)
            scheduler.step()
            improved = val['loss'] < best
            best = min(best, val['loss'])
            if not args.no_save:
                state = dict(epoch=epoch, model_state_dict=model.state_dict(),
                             optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                             best_metric=best, segmented_config=cfg,
                             segmented_model_source=model_info['model_source'], segmented_model_config=model_info['architecture'])
                if scaler is not None:
                    state['scaler_state_dict'] = scaler.state_dict()
                torch.save(state, output / 'last.pth')
                if improved:
                    torch.save(state, output / 'best.pth')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
