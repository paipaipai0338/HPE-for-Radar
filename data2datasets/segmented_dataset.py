"""Single-person point-cloud and FFT training windows from aligned radar and pose frames."""
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import errno
import io
import json
import os
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment
from torch.utils.data import Dataset

from data2datasets.alignment_cache import _frame_index, load_or_build_alignment, reuse_bin_alignment
from data2datasets.load_json import get_meta_info
from preprocess.actionprocess import classify_actions, LIE
from preprocess.radarprocess import Radar_Config, bin_buffer_to_cube_range_fft, get_bin_data, get_pc_data


@dataclass(frozen=True)
class PackedFrame:
    pack_path: str
    frame_name: str
    timestamp_ns: int
    offset: int
    length: int


BONE_EDGES = np.array([(5, 7), (7, 9), (6, 8), (8, 10),
                       (11, 13), (13, 15), (12, 14), (14, 16),
                       (5, 6), (11, 12), (5, 11), (6, 12)])


@dataclass
class GeneratedCloud:
    frame_name: str
    points: np.ndarray


@dataclass
class Observation:
    frameidx: int
    aligned_idx: int
    timestamp_ns: int
    gtidx: int
    slot: int
    pose: np.ndarray  # original GT coordinates, before any slot compaction
    high_pose: np.ndarray
    pc_ref: object
    base_ref: object
    crop_count: int
    gt_ref: object = None
    finite_people: int = 0
    prone: bool = False
    radar_position: int = 0


@dataclass
class Track:
    group: str
    scene_id: int
    track_id: int
    observations: list = field(default_factory=list)


def associate(previous, current, threshold=0.15, ambiguity_margin=0.02):
    """Gate BEFORE assignment; ambiguous rows AND columns cannot continue tracks.

    The margin is provisional and explicit: two in-gate candidates whose costs
    differ by less than this margin are not sufficient evidence of identity.
    """
    n, m = len(previous), len(current)
    if not n or not m:
        return [], set(), set()
    cost = np.linalg.norm(previous[:, None] - current[None], axis=-1).mean(-1)
    allowed = cost <= threshold
    ambiguous_rows, ambiguous_cols = set(), set()
    if ambiguity_margin > 0:
        for axis, destination in ((1, ambiguous_rows), (0, ambiguous_cols)):
            matrix = cost if axis == 1 else cost.T
            for i, row in enumerate(matrix):
                candidates = np.sort(row[row <= threshold])
                if len(candidates) > 1 and candidates[1] - candidates[0] < ambiguity_margin:
                    destination.add(i)
        # Suppress the complete ambiguous neighborhood, not just the losing row.
        rows = set(ambiguous_rows)
        cols = set(ambiguous_cols)
        for i in rows:
            ambiguous_cols.update(np.flatnonzero(allowed[i]).tolist())
        for j in cols:
            ambiguous_rows.update(np.flatnonzero(allowed[:, j]).tolist())
        if ambiguous_rows:
            allowed[list(ambiguous_rows)] = False
        if ambiguous_cols:
            allowed[:, list(ambiguous_cols)] = False
    penalty = (min(n, m) + 1) * (threshold + 1)
    augmented = np.full((n, m + n), penalty)
    augmented[:, :m] = np.where(allowed, cost, penalty * 10)
    rows, cols = linear_sum_assignment(augmented)
    pairs = [(int(i), int(j)) for i, j in zip(rows, cols) if j < m and allowed[i, j]]
    return pairs, ambiguous_rows, ambiguous_cols


class SegmentedHPE_Dataset(Dataset):
    """GT-assisted single-person samples, independent of run/main.py.

    groups: optional iterable of 'YYYYMMDD/group_xxx'; otherwise the existing
    train/val manifest is used. Explicit groups permit offline dataset audits.
    BIN mode validates radar independently of point clouds.
    All indexing results and events stay in memory; log_fn defaults to print.
    """

    FILE_READ_MAX_ATTEMPTS = 5
    FILE_READ_RETRY_BASE_DELAY_SEC = 0.03
    MIN_RADAR_POINTS_PER_FRAME = 5
    DEFAULT_BAD_BIN_FRAMES_PATH = Path(__file__).with_name(
        'bad_bin_frames.json'
    )

    def __init__(self, root_path='/mnt/huawei', *, packed_data_root=None,
                 groups=None, mode='train', base_source='radar_high_pc',
                 T=16, acc_frame=3, window_stride=1, match_threshold=0.15,
                 ambiguity_margin=0.02, min_crop_points=10, bbox_margin=0.3,
                 radar_config=None, log_fn=print, crop_pointcloud=True,
                 include_prone=True, train_groups=None, pointcloud_source="files",
                 include_kxyz=False, skyrelay_options=None):
        if mode not in ('train', 'val'):
            raise ValueError('mode must be train or val')
        if base_source not in ('radar_high_pc', 'radar_high_bin'):
            raise ValueError('only high PC/BIN base sources are supported')
        for name, value, minimum in [('T', T, 1), ('acc_frame', acc_frame, 0),
                                     ('window_stride', window_stride, 1),
                                     ('min_crop_points', min_crop_points, 1)]:
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        for name, value in [('match_threshold', match_threshold),
                            ('ambiguity_margin', ambiguity_margin), ('bbox_margin', bbox_margin)]:
            if not np.isfinite(value) or value < 0 or (name == 'match_threshold' and value == 0):
                raise ValueError(f'invalid {name}')
        if base_source == 'radar_high_bin' and radar_config is None:
            raise ValueError('BIN base requires radar_config')
        self.root_path = Path(root_path)
        self.packed_data_root = None if packed_data_root is None else Path(packed_data_root)
        self.mode, self.base_source = mode, base_source
        self.T, self.acc_frame, self.window_stride = T, acc_frame, window_stride
        self.match_threshold, self.ambiguity_margin = match_threshold, ambiguity_margin
        self.min_crop_points, self.bbox_margin = min_crop_points, bbox_margin
        self.radar_config, self.log_fn = radar_config, log_fn
        if type(crop_pointcloud) is not bool or type(include_prone) is not bool:
            raise TypeError('crop_pointcloud/include_prone must be bool')
        self.crop_pointcloud, self.include_prone = crop_pointcloud, include_prone
        if pointcloud_source not in ('files', 'fftgen', 'skyrelay'):
            raise ValueError('pointcloud_source must be files, fftgen or skyrelay')
        if pointcloud_source == 'fftgen' and base_source != 'radar_high_bin':
            raise ValueError('fftgen requires radar_high_bin base and BIN→GT cache')
        if pointcloud_source == 'skyrelay' and base_source != 'radar_high_bin':
            raise ValueError('skyrelay requires radar_high_bin base')
        if type(include_kxyz) is not bool:
            raise TypeError('include_kxyz must be bool')
        if include_kxyz and (base_source != 'radar_high_bin' or pointcloud_source != 'files' or acc_frame):
            raise ValueError('KXYZ requires files / BIN base / acc_frame=0')
        self.pointcloud_source = pointcloud_source
        self.include_kxyz = include_kxyz
        self.signal_history = 0
        self.skyrelay_options = skyrelay_options or {}
        if pointcloud_source == 'skyrelay' or include_kxyz:
            from preprocess.radarpreprocess_skyrelay import MAX_FRAME_NUM
            self.signal_history = MAX_FRAME_NUM - 1
        if pointcloud_source == 'skyrelay':
            self._new_sky_state()  # Validate options before scanning data.
        self.has_pointcloud = base_source == 'radar_high_pc' or pointcloud_source in ('fftgen', 'skyrelay')
        if not self.has_pointcloud and acc_frame:
            raise ValueError('raw BIN requires acc_frame=0')
        self.sensor_config = {base_source: True, 'gt': True}
        if pointcloud_source == 'fftgen':
            self.sensor_config['radar_high_pc'] = True
        self.suffix_map = {'radar_high_pc': '.npy', 'gt': '.pkl', 'radar_high_bin': '.bin'}
        self.calib_cache, self.packed_bin_cache = {}, {}
        self.decoded_bin_cache = OrderedDict()
        self.packed_bin_cache_pid = os.getpid()
        self.bad_files, self.bin_valid_cache = set(), {}
        self.bad_bin_frames = self._load_bad_frames(self.DEFAULT_BAD_BIN_FRAMES_PATH, {'numeric', 'length'})
        self.events, self.scenes, self.tracks, self.samples = [], [], [], []
        self.group_info = {}
        if groups is None:
            meta = get_meta_info(mode=mode, train_groups=train_groups)
            groups = [f"{entry['date']}/{g}" for entries in meta.values()
                      for entry in entries for g in entry['valid_group']]
        if isinstance(groups, str):
            raise TypeError('groups must be an iterable, not a single string')
        groups = list(groups)
        if len(groups) != len(set(groups)):
            raise ValueError('duplicate groups')
        for group in groups:
            parts = group.split('/')
            if (len(parts) != 2 or len(parts[0]) != 8 or not parts[0].isdigit()
                    or not parts[1].startswith('group_') or '..' in parts[1]):
                raise ValueError(f'invalid group: {group}')
            try:
                self._index_group(group)
            finally:
                self.packed_bin_cache.clear()
                self.decoded_bin_cache.clear()
        required = T + acc_frame
        for ti, track in enumerate(self.tracks):
            length = len(track.observations)
            if length < required:
                last = track.observations[-1]
                self._event(track.group, last.frameidx, 'short_track', slot=last.slot,
                            scene_id=track.scene_id, track_id=track.track_id,
                            start_frameidx=track.observations[0].frameidx,
                            length=length, required=required)
            for start in range(0, length - required + 1, window_stride):
                window = track.observations[start:start + required]
                if window[0].radar_position < self.signal_history:
                    self._event(track.group, window[0].frameidx, "signal_history_short",
                                track_id=track.track_id, available=window[0].radar_position, required=self.signal_history)
                    continue
                if not include_prone and any(o.prone for o in window):
                    self._event(track.group, window[-1].frameidx, 'prone_window',
                                slot=window[-1].slot, scene_id=track.scene_id,
                                track_id=track.track_id, start_frameidx=window[0].frameidx)
                    continue
                self.samples.append((ti, start))
        if self.log_fn:
            self.log_fn(f'SegmentedHPE: groups={len(groups)} scenes={len(self.scenes)} '
                        f'tracks={len(self.tracks)} samples={len(self.samples)} '
                        f'events={dict(Counter(e["reason"] for e in self.events))}')

    def _event(self, group, frameidx, reason, *, slot=-1, **details):
        event = dict(group=group, frameidx=int(frameidx),
                     totalframe=self.group_info[group]['totalframe'],
                     source=self.base_source, slot=int(slot), reason=reason, **details)
        self.events.append(event)
        if self.log_fn:
            self.log_fn(f'{group} {self.base_source} frameidx={frameidx}/{event["totalframe"]} '
                        f'slot={slot} {reason} {details}')

    @staticmethod
    def _name(ref):
        return ref.frame_name if isinstance(ref, (PackedFrame, GeneratedCloud)) else Path(ref).name

    def _read(self, ref, *, gt=False):
        if isinstance(ref, PackedFrame):
            return self._load_packed_frame(ref, raw_gt=gt)
        if gt:
            with open(ref, 'rb') as file:
                return pickle.load(file)
        return np.load(ref, allow_pickle=False)

    def _read_pc(self, ref):
        points = np.asarray(ref.points if isinstance(ref, GeneratedCloud) else self._read(ref))
        if (points.ndim != 2 or points.shape[1] < 3 or points.dtype.kind not in 'fiu'
                or not np.isfinite(points).all()):
            raise ValueError(f'invalid point cloud shape/dtype/values: {points.shape}')
        return points

    def _read_bin(self, ref):
        cube = (self._load_packed_frame(ref) if isinstance(ref, PackedFrame)
                else get_bin_data(ref, self.radar_config))
        expected = (self.radar_config.num_samp // 2, self.radar_config.num_chirp,
                    self.radar_config.Tx * self.radar_config.Rx)
        if not isinstance(cube, np.ndarray) or cube.shape != expected or not np.iscomplexobj(cube) or not np.isfinite(cube).all():
            raise ValueError(f'invalid decoded BIN: {self._name(ref)}')
        return cube

    def _new_sky_state(self):
        from preprocess.radarpreprocess_skyrelay import AlgCfg, StructParam, StatsInfo
        param = StructParam()
        for key, value in self.skyrelay_options.get('flash', {}).items():
            if not hasattr(param, key):
                raise ValueError(f'unknown Sky flash option: {key}')
            setattr(param, key, value)
        config = AlgCfg(param)
        for key, value in self.skyrelay_options.get('algorithm', {}).items():
            if not hasattr(config, key):
                raise ValueError(f'unknown Sky algorithm option: {key}')
            setattr(config, key, value)
        if config.frameGap != 1:
            raise ValueError('segmented Sky requires frameGap=1 for bounded six-frame history')
        if set(self.skyrelay_options) - {'flash', 'algorithm'}:
            raise ValueError('skyrelay_options supports flash and algorithm only')
        return config, StatsInfo(), param

    def _sky_cloud(self, ref, sky):
        from preprocess.radarpreprocess_skyrelay import range_cube_to_point_cloud
        from preprocess.radarprocess import get_radar_res
        range_res, velocity_res, *_ = get_radar_res(self.radar_config)
        return range_cube_to_point_cloud(self._read_bin(ref), alg_cfg=sky[0], stats_info=sky[1],
                                         flash_param=sky[2], range_resolution=range_res,
                                         velocity_resolution=velocity_res)

    def _alignment(self, directory, paths):
        config = dict(algorithm_version='global_dp_v1', base_source=self.base_source,
                      max_delta_sec=0.1, one_to_one=True, time_offsets_sec={},
                      enabled_sensors={s: self.suffix_map[s] for s in sorted(paths)})
        if self.pointcloud_source == 'fftgen':
            aligned = reuse_bin_alignment(
                directory, {k: paths[k] for k in ('radar_high_pc', 'gt')},
                {**config, 'base_source': 'radar_high_pc', 'enabled_sensors': {'gt': '.pkl', 'radar_high_pc': '.npy'}}, PackedFrame,
                bin_dir=self._sensor_path(directory, 'dpct高位机/Bin', 'frames.binpack'),
                allow_constant_offset=True, include_bin=True)
            if aligned is None:
                raise ValueError(f'{directory}: FFTGen requires valid BIN→GT cache and full timelines with a constant offset')
            return aligned
        aligned = load_or_build_alignment(directory, paths, config, None,
                                          PackedFrame, cache_only=True)
        if aligned is None:
            aligned = self._align_multi_sensor_files(
                paths, base_source=self.base_source, max_delta_sec=0.1,
                one_to_one=True, time_offsets_sec={})
        return aligned

    def _index_group(self, group):
        self.group_info[group] = dict(totalframe=0, aligned=0, status='indexing')
        directory = self.root_path / group.split('/')[0] / 'data_collection' / group.split('/')[1]
        try:
            paths = {s: p for s, p in self._build_sensor_paths(directory).items() if p is not None}
            indices = {s: sorted(_frame_index(p, self.suffix_map[s], PackedFrame).values(),
                                 key=self._frame_timestamp_ns) for s, p in paths.items()}
            base = indices[self.base_source]
            self.group_info[group]['totalframe'] = len(base)
            if any(not refs for refs in indices.values()):
                raise ValueError('missing/empty required source')
            calib = self._load_calib_T(group.split('/')[0])
            if any(not np.isfinite(v).all() for transform in calib.values() for v in transform.values()):
                raise ValueError('nonfinite calibration')
        except (OSError, ValueError, KeyError) as exc:
            self.group_info[group]['status'] = 'unavailable'
            self._event(group, -1, 'group_unavailable', error=str(exc))
            return
        # Check the original base before alignment; removed bad frames remain boundaries.
        times = np.array([self._frame_timestamp_ns(r) for r in base], dtype=np.int64)
        raw_segments = np.zeros(len(base), dtype=np.int64)
        valid = np.ones(len(base), dtype=bool)
        clouds = {}
        segment = 0
        for i, ref in enumerate(base):
            if i and not 90_000_000 <= times[i] - times[i - 1] <= 150_000_000:
                segment += 1
                self._event(group, i, 'raw_time_break', prev_frameidx=i - 1,
                            dt_ms=float(times[i] - times[i - 1]) / 1e6)
            try:
                if self.base_source == 'radar_high_pc':
                    clouds[self._name(ref)] = self._read_pc(ref)
                else:
                    if not self._is_valid_radar_bin(self.base_source, ref):
                        raise ValueError('invalid BIN length or known bad BIN')
                    if isinstance(ref, PackedFrame):
                        if len(self._packed_bytes(ref)) != ref.length:
                            raise ValueError('truncated packed BIN')
                    else:
                        with open(ref, 'rb') as file:
                            if not file.read(1):
                                raise ValueError('unreadable BIN')
                    self._read_bin(ref)
                raw_segments[i] = segment
            except (OSError, ValueError, EOFError) as exc:
                valid[i] = False
                raw_segments[i] = -1
                segment += 1
                self._event(group, i, 'base_file_invalid', error=str(exc))
        aligned = self._alignment(directory, paths)
        if not aligned or not aligned.get(self.base_source):
            self.group_info[group]['status'] = 'unaligned'
            self._event(group, -1, 'no_alignment')
            return
        maps = {s: {self._name(r): i for i, r in enumerate(refs)} for s, refs in indices.items()}
        n = len(aligned[self.base_source])
        if any(len(aligned[s]) != n for s in paths):
            raise ValueError(f'{group}: inconsistent aligned lengths')
        ix = np.array([maps[self.base_source][self._name(r)] for r in aligned[self.base_source]])
        if np.any(np.diff(ix) <= 0):
            raise ValueError(f'{group}: alignment is not monotonic and one-to-one')
        self.group_info[group].update(aligned=n, status='ready')
        active, previous_i, scene = [], None, None
        sky = self._new_sky_state() if self.pointcloud_source == "skyrelay" else None

        def end_tracks(frameidx, reason):
            nonlocal active
            for track in active:
                self._event(group, frameidx, 'track_end', scene_id=track.scene_id,
                            track_id=track.track_id, slot=track.observations[-1].slot,
                            prev_frameidx=track.observations[-1].frameidx, cause=reason)
            active = []

        def close_scene(frameidx, reason):
            nonlocal active, scene, sky
            if scene is not None:
                self._event(group, frameidx, 'scene_end', scene_id=scene['scene_id'],
                            prev_frameidx=scene['end_frameidx'], cause=reason)
            end_tracks(frameidx, reason)
            scene = None
            if sky is not None:
                sky[1].reset()

        for a, i in enumerate(ix):
            i = int(i)
            gap = previous_i is not None and i != previous_i + 1
            boundary = previous_i is None or gap or raw_segments[i] != raw_segments[previous_i]
            if gap:
                self._event(group, i, 'aligned_index_gap', aligned_idx=a, aligned_total=n,
                            prev_frameidx=previous_i)
            previous_i = i
            if boundary or not valid[i]:
                close_scene(i, 'base_file_invalid' if not valid[i] else
                            'aligned_index_gap' if gap else 'raw_segment_boundary')
            if not valid[i]:
                continue
            gtref = aligned['gt'][a]
            pcref = aligned.get('radar_high_pc', [None]*n)[a]
            gtidx = maps['gt'][self._name(gtref)]
            details = dict(aligned_idx=a, aligned_total=n, gtidx=gtidx,
                           gt_total=len(indices['gt']))
            delta_ns = self._frame_timestamp_ns(gtref) - int(times[i])
            if abs(delta_ns) > 100_000_000:
                self._event(group, i, 'alignment_time_invalid', delta_ms=delta_ns/1e6, **details)
                close_scene(i, 'alignment_time_invalid')
                continue
            try:
                if sky is not None:
                    points = self._sky_cloud(base[i], sky)
                    pcref = GeneratedCloud(self._name(base[i]), points)
                elif self.has_pointcloud:
                    key = self._name(pcref)
                    if key not in clouds:
                        clouds[key] = self._read_pc(pcref)
                    points = clouds[key]
            except (OSError, ValueError, EOFError) as exc:
                self._event(group, i, 'radar_processing_invalid', error=str(exc), **details)
                close_scene(i, 'radar_processing_invalid')
                continue
            if scene is None:
                scene = dict(group=group, scene_id=len(self.scenes), start_frameidx=i,
                             end_frameidx=i, length=0, refs=[], frame_indices=[])
                self.scenes.append(scene)
                self._event(group, i, 'scene_start', scene_id=scene['scene_id'], **details)
            scene['refs'].append(base[i])
            scene['frame_indices'].append(i)
            scene.update(end_frameidx=i, length=scene['length'] + 1)
            try:
                raw = np.asarray(self._read(gtref, gt=True))
                if raw.shape == (17, 3):
                    raw = raw[None]
                if raw.size == 0:
                    raw = np.empty((0, 17, 3))
                if raw.ndim != 3 or raw.shape[1:] != (17, 3) or raw.dtype.kind not in 'fiu':
                    raise ValueError(f'invalid GT shape/dtype: {raw.shape}')
            except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
                self._event(group, i, 'aligned_data_invalid', error=str(exc), **details)
                end_tracks(i, 'aligned_data_invalid')
                continue
            observations = []
            for slot, pose in enumerate(raw):
                reason = None
                if not np.isfinite(pose).all():
                    reason = 'nonfinite_gt'
                else:
                    flags = self._gt_quality_flags([pose])
                    reason = next((k for k, v in flags.items() if v[0]), None)
                if reason:
                    self._event(group, i, reason, slot=slot, **details)
                    continue
                # Index and retrieval must use the same precision at crop boundaries.
                high = (pose @ calib['gt_to_high']['R'].T + calib['gt_to_high']['t']).astype(np.float32)
                if not np.isfinite(high).all():
                    self._event(group, i, 'nonfinite_transformed_gt', slot=slot, **details)
                    continue
                count = int(self._crop_mask(points, high).sum()) if self.has_pointcloud else 0
                if self.has_pointcloud and count < self.min_crop_points:
                    self._event(group, i, 'crop_lt_min', slot=slot, count=count, **details)
                    continue
                observations.append(Observation(i, a, int(times[i]), gtidx, slot,
                                                pose.astype(np.float32, copy=True),
                                                high.astype(np.float32, copy=True),
                                                pcref, base[i], count, gtref,
                                                int(np.isfinite(raw).all(axis=(1, 2)).sum()),
                                                bool(self._prone_people((pose @ calib['gt_to_low']['R'].T
                                                     + calib['gt_to_low']['t'])[None])[0])
                                                if not self.include_prone else False, scene['length'] - 1))
            if not observations:
                self._event(group, i, 'no_valid_person', **details)
                end_tracks(i, 'no_valid_person')
                continue
            previous = np.array([t.observations[-1].high_pose for t in active])
            current = np.array([o.high_pose for o in observations])
            pairs, amb_rows, amb_cols = associate(previous, current, self.match_threshold,
                                                 self.ambiguity_margin)
            if amb_rows or amb_cols:
                self._event(group, i, 'association_ambiguous', scene_id=scene['scene_id'],
                            previous_slots=[active[p].observations[-1].slot for p in sorted(amb_rows)],
                            current_slots=[observations[c].slot for c in sorted(amb_cols)], **details)
            used = {p for p, c in pairs}
            for p, track in enumerate(active):
                if p not in used:
                    self._event(group, i, 'association_end', slot=track.observations[-1].slot,
                                scene_id=track.scene_id, track_id=track.track_id,
                                prev_frameidx=track.observations[-1].frameidx, **details)
            linked = {c: active[p] for p, c in pairs}
            active = []
            for c, observation in enumerate(observations):
                track = linked.get(c)
                if track is None:
                    track = Track(group, scene['scene_id'], len(self.tracks))
                    self.tracks.append(track)
                    self._event(group, i, 'track_start', slot=observation.slot,
                                scene_id=track.scene_id, track_id=track.track_id, **details)
                else:
                    before = track.observations[-1].high_pose
                    # Diagnostic only: a transition does not identify which endpoint is bad.
                    lengths_before = np.linalg.norm(before[BONE_EDGES[:, 0]] - before[BONE_EDGES[:, 1]], axis=-1)
                    after = observation.high_pose
                    lengths_after = np.linalg.norm(after[BONE_EDGES[:, 0]] - after[BONE_EDGES[:, 1]], axis=-1)
                    delta = float(abs(lengths_before - lengths_after).max())
                    if delta > .15:
                        self._event(group, i, 'bone_length_jump', slot=observation.slot,
                                    scene_id=track.scene_id, track_id=track.track_id,
                                    delta_m=delta, prev_frameidx=track.observations[-1].frameidx, **details)
                track.observations.append(observation)
                active.append(track)
        close_scene(int(ix[-1]), 'end_of_group')

    def _crop_mask(self, points, pose):
        xyz = points[:, :3]
        return ((xyz >= pose.min(0) - self.bbox_margin)
                & (xyz <= pose.max(0) + self.bbox_margin)).all(1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ti, start = self.samples[idx]
        track = self.tracks[ti]
        observations = track.observations[start:start + self.T + self.acc_frame]
        scene = self.scenes[track.scene_id]
        position = observations[0].radar_position
        signal_indices = scene["frame_indices"][position-self.signal_history:position]
        targets = observations[self.acc_frame:]
        points, counts = [], []
        if self.has_pointcloud:
            clouds = [self._read_pc(o.pc_ref) for o in observations]
            for k, target in enumerate(targets, self.acc_frame):
                cropped = [p[self._crop_mask(p, target.high_pose)] for p in clouds[k-self.acc_frame:k+1]]
                count = len(cropped[-1])
                if count < self.min_crop_points or count != target.crop_count:
                    raise RuntimeError(f'data changed after indexing: {track.group}/{target.frameidx}')
                points.append(np.concatenate(cropped if self.crop_pointcloud else clouds[k-self.acc_frame:k+1]))
                counts.append(count if self.crop_pointcloud else len(clouds[k]))
        calib = self._load_calib_T(track.group.split('/')[0])
        raw = np.stack([o.pose for o in targets])[:, None]
        result = dict(
            group_id=track.group, scene_id=track.scene_id, track_id=track.track_id,
            frame_indices=np.array([o.frameidx for o in targets]),
            history_frame_indices=np.array([o.frameidx for o in observations[:self.acc_frame]], dtype=np.int64),
            signal_history_frame_indices=np.array(signal_indices, dtype=np.int64),
            aligned_indices=np.array([o.aligned_idx for o in targets]),
            timestamps_ns=np.array([o.timestamp_ns for o in targets], dtype=np.int64),
            gt_indices=np.array([o.gtidx for o in targets]),
            original_slots=np.array([o.slot for o in targets]),
            totalframe=self.group_info[track.group]['totalframe'],
            crop_pointcloud=self.crop_pointcloud,
            base_frame_names=[self._name(o.base_ref) for o in targets],
            pc_frame_names=[self._name(o.pc_ref) for o in targets] if self.has_pointcloud else [],
            gt_frame_names=[self._name(o.gt_ref) for o in targets],
            finite_people=np.array([o.finite_people for o in targets]),
            gt=raw, gt_for_high=np.stack([o.high_pose for o in targets])[:, None],
            gt_for_low=raw @ calib['gt_to_low']['R'].T + calib['gt_to_low']['t'],
            high_to_low_R=calib['high_to_low']['R'].copy(),
            high_to_low_t=calib['high_to_low']['t'].copy(),
            gt_to_high_R=calib['gt_to_high']['R'].copy(),
            gt_to_high_t=calib['gt_to_high']['t'].copy(),
        )
        if self.has_pointcloud:
            result.update(radar_high_pc=points, radar_high_pc_current_count=np.array(counts))
        else:
            refs = scene['refs'][position-self.signal_history:position] + [o.base_ref for o in targets]
            result['radar_high_bin'] = [self._read_bin(ref) for ref in refs]
            result['bin_frame_index'] = np.array(signal_indices + [o.frameidx for o in targets])
        return result


    @staticmethod
    def _gt_quality_flags(poses):
        """COCO17、米制原始GT；只拦截明显结构损坏，不用姿态角度判错。"""
        flags = {key: np.zeros(len(poses), dtype=bool)
                 for key in ('long_bone', 'collapsed_bones', 'invalid_numeric')}
        normalized = []
        for pose in poses:
            pose = np.asarray(pose, dtype=np.float64)
            if pose.size == 0:
                pose = np.empty((0, 17, 3))
            elif pose.ndim == 2:
                pose = pose[None]
            if pose.ndim != 3 or pose.shape[1:] != (17, 3):
                raise ValueError(f'GT合理性检查要求 [N,17,3]，实际为 {pose.shape}')
            normalized.append(pose)
        if not normalized or not any(map(len, normalized)):
            return flags
        frame = np.repeat(np.arange(len(poses)), [len(p) for p in normalized])
        bodies = np.concatenate(normalized)
        invalid = np.isinf(bodies).any(axis=(1, 2))
        flags['invalid_numeric'][frame[invalid]] = True
        # NaN缺人/缺关节沿用逐人整窗无效，不据此删除其他健康人员的样本。
        bodies, frame = bodies[~invalid], frame[~invalid]
        edges = np.array([(5, 7), (7, 9), (6, 8), (8, 10),
                          (11, 13), (13, 15), (12, 14), (14, 16),
                          (5, 6), (11, 12), (5, 11), (6, 12)])
        lengths = np.linalg.norm(bodies[:, edges[:, 0]] - bodies[:, edges[:, 1]], axis=-1)
        limits = np.array([.85] * 8 + [.8, .7, 1., 1.])
        # shortcut: 宽松绝对门限只筛严重结构错误，整体错位/缓慢串人仍需独立核验。
        flags['long_bone'][frame[(lengths > limits).any(axis=1)]] = True
        flags['collapsed_bones'][frame[(lengths[:, :8] < .05).sum(axis=1) >= 4]] = True
        return flags

    @staticmethod
    def _prone_people(poses_low: np.ndarray) -> np.ndarray:
        """低位坐标 COCO-17：躯干前侧和面部同时朝下的躺姿。"""
        poses = np.asarray(poses_low, dtype=np.float64)
        if poses.ndim != 3 or poses.shape[1:] != (17, 3):
            raise ValueError(f'俯卧筛查要求 GT 为 [N,17,3]，实际为 {poses.shape}')
        result = np.zeros(len(poses), dtype=bool)
        valid = np.flatnonzero(np.isfinite(poses).all(axis=(1, 2)))
        g = poses[valid]
        torso = g[:, [5, 6]].mean(axis=1) - g[:, [11, 12]].mean(axis=1)
        front = np.cross(torso, g[:, 6] - g[:, 5])
        face = g[:, 0] - g[:, [3, 4]].mean(axis=1)
        front_norm = np.linalg.norm(front, axis=1)
        face_norm = np.linalg.norm(face, axis=1)
        candidates = ((front_norm > 1e-6) & (face_norm >= .03)
                      & (front[:, 2] <= -np.sqrt(.5) * front_norm)
                      & (face[:, 2] <= -.5 * face_norm)
                      & ((front * face).sum(axis=1) >= .3 * front_norm * face_norm))
        if candidates.any():
            result[valid[candidates]] = classify_actions(g[candidates]).labels[:, LIE].astype(bool)
        return result

    @staticmethod
    def _frame_timestamp_ns(path):
        if isinstance(path, PackedFrame):
            return path.timestamp_ns
        seconds, nanos = Path(path).stem.split('_')
        return int(seconds)*10**9 + int(nanos)

    @staticmethod
    def _load_bad_frames(
        manifest_path: Optional[Union[str, Path]],
        bad_types: Set[str],
    ) -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
        if manifest_path is None:
            return {}

        manifest_path = Path(manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"坏帧清单不存在: {manifest_path}"
            )
        with manifest_path.open('r', encoding='utf-8') as file:
            manifest = json.load(file)
        if manifest.get('schema_version') != 1:
            raise ValueError(
                "坏帧清单 schema_version 必须为 1，"
                f"实际为 {manifest.get('schema_version')}"
            )
        records = manifest.get('bad_frames')
        if not isinstance(records, list):
            raise ValueError("坏帧清单缺少 bad_frames 列表")

        lookup = {}
        required = {
            'date', 'group', 'sensor', 'frame_name',
            'frame_index', 'bad_type',
        }
        for record_index, record in enumerate(records):
            if not isinstance(record, dict) or not required <= record.keys():
                raise ValueError(
                    f"bad_frames[{record_index}] 字段不完整"
                )
            if record['bad_type'] not in bad_types:
                raise ValueError(
                    f"bad_frames[{record_index}].bad_type 无效: "
                    f"{record['bad_type']}"
                )
            if not isinstance(record['frame_index'], int) or record['frame_index'] < 0:
                raise ValueError(
                    f"bad_frames[{record_index}].frame_index 必须为非负整数"
                )
            key = (
                str(record['date']),
                str(record['group']),
                str(record['sensor']),
                str(record['frame_name']),
            )
            if key in lookup:
                raise ValueError(
                    f"坏帧清单存在重复记录: {key}"
                )
            lookup[key] = record
        return lookup

    @staticmethod
    def _get_frame_manifest_key(
        file_path: Union[str, Path, PackedFrame],
    ) -> Optional[Tuple[str, str, str, str]]:
        path = Path(
            file_path.pack_path
            if isinstance(file_path, PackedFrame)
            else file_path
        )
        try:
            marker = path.parts.index('data_collection')
            date = path.parts[marker - 1]
            group = path.parts[marker + 1]
            sensor = path.parts[marker + 2]
        except (ValueError, IndexError):
            return None
        frame_name = (
            file_path.frame_name
            if isinstance(file_path, PackedFrame)
            else path.name
        )
        return date, group, sensor, frame_name

    def _is_valid_radar_bin(
        self,
        sensor_name: str,
        file_path: Union[str, PackedFrame],
    ) -> bool:
        cache_key = file_path
        if cache_key in self.bin_valid_cache:
            return self.bin_valid_cache[cache_key]

        if self.radar_config is None:
            raise ValueError(
                f'{sensor_name} 已启用，但未向 SegmentedHPE_Dataset 传入 radar_config'
            )

        use_range = self.radar_config.num_samp // 2
        num_ant = self.radar_config.Tx * self.radar_config.Rx
        expected_bytes = (
            use_range
            * self.radar_config.num_chirp
            * num_ant
            * 4
        )

        manifest_key = self._get_frame_manifest_key(file_path)
        bad_record = self.bad_bin_frames.get(manifest_key)
        if bad_record is not None:
            valid = False
            error = (
                "listed in bad_bin_frames.json: "
                f"bad_type={bad_record['bad_type']}, "
                f"frame_index={bad_record['frame_index']}"
            )
        elif isinstance(file_path, PackedFrame):
            actual_bytes = file_path.length
            valid = actual_bytes == expected_bytes
            error = f'size mismatch: {actual_bytes} != {expected_bytes}'
        else:
            try:
                actual_bytes = os.path.getsize(file_path)
                valid = actual_bytes == expected_bytes
            except OSError as exc:
                actual_bytes = None
                valid = False
                error = f'{type(exc).__name__}: {exc}'
            else:
                error = f'size mismatch: {actual_bytes} != {expected_bytes}'

        if not valid:
            if file_path not in self.bad_files and len(self.bad_files) < 10:
                print(
                    f'跳过损坏文件: sensor={sensor_name}, '
                    f'path={file_path}, error={error}'
                )
            self.bad_files.add(file_path)

        self.bin_valid_cache[cache_key] = valid
        return valid

    def _align_multi_sensor_files(
        self,
        sources: Dict[str, Optional[Path]],
        max_delta_sec: Optional[float] = 0.1,
        one_to_one: bool = True,
        base_source: Optional[str] = None,
        time_offsets_sec: Optional[Dict[str, float]] = None
    ) -> Dict[str, List[Optional[str]]]:
        """
        aligned_frames:
        Dict[
            'sensor_name': List
        ]

        """
        def unix_to_datetime(unix_ts: float) -> datetime:
            """
            将 Unix 浮点时间戳转换为本地 datetime 对象。
            unix_ts: 例如 1719999999.123456789 这种秒级+纳秒的小数
            输入:
            unix_ts: float，Unix 时间戳，单位为秒，shape 为标量。
            输出:
            datetime，Python datetime 对象，shape 为标量对象。
            """
            return datetime.fromtimestamp(unix_ts)

        def files_to_time_list(files: List) -> List:
            """
            将 aaa_bbb.ccc 文件转化为时间 list, 前提条件 aaa, bbb 分别为 unix时间戳的 s, ns
            输入:
            files: List[str]，文件名或路径列表，shape=(N,)。
            中间变量:
            base: str，单个文件名去后缀后的时间戳字符串，shape 为标量字符串。
            sec/ns: int，Unix 秒和纳秒，shape 均为标量。
            unix_ts: float，秒级 Unix 时间戳，shape 为标量。
            输出:
            times: List[datetime]，datetime 对象列表，shape=(N,)。
            """
            times = []
            for file in files:
                if isinstance(file, PackedFrame):
                    times.append(unix_to_datetime(file.timestamp_ns * 1e-9))
                    continue
                base = Path(file).stem
                sec_str, ns_str = base.split('_')
                sec = int(sec_str)
                ns = int(ns_str)
                unix_ts = sec + ns * 1e-9
                times.append(unix_to_datetime(unix_ts))
            return times

        def list_files(
            sensor_name: str,
            dir_path: Optional[str],
            suffix: str,
        ) -> Tuple[List, List[datetime]]:
            """列出目录中匹配后缀的文件并解析时间戳"""
            if not dir_path or not suffix or not Path(dir_path).is_dir():
                return [], []

            pack_name = {'.bin': 'frames.binpack', '.npy': 'frames.pcpack',
                         '.pkl': 'frames.gtpack'}.get(suffix)
            pack_path = Path(dir_path) / pack_name if pack_name else None
            index_path = Path(dir_path) / 'frames_index.npz'
            if pack_path is not None and pack_path.is_file() and index_path.is_file():
                with np.load(index_path, allow_pickle=False) as index:
                    required = {'frame_names', 'timestamps_ns', 'offsets', 'lengths'}
                    missing = required - set(index.files)
                    if missing:
                        raise KeyError(f"{index_path} 缺少字段: {sorted(missing)}")
                    names = np.asarray(index['frame_names']).reshape(-1)
                    timestamps = np.asarray(index['timestamps_ns'], dtype=np.int64).reshape(-1)
                    offsets = np.asarray(index['offsets'], dtype=np.int64).reshape(-1)
                    lengths = np.asarray(index['lengths'], dtype=np.int64).reshape(-1)

                count = len(names)
                if not (len(timestamps) == len(offsets) == len(lengths) == count):
                    raise ValueError(f"打包索引字段长度不一致: {index_path}")
                pack_size = pack_path.stat().st_size
                if count and (
                    offsets[0] != 0
                    or np.any(lengths < 0)
                    or np.any(offsets[1:] != offsets[:-1] + lengths[:-1])
                    or offsets[-1] + lengths[-1] != pack_size
                ):
                    raise ValueError(f"打包 offset/length 非连续或越界: {index_path}")

                refs = [
                    PackedFrame(
                        pack_path=str(pack_path),
                        frame_name=str(names[idx]),
                        timestamp_ns=int(timestamps[idx]),
                        offset=int(offsets[idx]),
                        length=int(lengths[idx]),
                    )
                    for idx in range(count)
                ]
                return refs, files_to_time_list(refs)

            files = [f for f in os.listdir(dir_path) if f.lower().endswith(suffix)]
            files.sort()
            # 假设 files_to_time_list 函数已存在
            times = files_to_time_list(files)
            return files, times

        def time_diff(dt1: datetime, dt2: datetime) -> float:
            return abs((dt1 - dt2).total_seconds())

        def find_global_matches(base_times: List[datetime], target_times: List[datetime]) -> Dict[int, int]:
            """
            对两个时间序列进行单调、一对一的全局最优匹配。

            优化目标：
                1. 优先最大化匹配帧数量；
                2. 匹配数量相同时，最小化总时间误差。

            返回：
                Dict[base_idx, target_idx]
            """
            n = len(base_times)
            m = len(target_times)

            if n == 0 or m == 0:
                return {}

            # dp_count[i, j]:
            # base 前 i 帧与 target 前 j 帧能够获得的最大匹配数量
            dp_count = np.zeros((n + 1, m + 1), dtype=np.int32)

            # dp_cost[i, j]:
            # 在最大匹配数量下的最小总时间误差
            dp_cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)

            # action:
            # 1 = 跳过 base
            # 2 = 跳过 target
            # 3 = base 和 target 匹配
            action = np.zeros((n + 1, m + 1), dtype=np.uint8)

            # 空序列之间的匹配数量和误差均为 0
            dp_cost[0, :] = 0.0
            dp_cost[:, 0] = 0.0

            def is_better(
                candidate_count: int,
                candidate_cost: float,
                best_count: int,
                best_cost: float,
            ) -> bool:
                """匹配数量优先，其次比较总误差。"""
                if candidate_count > best_count:
                    return True

                if candidate_count == best_count and candidate_cost < best_cost:
                    return True

                return False

            for i in range(1, n + 1):
                for j in range(1, m + 1):

                    # 情况 1：跳过当前 base 帧
                    best_count = dp_count[i - 1, j]
                    best_cost = dp_cost[i - 1, j]
                    best_action = 1

                    # 情况 2：跳过当前 target 帧
                    candidate_count = dp_count[i, j - 1]
                    candidate_cost = dp_cost[i, j - 1]

                    if is_better(
                        candidate_count,
                        candidate_cost,
                        best_count,
                        best_cost,
                    ):
                        best_count = candidate_count
                        best_cost = candidate_cost
                        best_action = 2

                    # 情况 3：匹配当前 base 帧和 target 帧
                    current_error = time_diff(
                        base_times[i - 1],
                        target_times[j - 1],
                    )

                    valid_match = (
                        max_delta_sec is None
                        or current_error <= max_delta_sec
                    )

                    if valid_match:
                        candidate_count = dp_count[i - 1, j - 1] + 1
                        candidate_cost = (
                            dp_cost[i - 1, j - 1]
                            + current_error
                        )

                        if is_better(
                            candidate_count,
                            candidate_cost,
                            best_count,
                            best_cost,
                        ):
                            best_count = candidate_count
                            best_cost = candidate_cost
                            best_action = 3

                    dp_count[i, j] = best_count
                    dp_cost[i, j] = best_cost
                    action[i, j] = best_action

            # 从右下角回溯得到完整匹配关系
            matches = {}

            i = n
            j = m

            while i > 0 and j > 0:
                current_action = action[i, j]

                if current_action == 3:
                    matches[i - 1] = j - 1
                    i -= 1
                    j -= 1

                elif current_action == 1:
                    i -= 1

                elif current_action == 2:
                    j -= 1

                else:
                    break

            return matches
        # 过滤掉路径为None的传感器
        sources = {k: v for k, v in sources.items() if v is not None}
        if not sources:
            return {}

        # 读取所有传感器的文件列表和时间戳
        sensor_data = {}
        for name, path in sources.items():
            suffix = self.suffix_map.get(name)
            files, times = list_files(name, path, suffix)
            if time_offsets_sec and name in time_offsets_sec:
                offset = timedelta(seconds=float(time_offsets_sec[name]))
                times = [t + offset for t in times]
            if files:  # 只保留非空的传感器
                sensor_data[name] = {
                    'path': path,
                    'files': files,
                    'times': times
                }

        if not sensor_data:
            return {name: [] for name in sources.keys()}

        # 选择基准传感器
        if base_source is None or base_source not in sensor_data:
            base_source = list(sensor_data.keys())[0]

        base_times = sensor_data[base_source]['times']
        base_files = sensor_data[base_source]['files']

        if not one_to_one:
            raise ValueError(
                "当前全局匹配实现要求 one_to_one=True"
            )

        result = {
            name: []
            for name in sources.keys()
        }

        # 如果某个启用传感器没有有效文件，
        # 则无法满足“所有传感器全部匹配成功”的要求。
        missing_sensors = set(sources.keys()) - set(sensor_data.keys())

        if missing_sensors:
            print(
                f"以下传感器没有有效数据，当前组无法完成全传感器对齐: "
                f"{sorted(missing_sensors)}"
            )
            return result

        # match_maps[name][base_idx] = 该传感器对应的文件索引
        match_maps: Dict[str, Dict[int, int]] = {
            base_source: {
                base_idx: base_idx
                for base_idx in range(len(base_times))
            }
        }

        # 基准传感器分别与其他每个传感器进行全局匹配
        for name, data in sensor_data.items():
            if name == base_source:
                continue

            match_maps[name] = find_global_matches(
                base_times=base_times,
                target_times=data['times'],
            )

        # 逐个检查基准帧
        for base_idx in range(len(base_times)):
            frame_paths = {}
            all_matched = True

            # 必须遍历所有启用的传感器
            for name in sources.keys():
                data = sensor_data[name]

                if name == base_source:
                    sensor_idx = base_idx
                else:
                    sensor_idx = match_maps[name].get(base_idx)

                    if sensor_idx is None:
                        all_matched = False
                        break

                sensor_file = data['files'][sensor_idx]
                frame_paths[name] = (
                    sensor_file
                    if isinstance(sensor_file, PackedFrame)
                    else os.path.join(data['path'], sensor_file)
                )

            # 只有当前基准帧在所有传感器中均成功匹配，
            # 才整体写入 result。
            if all_matched:
                for name in sources.keys():
                    result[name].append(frame_paths[name])

        return result

    @staticmethod
    def _packed_path_exists(path: Path, directory: bool = False) -> bool:
        """SSD 路径无法读取时，允许调用方使用原始数据目录。"""
        try:
            return path.is_dir() if directory else path.is_file()
        except OSError as exc:
            if exc.errno != errno.EIO:
                raise
            print(f"SSD 读取失败，回退到原始数据目录: {path} ({exc})")
            return False

    def _source_file(self, relative_path: Union[str, Path]) -> Path:
        """优先读取 SSD 中的辅助文件，缺失时回退到原始数据目录。"""
        if self.packed_data_root is not None:
            packed_path = self.packed_data_root / relative_path
            if self._packed_path_exists(packed_path):
                return packed_path
        return self.root_path / relative_path

    def _sensor_path(self, group_dir: Path, relative_dir: str, pack_name: Optional[str]) -> Path:
        if self.packed_data_root is not None:
            packed_dir = self.packed_data_root / group_dir.relative_to(self.root_path) / relative_dir
            if pack_name is not None:
                if (self._packed_path_exists(packed_dir / pack_name)
                        and self._packed_path_exists(packed_dir / 'frames_index.npz')):
                    return packed_dir
            elif self._packed_path_exists(packed_dir, directory=True):
                return packed_dir
        return group_dir / relative_dir

    def _build_sensor_paths(self, group_dir: Path) -> Dict[str, Optional[Path]]:
        """按组、按传感器选择完整打包文件；缺失时使用原始目录。"""
        sensor_paths = {}
        for sensor_name, (relative_dir, pack_name) in {
            'radar_high_bin': ('dpct高位机/Bin', 'frames.binpack'),
            'radar_low_bin': ('dpct低位机/Bin', 'frames.binpack'),
            'radar_high_pc': ('fftGen/PC' if self.pointcloud_source == 'fftgen' else 'dpct高位机/PC', 'frames.pcpack'),
            'radar_low_pc': ('dpct低位机/PC', 'frames.pcpack'),
            'gt': ('camera results/smoothed 3D', 'frames.gtpack'),
            'lidar': ('robosense', None),
            'realsense': ('realsense/undistorted_depth', None),
        }.items():
            if not self.sensor_config.get(sensor_name):
                sensor_paths[sensor_name] = None
                continue
            sensor_paths[sensor_name] = self._sensor_path(group_dir, relative_dir, pack_name)
        return sensor_paths

    def _packed_bytes(self, ref: PackedFrame) -> np.ndarray:
        current_pid = os.getpid()
        if self.packed_bin_cache_pid != current_pid:
            self.packed_bin_cache.clear()
            self.decoded_bin_cache.clear()
            self.packed_bin_cache_pid = current_pid

        pack_path = ref.pack_path
        if pack_path not in self.packed_bin_cache:
            self.packed_bin_cache[pack_path] = np.memmap(
                pack_path, mode='r', dtype=np.uint8,
            )
        packed = self.packed_bin_cache[pack_path]

        return packed[ref.offset:ref.offset + ref.length]

    def _load_packed_frame(self, ref: PackedFrame, raw_gt=False) -> np.ndarray:
        raw = self._packed_bytes(ref)
        if ref.frame_name.lower().endswith('.npy'):
            return np.load(io.BytesIO(raw.tobytes()), allow_pickle=False)
        if ref.frame_name.lower().endswith('.pkl'):
            gt = pickle.loads(raw)
            return gt if raw_gt else gt[~np.isnan(gt).any(axis=(1, 2))]
        return bin_buffer_to_cube_range_fft(
            raw, self.radar_config, source_name=ref.frame_name,
        )

    def _load_calib_T(self, date: str) -> Dict[str, Dict[str, np.ndarray]]:
        """
        加载指定日期对应的 GT/image -> 高位/低位雷达外参。

        同一个日期在当前 Dataset 实例中只加载一次。
        """
        if date in self.calib_cache:
            return self.calib_cache[date]

        low_path = self._source_file(
            Path(date) / 'calib/extrinsic_img_to_radar_low.npz'
        )
        high_path = self._source_file(
            Path(date) / 'calib/extrinsic_img_to_radar_high.npz'
        )

        if not low_path.exists():
            raise FileNotFoundError(
                f"低位雷达标定文件不存在: {low_path}"
            )

        if not high_path.exists():
            raise FileNotFoundError(
                f"高位雷达标定文件不存在: {high_path}"
            )

        with np.load(low_path) as low_calib:
            if 'R_est' not in low_calib or 't_est' not in low_calib:
                raise KeyError(
                    f"{low_path} 中缺少 R_est 或 t_est"
                )

            R_low = np.asarray(
                low_calib['R_est'],
                dtype=np.float32,
            )

            t_low = np.asarray(
                low_calib['t_est'],
                dtype=np.float32,
            ).reshape(-1)

        with np.load(high_path) as high_calib:
            if 'R_est' not in high_calib or 't_est' not in high_calib:
                raise KeyError(
                    f"{high_path} 中缺少 R_est 或 t_est"
                )

            R_high = np.asarray(
                high_calib['R_est'],
                dtype=np.float32,
            )

            t_high = np.asarray(
                high_calib['t_est'],
                dtype=np.float32,
            ).reshape(-1)

        if R_low.shape != (3, 3):
            raise ValueError(
                f"R_low 应为 [3,3]，实际为 {R_low.shape}"
            )

        if t_low.shape != (3,):
            raise ValueError(
                f"t_low 应为 [3]，实际为 {t_low.shape}"
            )

        if R_high.shape != (3, 3):
            raise ValueError(
                f"R_high 应为 [3,3]，实际为 {R_high.shape}"
            )

        if t_high.shape != (3,):
            raise ValueError(
                f"t_high 应为 [3]，实际为 {t_high.shape}"
            )

        R_hl = R_low @ R_high.T
        t_hl = t_low - R_hl @ t_high

        calib = {
            'gt_to_low': {
                'R': R_low,
                't': t_low,
            },
            'gt_to_high': {
                'R': R_high,
                't': t_high,
            },
            'high_to_low': {
                'R': R_hl,
                't': t_hl,
            },
        }

        self.calib_cache[date] = calib

        return calib

    @staticmethod
    def _rotation_matrix_from_euler_deg(
        roll_deg: float,
        pitch_deg: float,
        yaw_deg: float,
    ) -> np.ndarray:
        """
        根据雷达安装姿态偏移生成旧雷达坐标到增强坐标的旋转矩阵。

        雷达坐标系采用 x 前、y 左、z 上的右手系。安装姿态旋转定义为
        D = Rz(yaw) @ Ry(pitch) @ Rx(roll)，同一物理点在扰动后的雷达
        坐标系中表示为 p_aug = D.T @ p，因此返回 A = D.T。
        """
        roll, pitch, yaw = np.deg2rad(
            np.asarray(
                [roll_deg, pitch_deg, yaw_deg],
                dtype=np.float64,
            )
        )

        cos_roll, sin_roll = np.cos(roll), np.sin(roll)
        cos_pitch, sin_pitch = np.cos(pitch), np.sin(pitch)
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)

        R_x = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, cos_roll, -sin_roll],
                [0.0, sin_roll, cos_roll],
            ],
            dtype=np.float64,
        )
        R_y = np.asarray(
            [
                [cos_pitch, 0.0, sin_pitch],
                [0.0, 1.0, 0.0],
                [-sin_pitch, 0.0, cos_pitch],
            ],
            dtype=np.float64,
        )
        R_z = np.asarray(
            [
                [cos_yaw, -sin_yaw, 0.0],
                [sin_yaw, cos_yaw, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        mounting_rotation = R_z @ R_y @ R_x
        return mounting_rotation.T.astype(
            np.float32,
            copy=False,
        )


def segmented_collate(batch):
    """Keep variable-length point clouds and metadata intact until a wrapper samples them."""
    return batch
