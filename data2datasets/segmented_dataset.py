"""Independent single-person dataset: scene cuts -> GT checks -> tracks -> windows.

Does not call the legacy Dataset constructor or write alignment/data caches.
The legacy main/collate/wrapper interfaces are deliberately not used here.
"""
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import os
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment

from data2datasets.alignment_cache import _frame_index, load_or_build_alignment, reuse_bin_alignment
from data2datasets.dataset_for_all_task import HPE_Dataset, PackedFrame
from data2datasets.load_json import get_meta_info
from preprocess.radarprocess import get_bin_data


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


class SegmentedHPE_Dataset(HPE_Dataset):
    """GT-assisted single-person samples, independent of run/main.py.

    groups: optional iterable of 'YYYYMMDD/group_xxx'; otherwise the existing
    train/val manifest is used. Explicit groups permit offline dataset audits.
    BIN mode validates radar independently of point clouds.
    All indexing results and events stay in memory; log_fn defaults to print.
    """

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


def segmented_collate(batch):
    """Keep variable-length point clouds and metadata intact until a wrapper samples them."""
    return batch
