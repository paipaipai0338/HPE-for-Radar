"""固件点云 P4Transformer 的三框离线后处理，输入输出坐标单位均为米。

一次处理一个采集组。上游负责点云和人物框同步、轨迹关联及场景筛选。
每帧用 crop_inputs 生成各人物的三框输入，并记录观测行与当前帧点数。
最后调用 postprocess_pc，predict 接收 (points, mask)，返回实际模型 pose，
例如 lambda p, m: session.run(["pose"], {"points": p, "mask": m})[0]。
也可直接把同序缓存的模型输出序列作为最后一个参数。输出使用未来帧，适用于离线回放。
"""
import numpy as np


def mocap(pose):
    if pose.shape[-2:] == (21, 3):
        return pose.copy()
    if pose.shape[-2:] != (17, 3):
        raise ValueError(f'需要 COCO17 或 MOCAP21，实际 {pose.shape}')
    pelvis = pose[..., [11, 12], :].mean(-2)
    thorax = pose[..., [5, 6], :].mean(-2)
    head = pose[..., :5, :].mean(-2)
    neck = .55 * thorax + .45 * head
    return np.stack([pelvis, .75*pelvis+.25*thorax, .5*pelvis+.5*thorax,
                     .25*pelvis+.75*thorax, thorax, neck, head,
                     (neck+pose[...,5,:])/2, pose[...,5,:], pose[...,7,:], pose[...,9,:],
                     (neck+pose[...,6,:])/2, pose[...,6,:], pose[...,8,:], pose[...,10,:],
                     pose[...,11,:], pose[...,13,:], pose[...,15,:],
                     pose[...,12,:], pose[...,14,:], pose[...,16,:]], axis=-2)


KEEPER_PARAMS = {"min_dynamic": 20, "min_total": 30, "confirm_frames": 3,
                 "stable_root_speed_m_s": 1.0, "stable_shape_speed_m_s": 2 / 3,
                 "stable_axis_deg": 30.0, "reversal_deg": 100.0,
                 "reversal_speed_deg_s": 360.0, "lying_reversal_deg": 90.0}


def vector_angle(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / norm, -1, 1)))) if norm > 1e-10 else 180.


def head_axis(pose):
    axis = pose[6] - pose[[17, 20]].mean(0)
    length = np.linalg.norm(axis)
    return axis / length if length >= .4 else None


def posture_label(pose):
    """重力坐标系 MOCAP21；对应 actionprocess 的默认几何规则，头部使用 head 节点。"""
    shoulder, hip = pose[[8, 12]].mean(0), pose[[15, 18]].mean(0)
    knee, ankle = pose[[16, 19]].mean(0), pose[[17, 20]].mean(0)
    scale = np.linalg.norm(shoulder - hip) + sum(
        np.linalg.norm(pose[h] - pose[k]) + np.linalg.norm(pose[k] - pose[a])
        for h, k, a in ((15, 16, 17), (18, 19, 20))) / 2
    if scale < 1e-6:
        return 'other'
    def tilt(v):
        return 90. if np.linalg.norm(v) < 1e-6 else vector_angle(np.array([0., 0., 1.]), np.r_[v[:2], abs(v[2])])
    height = np.ptp(pose[:, 2]) / scale
    horizontal = np.linalg.norm(pose[:, None, :2] - pose[None, :, :2], axis=-1).max() / scale
    torso, body = tilt(shoulder - hip), tilt(pose[6] - ankle)
    sh, ha, hk, ka = [(a[2] - b[2]) / scale for a, b in
                      ((shoulder, hip), (hip, ankle), (hip, knee), (knee, ankle))]
    angles = []
    for h, k, a in ((15, 16, 17), (18, 19, 20)):
        upper, lower = pose[h] - pose[k], pose[a] - pose[k]
        angles.append(0. if np.linalg.norm(upper) * np.linalg.norm(lower) < 1e-6 else vector_angle(upper, lower))
    support = 0 if pose[17, 2] <= pose[20, 2] else 1
    h, k, a = (15, 16, 17) if support == 0 else (18, 19, 20)
    if horizontal >= .55 and torso >= 68 and ha <= .14:
        return 'lie'
    if torso <= 30 and sh >= .18 and (
        (height >= 1.05 and (pose[h, 2] - pose[a, 2]) / scale >= .40
         and (pose[k, 2] - pose[a, 2]) / scale >= .15 and angles[support] >= 130)
        or (height >= .95 and .35 <= ha <= .48 and abs(angles[0] - angles[1]) >= 15)):
        return 'stand'
    if height >= .40 and sh >= .06 and ha >= .12 and torso <= 70 and (
        (height <= 1.08 and ha <= .52 and hk <= .15
         and min(pose[16, 2] - pose[17, 2], pose[19, 2] - pose[20, 2]) / scale >= .06
         and max(angles) <= 145)
        or (height <= .85 and ha <= .47 and body <= 55 and np.mean(angles) <= 105 and ka >= .12)):
        return 'sit_squat'
    return 'other'


def pose_reversal(raw, keeper, dt):
    threshold = max(KEEPER_PARAMS['reversal_deg'], KEEPER_PARAMS['reversal_speed_deg_s'] * dt)
    def reversed_axis(a, b, minimum):
        return min(np.linalg.norm(a), np.linalg.norm(b)) >= minimum and vector_angle(a, b) > threshold
    return ((reversed_axis(raw[12] - raw[8], keeper[12] - keeper[8], .1)
             and reversed_axis(raw[18] - raw[15], keeper[18] - keeper[15], .1))
            or reversed_axis(raw[6] - raw[[17, 20]].mean(0),
                             keeper[6] - keeper[[17, 20]].mean(0), .4))


def stable_candidate(raw, previous, dt):
    return (np.linalg.norm(raw[0] - previous[0]) <= KEEPER_PARAMS['stable_root_speed_m_s'] * dt
            and np.linalg.norm((raw - raw[0]) - (previous - previous[0]), axis=-1).mean()
            <= KEEPER_PARAMS['stable_shape_speed_m_s'] * dt
            and vector_angle(raw[6] - raw[[17, 20]].mean(0), previous[6] - previous[[17, 20]].mean(0))
            <= KEEPER_PARAMS['stable_axis_deg'])


def keeper_pose_records(records, rotation, translation):
    """因果 Keeper + 躺姿头脚锁；输入/输出均为高位坐标 MOCAP21，不回填。"""
    rotation, translation = np.asarray(rotation), np.asarray(translation)
    if rotation.shape != (3, 3) or translation.shape != (3,) or not (
            np.isfinite(rotation).all() and np.isfinite(translation).all()):
        raise ValueError('Keeper 需要有效的高位到低位标定 R(3,3)、t(3,)')
    states = {}
    for index, record in enumerate(records):
        if record.get('window_reset'):
            for state in states.values():
                state.update(candidate=None, count=0, previous_axis=None, exit_run=0)
        time = record['time_ns']
        raws = dict(zip(record['pose_indices'], record['poses_raw']))
        output = {}
        for person in record.get('track_ids', record['pose_indices']):
            person = int(person)
            key = record.get('track_keys', {}).get(person, person)
            state = states.get(key)
            if state is None:
                state = dict(last=index - 1, time=time - 120000000, keeper=None, candidate=None,
                             count=0, previous_axis=None, exit_run=0, locked=False, head_ref=None)
                states[key] = state
            elif state['last'] != index - 1:
                state.update(candidate=None, count=0, previous_axis=None, exit_run=0)
            dt = (time - state['time']) * 1e-9
            if dt <= 0:
                raise ValueError('Non-increasing point-cloud timestamp')
            raw = raws.get(person)
            if raw is not None and raw.shape != (21, 3):
                raise ValueError(f'Keeper 需要 MOCAP21，实际 {raw.shape}')
            status = 'kept' if state['keeper'] is not None else 'excluded'
            weak = (record['dynamic_point_counts'].get(person, 0) < KEEPER_PARAMS['min_dynamic']
                    or record['total_point_counts'].get(person, 0) < KEEPER_PARAMS['min_total'])
            if weak or raw is None or not np.isfinite(raw).all():
                state.update(candidate=None, count=0, previous_axis=None, exit_run=0)
                reason = 'point_or_raw_gate'
            else:
                axis = head_axis(raw)
                label = posture_label(raw @ rotation.T + translation)
                upright = label in ('stand', 'sit_squat') and axis is not None
                exit_stable = (axis is not None and state['previous_axis'] is not None
                               and vector_angle(axis, state['previous_axis']) <= 30)
                state['exit_run'] = (state['exit_run'] + 1 if exit_stable else 1) if upright else 0
                state['previous_axis'] = axis
                reason = 'allowed'
                if state['locked']:
                    if label != 'lie' and state['exit_run'] < 3:
                        reason = 'lying_exit_pending'
                    elif label == 'lie' and (axis is None or vector_angle(axis, state['head_ref']) > 90):
                        reason = 'lying_head_reversal'
                permit = reason == 'allowed'
                if permit and (state['keeper'] is None or not pose_reversal(raw, state['keeper'], dt)):
                    state.update(keeper=raw.copy(), candidate=None, count=0)
                    status = 'accepted'
                else:
                    stable = state['candidate'] is not None and stable_candidate(raw, state['candidate'], dt)
                    state['count'] = state['count'] + 1 if stable else 1
                    state['candidate'] = raw.copy()
                    if permit and state['count'] >= KEEPER_PARAMS['confirm_frames']:
                        state.update(keeper=raw.copy(), candidate=None, count=0)
                        status = 'confirmed'
                if status in ('accepted', 'confirmed'):
                    if state['locked'] and state['exit_run'] >= 3:
                        state['locked'] = False
                    if not state['locked'] and axis is not None:
                        state['head_ref'] = axis.copy()
                        state['locked'] = label == 'lie'
            state['last'], state['time'] = index, time
            if state['keeper'] is not None:
                output[person] = state['keeper'].copy()
        record['poses'] = np.asarray(list(output.values()), np.float32).reshape(-1, 21, 3)
        record['pose_track_ids'] = np.asarray(list(output), int)


def segments(obs, reset):
    for identity in np.unique(obs[:, 1]):
        rows = np.flatnonzero(obs[:, 1] == identity)
        frames = obs[rows, 0]
        yield from np.split(rows, np.flatnonzero((np.diff(frames) != 1) | reset[frames[1:]]) + 1)


def box_distances(xyz, lower, upper, signed):
    """Point-to-box distance, with negative distance to the nearest face for interior points."""
    delta = np.maximum(lower[None] - xyz[:, None], xyz[:, None] - upper[None])
    distance = np.linalg.norm(np.maximum(delta, 0), axis=2)
    if signed:
        distance += np.minimum(delta.max(2), 0)
    return distance



EDGES = np.array([(8, 12), (15, 18), (0, 4), (8, 9), (12, 13), (15, 16), (18, 19), (0, 6)])


TYPICAL_METRES = np.array([.32, .21, .51, .27, .27, .38, .38, .71])


def lengths(pose):
    return np.linalg.norm(pose[..., EDGES[:, 0], :] - pose[..., EDGES[:, 1], :], axis=-1)


def shape_confidence(pose, reference):
    shortening = np.maximum(1 - lengths(pose) / reference, 0)
    return np.exp(-.5 * np.mean((shortening / .15) ** 2, axis=-1))


HIPS = [15, 18]


def center(p):
    return p - p[..., HIPS, :].mean(axis=-2, keepdims=True)


def held_shape(obs, keeper, raw, keys, windows):
    # Reuse the baseline's accepted update times and pelvis. The selected crop pose changes shape only.
    out = keeper.copy()
    latest = {}
    admitted = np.isfinite(raw).all(axis=(1, 2)) & (raw == keeper).all(axis=(1, 2))
    ends = {tuple(key): pose for key, pose in zip(keys, windows[:, -1])}
    for row, (frame, track, *_) in enumerate(obs):
        if admitted[row]:
            latest[track] = center(ends[frame, track])
        if track in latest and np.isfinite(keeper[row, 0, 0]):
            out[row] = latest[track] + keeper[row, HIPS].mean(0)
    return out


def trajectory(obs, time_ns, reset, keys, windows, keeper, raw, disagreements, strength):
    """Least-squares trajectory with reliable frame observations and a penalty on shape velocity."""
    from scipy.linalg import solve_banded

    result = keeper.copy()
    fw = held_shape(obs, keeper, raw, keys, windows)
    for identity in np.unique(obs[:, 1]):
        rows = np.flatnonzero(obs[:, 1] == identity)
        by_track = np.flatnonzero(keys[:, 1] == identity)
        frames = obs[rows, 0]
        cuts = (np.diff(frames) != 1) | reset[frames[1:]]
        for seg in np.split(rows, np.flatnonzero(cuts) + 1):
            f = obs[seg, 0]
            use = by_track[(keys[by_track, 0] >= f[0]) & (keys[by_track, 0] <= f[-1])]
            if not len(use):
                continue
            p = center(windows[use])
            ends = keys[use, 0] - f[0]
            ref = np.clip(np.percentile(lengths(p[:, -1]), 80, axis=0), .75*TYPICAL_METRES, 1.2*TYPICAL_METRES)
            q = np.minimum(1., obs[seg, 3] / 60) * np.minimum(1., obs[seg, 4] / 40)
            mass = np.zeros(len(seg))
            total = np.zeros((len(seg), 21, 3))
            for j in range(16):
                t = ends + j - 15
                vote = (q[ends] + .05) * shape_confidence(p[:, j], ref) / (1 + (disagreements[use, j] / .10)**2)
                total[t] += p[:, j] * vote[:, None, None]
                mass[t] += vote
            obs_pose = total / np.maximum(mass[:, None, None], 1e-8)
            evidence = np.minimum(mass / 5, 1) * (q + .08) * shape_confidence(obs_pose, ref)
            anchor = center(fw[seg])
            has_anchor = np.isfinite(anchor).all((1, 2))
            anchor = np.nan_to_num(anchor)
            # A held observation is repeated by Keeper; it must not gain unlimited votes while the radar is quiet.
            updated = np.isfinite(raw[seg]).all((1, 2)) & (raw[seg] == keeper[seg]).all((1, 2))
            prior = has_anchor * (.025 + .65 * updated * q) * shape_confidence(anchor, ref)
            dt = np.diff(time_ns[f]) * 1e-9
            link = strength * .12 / dt
            vector = obs_pose.reshape(len(f), -1)
            flat_anchor = anchor.reshape(len(f), -1)
            w = evidence.copy()
            for iteration in range(2):
                diagonal = .00001 + w + prior + np.r_[0, link] + np.r_[link, 0]
                matrix = np.array([np.r_[0, -link], diagonal, np.r_[-link, 0]])
                rhs = w[:, None] * vector + prior[:, None] * flat_anchor
                estimate = solve_banded((1, 1), matrix, rhs).reshape(-1, 21, 3)
                if iteration == 0:
                    error = np.linalg.norm(estimate - obs_pose, axis=-1).mean(1)
                    w = evidence / np.maximum(1, error / .10)
            # Preserve the baseline on unsupported intervals and preserve the baseline location on every frame.
            blend = .25 * has_anchor * shape_confidence(anchor, ref)
            estimate = (1-blend[:, None, None])*estimate + blend[:, None, None]*anchor
            result[seg] = center(estimate) + keeper[seg][:, HIPS].mean(1, keepdims=True)
    return result


def unit(v):
    return v / np.maximum(1e-7, np.linalg.norm(v, axis=-1, keepdims=True))


def posture_smoothing(pose, obs, reset, rotation, windows, keys):
    """Suppress isolated reversals during recumbency and lateral drift in symmetric, resting limbs."""
    out = pose.copy()
    for track in np.unique(obs[:, 1]):
        rows = np.flatnonzero((obs[:, 1] == track) & np.isfinite(pose[:, 0, 0]))
        if not len(rows):
            continue
        frame = obs[rows, 0]
        selected = np.flatnonzero(keys[:, 1] == track)
        for seg in np.split(rows, np.flatnonzero((np.diff(frame) != 1) | reset[frame[1:]]) + 1):
            fr = obs[seg, 0]
            use = selected[(keys[selected, 0] >= fr[0]) & (keys[selected, 0] <= fr[-1])]
            if not len(use):
                continue
            g = center(pose[seg]) @ rotation.T
            previous = g.copy()
            up = unit(g[:, 4] - g[:, 0])
            lateral = unit(unit(g[:, 8] - g[:, 12]) + unit(g[:, 15] - g[:, 18]))
            lateral = unit(lateral - up * (lateral*up).sum(-1, keepdims=True))
            raw = windows[use, -1]
            for left, right, nominal in [(8, 12, .32), (15, 18, .21)]:
                width = np.clip(np.percentile(np.linalg.norm(raw[:, left]-raw[:, right], axis=-1), 75), .85*nominal, 1.15*nominal)
                shift = .25 * (width * lateral - (g[:, left]-g[:, right]))
                g[:, left:left+3] += shift[:, None]
                g[:, right:right+3] -= shift[:, None]
            for left, right, lbase, rbase in [(9,13,8,12), (10,14,8,12), (16,19,15,18), (17,20,15,18)]:
                left_bone, right_bone = g[:, left]-g[:, lbase], g[:, right]-g[:, rbase]
                reflected = right_bone - 2*(right_bone*lateral).sum(-1, keepdims=True)*lateral
                delta = left_bone - reflected
                shift = .25*delta*np.exp(-.5*(np.linalg.norm(delta, axis=-1, keepdims=True)/.2)**2)
                g[:, left] -= shift
                g[:, right] += shift - 2*(shift*lateral).sum(-1, keepdims=True)*lateral
            g[:, 7] = .5*(g[:, 5]+g[:, 8])
            g[:, 11] = .5*(g[:, 5]+g[:, 12])
            out[seg] += center(g-previous) @ rotation
    return out


def level_resting_pose(pose, rotation):
    """Gently remove roll and tilt from poses already close to standing or lying on a level surface."""
    p = center(pose) @ rotation.T
    valid = np.isfinite(p).all((1, 2))
    g = p[valid]
    torso = unit(g[:, 4] - g[:, 0])
    body = unit(g[:, 6] - g[:, [17, 20]].mean(1))
    vertical = np.array([0., 0., 1.])
    upright = np.clip((torso[:, 2] - .91)/.07, 0, 1) * np.clip((body[:, 2] - .85)/.10, 0, 1)
    lying = np.clip((.42 - abs(torso[:, 2]))/.23, 0, 1) * np.clip((.39 - abs(body[:, 2]))/.20, 0, 1)
    horizontal = torso.copy()
    horizontal[:, 2] = 0
    turn = .45*(upright[:, None]*np.cross(torso, vertical) + lying[:, None]*np.cross(torso, unit(horizontal)))
    # First-order rotation is small in both gated regimes.
    change = np.cross(turn[:, None], g)
    out = pose.copy()
    out[valid] += center(change) @ rotation
    return out


def preserve_trunk(pose, obs, keys, windows, reset):
    """Restore a portion of trunk shortening using only the same track's predicted trunk lengths."""
    out = pose.copy()
    for track in np.unique(obs[:, 1]):
        rows = np.flatnonzero(obs[:, 1] == track)
        frame = obs[rows, 0]
        sel = np.flatnonzero(keys[:, 1] == track)
        for seg in np.split(rows, np.flatnonzero((np.diff(frame) != 1) | reset[frame[1:]]) + 1):
            f = obs[seg, 0]
            use = sel[(keys[sel, 0] >= f[0]) & (keys[sel, 0] <= f[-1])]
            if not len(use):
                continue
            p = windows[use,-1]
            length = np.clip(np.percentile(np.linalg.norm(p[:,4]-p[:,0], axis=-1), 80), .40, .61)
            v = pose[seg,4]-pose[seg,0]
            shift = .7 * np.clip(length-np.linalg.norm(v, axis=-1), -.05, .07)[:,None]*unit(v)
            weights = np.array([0,.25,.50,.75,1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0])
            out[seg] += weights[None,:,None]*shift[:,None]
    return out


def crop_inputs(accumulated, boxes):
    """输入当前及前 3 帧累积的场内点云 [P,>=5]、本帧所有有效轨迹的原始框
    [K,6] (xmin,ymin,zmin,xmax,ymax,zmax)。点云前五列为 xyz、速度、功率。
    返回 points[K,3,200,5] 和采样前各框点数[K,3]，框顺序 22/30/38 cm。
    人物入选需当帧标准框至少 10 点，obs 所需总/动点数应在累积和采样前统计。
    """
    cloud = np.asarray(accumulated)
    boxes = np.asarray(boxes)
    if cloud.ndim != 2 or cloud.shape[1] < 5 or boxes.ndim != 2 or boxes.shape[1] != 6:
        raise ValueError("expected point cloud [P,>=5] and person boxes [K,6]")
    xyz = cloud[:, :3]
    lower, upper = boxes[:, :3], boxes[:, 3:]
    points = np.zeros((len(boxes), 3, 200, 5), np.float32)
    counts = np.zeros((len(boxes), 3), np.int64)
    if len(boxes) > 1:
        distance = box_distances(xyz, lower, upper, signed=True)
        nearest = distance.min(axis=1)
    for person in range(len(boxes)):
        for view, margin in enumerate((.22, .30, .38)):
            keep = ((xyz >= lower[person] - margin) & (xyz <= upper[person] + margin)).all(1)
            if len(boxes) > 1 and view != 1:
                keep &= distance[:, person] <= nearest + .05
            cropped = cloud[keep]
            n = counts[person, view] = len(cropped)
            if n:
                ids = np.linspace(0, n-1, 200).astype(int) if n >= 200 else np.arange(200) % n
                points[person, view] = cropped[ids, :5]
    return points, counts


def postprocess_pc(points, counts, obs, time_ns, reset, rotation, predictions):
    """points[N,3,200,5] 和 counts[N,3] 按观测行拼接，均来自 crop_inputs。
    obs[N,5] 为整数列：从 0 起的雷达帧序号、轨迹 ID、帧内人物槽位、当帧
    标准框总点数、当帧标准框动点数(tag≈1)。按帧排序，每轨迹每帧一行。
    time_ns[F] 为所有雷达帧的递增整数纳秒，reset[F] 标识上游历史重置；
    90–260 ms 范围外自动断窗。rotation[3,3] 从高位雷达旋转到重力坐标系。
    predictions 可以是 predict(points[3,16,200,5], mask[3,16,200]) 回调，或每窗
    一个高位雷达绝对坐标 COCO17 pose[3,16,1,17,3] 的序列。窗口按轨迹 ID、
    窗口末帧递增；reset 或轨迹中断后重新预热 19 帧。
    返回 keys[M,3]（帧、轨迹、槽位）及 poses[M,21,3]（高位雷达系 MoCap21）。
    """
    points, counts, obs = map(np.asarray, (points, counts, obs))
    time_ns, reset = np.asarray(time_ns), np.asarray(reset, dtype=bool).copy()
    rotation = np.asarray(rotation, dtype=np.float32)
    if (obs.ndim != 2 or obs.shape[1] != 5 or obs.dtype.kind not in "iu"
            or time_ns.ndim != 1 or time_ns.dtype.kind not in "iu" or reset.shape != time_ns.shape
            or counts.shape != (len(obs), 3) or points.shape != (len(obs), 3, 200, 5)):
        raise ValueError("invalid observation, time grid or crop dimensions")
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("expected finite high-radar to gravity rotation")
    time_ns = time_ns.astype(np.int64)
    obs = obs.astype(np.int64, copy=False)
    gap = np.diff(time_ns)
    if (np.any(gap <= 0) or np.any(obs[:, 0] >= len(time_ns)) or np.any(obs[:, 0] < 0)
            or np.any(np.diff(obs[:, 0]) < 0) or np.any(obs[:, 3] < 10)
            or np.any(obs[:, 4] < 0) or np.any(obs[:, 4] > obs[:, 3]) or np.any(counts < 0)
            or len(np.unique(obs[:, :2], axis=0)) != len(obs)
            or len(np.unique(obs[:, [0, 2]], axis=0)) != len(obs)):
        raise ValueError("invalid timestamps, person keys or point counts")
    reset[1:] |= (gap < 90_000_000) | (gap > 260_000_000)
    records = [dict(time_ns=int(t), window_reset=r, track_ids=[], track_keys={}, pose_indices=[],
                    poses_raw=[], dynamic_point_counts={}, total_point_counts={}) for t, r in zip(time_ns, reset)]
    for frame, track, slot, total, dynamic in obs:
        record = records[frame]
        record["track_ids"].append(slot)
        record["track_keys"][slot] = track
        record["total_point_counts"][slot] = total
        record["dynamic_point_counts"][slot] = dynamic

    raw = np.full((len(obs), 21, 3), np.nan, np.float32)
    ends, fused, disagreements = [], [], []
    cached = None if callable(predictions) else iter(predictions)
    missing = object()
    for segment in segments(obs, reset):
        for end in range(18, len(segment)):
            rows = segment[end-15:end+1]
            if cached is None:
                batch = np.ascontiguousarray(points[rows].transpose(1, 0, 2, 3), dtype=np.float32)
                mask = np.ascontiguousarray(np.broadcast_to((counts[rows].T > 0)[:, :, None], batch.shape[:3]))
                output = predictions(batch, mask)
            else:
                output = next(cached, missing)
                if output is missing:
                    raise ValueError("missing three-crop output for a mature window")
            output = np.asarray(output, dtype=np.float32)
            if output.shape != (3, 16, 1, 17, 3) or not np.isfinite(output).all():
                raise ValueError("expected finite COCO17 pose [3,16,1,17,3]")
            views = mocap(output[:, :, 0])
            mean = views.mean(0)
            fused.append(mean)
            disagreements.append(np.linalg.norm(center(views) - center(mean)[None], axis=-1).mean((0, 2)))
            row = rows[-1]
            ends.append(row)
            frame, _, slot, total, dynamic = obs[row]
            if total >= KEEPER_PARAMS["min_total"] and dynamic >= KEEPER_PARAMS["min_dynamic"]:
                raw[row] = views[1, -1]
                records[frame]["pose_indices"].append(slot)
                records[frame]["poses_raw"].append(raw[row])
    if cached is not None and next(cached, missing) is not missing:
        raise ValueError("extra three-crop outputs after the last mature window")
    if not ends:
        return obs[:0, :3], raw[:0]
    keeper_pose_records(records, rotation, np.zeros(3, np.float32))
    kept = np.full_like(raw, np.nan)
    positions = {(frame, slot): i for i, (frame, _, slot, *_) in enumerate(obs)}
    for frame, record in enumerate(records):
        for slot, pose in zip(record["pose_track_ids"], record["poses"]):
            kept[positions[frame, slot]] = pose
    keys = obs[ends, :2]
    windows = np.stack(fused)
    refined = trajectory(obs, time_ns, reset, keys, windows, kept, raw, np.stack(disagreements), strength=1.)
    refined = posture_smoothing(refined, obs, reset, rotation, windows, keys)
    refined = level_resting_pose(refined, rotation)
    refined = preserve_trunk(refined, obs, keys, windows, reset)
    valid = np.isfinite(kept).all((1, 2))
    return obs[valid, :3], refined[valid]
