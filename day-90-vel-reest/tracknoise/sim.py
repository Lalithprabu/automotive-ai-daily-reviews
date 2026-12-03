"""Synthetic intersection traffic with WOMD-like layout (10 Hz, 1.1 s history, 8 s future).

Everything here is MY construction (the paper uses the Waymo Open Motion Dataset, which I cannot download here).
Each scene: two crossing roads (2 lanes per direction, random angle), lane-following vehicles that cruise, accelerate,
brake to a stop, turn left/right or change lane, plus pedestrians crossing or walking along the road. The ego (SDC) is
agent 0 and is never corrupted.

Arrays follow the MTR / repo layout so the ported noise model applies unchanged:
    trajs  (S, N, T, 10)  [x, y, z, length, width, height, heading, vx, vy, valid]   T = 11 + 80 = 91 frames
    types  (S, N)         0 vehicle, 1 pedestrian, -1 padding
    poly   (S, P, M, 4)   lane polylines [x, y, dir_x, dir_y], M points at 1 m spacing; poly_mask (S, P, M)
    target (S, 4)         indices of agents to predict (-1 = none)
"""
from __future__ import annotations

import numpy as np

DT = 0.1
T_HIST, T_FUT = 11, 80            # t = -1.0 .. 0.0 s (11 frames, index 10 = "now"), then +0.1 .. +8.0 s
T_ALL = T_HIST + T_FUT
N_MAX, P_MAX, M_PTS = 14, 200, 10
LANE_W = 3.5
FINE = 5                          # integrate at 50 Hz, then subsample to 10 Hz


def _rot(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _resample(pts, step):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    q = np.arange(0, s[-1], step)
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], 1)


def _bezier(p0, p1, p2, n=30):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


class Intersection:
    """Two roads crossing at the origin. lanes[(road, dir, lane)] = (entry polyline, exit polyline)."""

    def __init__(self, rng, half_len=90.0, box=11.0, exit_len=220.0):
        a0 = rng.uniform(-np.pi, np.pi)
        self.u = [np.array([np.cos(a0), np.sin(a0)])]
        self.u.append(_rot(self.u[0], rng.uniform(np.deg2rad(65), np.deg2rad(115))))
        self.box, self.half = box, half_len
        self.entry, self.exit, self.connect = {}, {}, {}
        for r in (0, 1):
            for d in (+1, -1):
                fwd = d * self.u[r]
                right = _rot(fwd, -np.pi / 2)
                for l in (0, 1):
                    off = right * (LANE_W / 2 + LANE_W * l)
                    self.entry[(r, d, l)] = np.stack([off + fwd * s for s in np.arange(-half_len, -box + 1e-6, 1.0)])
                    self.exit[(r, d, l)] = np.stack([off + fwd * s for s in np.arange(box, exit_len + 1e-6, 1.0)])
        for (r, d, l), ent in self.entry.items():
            fwd = d * self.u[r]
            o = 1 - r
            for turn, l_req in (("left", 0), ("right", 1)):
                if l != l_req:
                    continue
                # exit direction: rotate travel direction by +-90 deg and pick the matching direction of the other road
                want = _rot(fwd, np.pi / 2 if turn == "left" else -np.pi / 2)
                d2 = +1 if np.dot(want, self.u[o]) > 0 else -1
                ex = self.exit[(o, d2, l)]
                p0, p2 = ent[-1], ex[0]
                # control point: intersection of the entry and exit lines
                A = np.stack([fwd, -d2 * self.u[o]], 1)
                tt = np.linalg.solve(A, p2 - p0)
                self.connect[(r, d, l, turn)] = (_bezier(p0, p0 + fwd * tt[0], p2), (o, d2, l))

    def path(self, r, d, l, maneuver):
        ent = self.entry[(r, d, l)]
        if maneuver == "straight":
            mid = np.stack([ent[-1], self.exit[(r, d, l)][0]])
            pts = np.concatenate([ent, mid, self.exit[(r, d, l)]])
        else:
            curve, key = self.connect[(r, d, l, maneuver)]
            pts = np.concatenate([ent, curve, self.exit[key]])
        return _resample(pts, 0.25)

    def polylines(self):
        """Lane centerlines cut into M_PTS-point pieces at 1 m spacing (MTR-style map tokens)."""
        lines = []
        for k in self.entry:
            lines.append(self.entry[k])
            lines.append(self.exit[k][: int(self.half - self.box)])          # map tokens only within ~90 m
            lines.append(_resample(np.stack([self.entry[k][-1], self.exit[k][0]]), 1.0))
        for curve, _ in self.connect.values():
            lines.append(_resample(curve, 1.0))
        out = []
        for ln in lines:
            ln = _resample(ln, 1.0) if len(ln) > 1 else ln
            for i in range(0, len(ln) - 1, M_PTS - 1):
                seg = ln[i:i + M_PTS]
                if len(seg) < 2:
                    continue
                dirs = np.diff(seg, axis=0, append=seg[-1:] + (seg[-1:] - seg[-2:-1]))
                dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
                pad = np.zeros((M_PTS, 4), np.float32)
                pad[:len(seg), :2], pad[:len(seg), 2:] = seg, dirs
                out.append((pad, len(seg)))
        return out


def _speed_profile(rng, t, kind, v0):
    """Piecewise-constant acceleration with one maneuver onset te (can fall inside the 1 s history)."""
    te = rng.uniform(-1.0, 5.0)
    a_pre = rng.normal(0, 0.25)
    if kind == "cruise":
        a_post = rng.normal(0, 0.2)
    elif kind == "accel":
        a_post = rng.uniform(0.8, 2.5)
    elif kind == "brake":
        a_post = -rng.uniform(1.5, 4.5)
    else:                                   # "start" from rest
        a_post, a_pre = rng.uniform(1.0, 2.5), 0.0
    a = np.where(t < te, a_pre, a_post)
    v = np.empty_like(t)
    v[0] = v0
    for i in range(1, len(t)):
        v[i] = np.clip(v[i - 1] + a[i - 1] * (t[i] - t[i - 1]), 0.0, 19.0)
    return v


def _vehicle(rng, X, t, ego=False):
    r, d = int(rng.integers(2)), int(rng.choice([1, -1]))
    man = "straight" if ego else rng.choice(["straight", "left", "right"], p=[0.55, 0.22, 0.23])
    l = 0 if man == "left" else 1 if man == "right" else int(rng.integers(2))
    path = X.path(r, d, l, man)
    kind = rng.choice(["cruise", "accel", "brake", "start"], p=[0.35, 0.2, 0.33, 0.12])
    v0 = 0.0 if kind == "start" else rng.uniform(2.0, 15.0)
    v = _speed_profile(rng, t, kind, v0)
    s = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    s_now = np.interp(0.0, t, s)
    start = (rng.uniform(-55, 15) if not ego else rng.uniform(-35, -12)) + len(X.entry[(r, d, l)]) * 1.0
    s = s - s_now + start
    s = np.clip(s, 0, (len(path) - 1) * 0.25)
    idx = s / 0.25
    xy = np.stack([np.interp(idx, np.arange(len(path)), path[:, k]) for k in (0, 1)], 1)
    if man == "straight" and not ego and rng.random() < 0.25:            # lane change, smooth cosine ramp
        tlc, dur = rng.uniform(-1.5, 4.0), rng.uniform(2.5, 4.0)
        frac = np.clip((t - tlc) / dur, 0, 1)
        ramp = 0.5 - 0.5 * np.cos(np.pi * frac)
        fwd = d * X.u[r]
        right = _rot(fwd, -np.pi / 2)
        xy = xy + (right * (-LANE_W if l == 1 else LANE_W))[None] * ramp[:, None]
    return xy, (4.6, 1.9), 0


def _pedestrian(rng, X, t):
    r = int(rng.integers(2))
    side = rng.choice([1, -1])
    if rng.random() < 0.6:   # crossing road r near the box
        along = X.u[r] * rng.choice([1, -1]) * rng.uniform(X.box + 1, X.box + 5)
        p0 = along + _rot(X.u[r], np.pi / 2) * side * 9.0
        heading0 = np.arctan2(*(-_rot(X.u[r], np.pi / 2) * side)[::-1])
    else:                    # walking along the sidewalk
        p0 = _rot(X.u[r], np.pi / 2) * side * 9.0 + X.u[r] * rng.uniform(-40, 40)
        hd = X.u[r] * rng.choice([1, -1])
        heading0 = np.arctan2(hd[1], hd[0])
    v = np.full_like(t, rng.uniform(0.8, 1.9))
    if rng.random() < 0.3:   # stop / go event
        te = rng.uniform(-1, 5)
        v = np.where(t < te, v, rng.choice([0.0, 2.2]))
    turn = rng.normal(0, 0.08)
    hd = heading0 + turn * (t - t[0]) + 0.05 * np.sin(0.7 * t)
    step = np.stack([np.cos(hd), np.sin(hd)], 1) * (v * np.r_[np.diff(t), DT / FINE])[:, None]
    xy = p0 + np.cumsum(step, 0)
    xy = xy - xy[np.argmin(np.abs(t))] + p0 + rng.normal(0, 1.0, 2)
    return xy, (0.6, 0.6), 1


def make_scene(rng):
    X = Intersection(rng)
    t = np.arange(-10 * FINE, 80 * FINE + 1) * DT / FINE          # 50 Hz grid, t = -1.0 .. 8.0
    n_veh, n_ped = int(rng.integers(6, 11)), int(rng.integers(0, 4))
    agents = [_vehicle(rng, X, t, ego=True)] + [_vehicle(rng, X, t) for _ in range(n_veh)] + \
             [_pedestrian(rng, X, t) for _ in range(n_ped)]
    trajs = np.zeros((N_MAX, T_ALL, 10), np.float32)
    types = np.full(N_MAX, -1, np.int64)
    for i, (xy, (L, W), typ) in enumerate(agents[:N_MAX]):
        vel = np.gradient(xy, t, axis=0)                              # smooth "offline-refined" velocity
        sp = np.linalg.norm(vel, axis=1)
        hd = np.arctan2(vel[:, 1], vel[:, 0])
        # stationary agents keep their last moving heading (or lane direction)
        for k in range(1, len(hd)):
            if sp[k] < 0.2:
                hd[k] = hd[k - 1]
        if sp[0] < 0.2:
            mv = np.where(sp >= 0.2)[0]
            hd[: (mv[0] if len(mv) else len(hd))] = hd[mv[0]] if len(mv) else 0.0
        sub = slice(None, None, FINE)
        trajs[i, :, 0:2] = xy[sub]
        trajs[i, :, 3:6] = (L, W, 1.6 if typ == 0 else 1.7)
        trajs[i, :, 6] = hd[sub]
        trajs[i, :, 7:9] = vel[sub]
        trajs[i, :, 9] = 1.0
        types[i] = typ
    # targets: up to 4 non-ego agents within 50 m of the ego at t = 0 (pedestrians favoured, like WOMD's mix)
    cand = [i for i in range(1, len(agents[:N_MAX]))
            if np.linalg.norm(trajs[i, T_HIST - 1, :2] - trajs[0, T_HIST - 1, :2]) < 50]
    rng.shuffle(cand)
    cand = sorted(cand, key=lambda i: -types[i])[:4] if rng.random() < 0.5 else cand[:4]
    target = np.full(4, -1, np.int64)
    target[:len(cand)] = cand
    pl = X.polylines()
    poly = np.zeros((P_MAX, M_PTS, 4), np.float32)
    pmask = np.zeros((P_MAX, M_PTS), bool)
    for j, (p, n) in enumerate(pl[:P_MAX]):
        poly[j], pmask[j, :n] = p, True
    return trajs, types, poly, pmask, target


def make_split(n, seed):
    rng = np.random.default_rng(seed)
    out = [make_scene(rng) for _ in range(n)]
    return {k: np.stack([o[i] for o in out]) for i, k in enumerate(["trajs", "types", "poly", "pmask", "target"])}
