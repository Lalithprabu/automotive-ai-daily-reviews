"""Synthetic vision-centric 4D occupancy world (a toy stand-in for nuScenes / OpenOccupancy / Cam4DOcc).

World: a two-lane urban road (right-hand traffic) with an optional four-way intersection, parking lanes,
sidewalks, building blocks, poles; moving and parked vehicles, pedestrians. The ego car drives north in the
northbound lane at constant speed. Everything is expressed in the CURRENT ego frame (t0), as UniCORN does
("lifted into voxel space and aligned to the current ego frame").

Grid: G x G BEV cells of CELL metres centred on the ego (x right, y forward; row 0 = far front).
Time: keyframes every DT = 0.5 s (nuScenes rate). History = 4 frames (-1.5 .. 0 s); future = 0.5 .. 2.0 s.

Classes (Cam4DOcc convention):
    GMO  general movable objects: vehicles (moving AND parked) and pedestrians
    GSO  general static objects: buildings, poles/barriers

Observations ("camera-lifted" BEV evidence, my construction): 360-degree multi-view cameras are emulated by a
ray-cast from the ego position at each history time (occluded cells unobserved) plus monocular depth noise that
smears each visible surface along its viewing ray (sigma grows with range), random missed detections and a little
class confusion. Channels: [occupied evidence, observed-free, vehicle, pedestrian, structure].
Parked and moving vehicles look identical in a single frame: only history separates them.
"""
from __future__ import annotations

import math

import numpy as np

G = 48                      # BEV grid cells per side
CELL = 1.0                  # metres per cell
HALF = G * CELL / 2         # 24 m
DT = 0.5                    # keyframe interval (s)
HIST = 4                    # history frames: -1.5, -1.0, -0.5, 0.0
FUT = 4                     # future frames: 0.5, 1.0, 1.5, 2.0
T_HIST = np.array([-1.5, -1.0, -0.5, 0.0])
T_FUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0])          # label frames: current + 4 future
OBS_CH = 5
LANE = 1.75                 # lane-centre offset (m)
ROAD = 3.5                  # half-width of the carriageway
PARK_X = 4.5                # parked-car centre line
WALK_X = 7.0                # sidewalk centre line
BLD_X = 9.5                 # building line
VEH = (4.5, 1.9)            # vehicle length, width (m)
PED = (0.7, 0.7)

KIND_VEH, KIND_PED = 0, 1


# ---------------------------------------------------------------------------------------------- paths
def turtle_path(x0, y0, heading, segments, ds=0.1):
    """Dense polyline from a start pose and segments [('S', length) | ('L'/'R', radius)] (quarter turns).
    Returns (N, 3) array of x, y, heading and the cumulative arc length (N,)."""
    pts = [(x0, y0, heading)]
    x, y, h = x0, y0, heading
    for kind, val in segments:
        if kind == "S":
            n = max(int(val / ds), 1)
            for _ in range(n):
                x += ds * math.cos(h)
                y += ds * math.sin(h)
                pts.append((x, y, h))
        else:
            sgn = 1.0 if kind == "L" else -1.0
            n = max(int(val * math.pi / 2 / ds), 1)
            dh = sgn * (math.pi / 2) / n
            for _ in range(n):
                h += dh
                x += val * abs(dh) * math.cos(h - dh / 2)
                y += val * abs(dh) * math.sin(h - dh / 2)
                pts.append((x, y, h))
    P = np.array(pts)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1])))])
    return P, s


def speed_profile(kind, v0, rng, t_lo, t_hi):
    """Returns a function t -> (v, s) with s = arc length travelled since t_lo (numerical integration)."""
    tt = np.arange(t_lo, t_hi + 1e-9, 0.02)
    if kind == "cruise":
        v = np.full_like(tt, v0)
    elif kind == "brake":                       # brake to a stop starting at tb
        tb, a = rng.uniform(t_lo + 0.3, min(t_hi, 1.5)), rng.uniform(2.0, 4.5)
        v = np.clip(v0 - a * np.clip(tt - tb, 0, None), 0, None)
    elif kind == "start":                       # stopped, then pulls away at ts
        ts, a = rng.uniform(t_lo + 0.3, min(t_hi, 1.5)), rng.uniform(1.5, 3.0)
        v = np.clip(a * np.clip(tt - ts, 0, None), 0, v0)
    elif kind == "stopped":
        v = np.zeros_like(tt)
    else:
        raise ValueError(kind)
    s = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tt))])
    return tt, v, s


class Agent:
    """A rigid agent following a polyline with a speed profile. pose(t) -> x, y, heading, speed (world frame)."""

    def __init__(self, kind, path, s_path, tt, v, s, s_start, size, behaviour):
        self.kind, self.P, self.sp, self.tt, self.v, self.s = kind, path, s_path, tt, v, s
        self.s0, self.size, self.behaviour = s_start, size, behaviour

    def pose(self, t):
        t = np.atleast_1d(t)
        s = self.s0 + np.interp(t, self.tt, self.s)
        v = np.interp(t, self.tt, self.v)
        x = np.interp(s, self.sp, self.P[:, 0])
        y = np.interp(s, self.sp, self.P[:, 1])
        h = np.interp(s, self.sp, np.unwrap(self.P[:, 2]))
        return x, y, h, v


# ---------------------------------------------------------------------------------------------- scenes
def make_scene(rng, t_lo=-2.0, t_hi=2.5, ego_speed=None, y_span=None, inter=None, density=1.0):
    """World-frame scene. Ego starts at world (LANE, 0) at t = 0 and drives north at ego_speed.
    t_lo/t_hi: time range the agents must cover (a long range for the video episode)."""
    ve = rng.uniform(0.0, 10.0) if ego_speed is None else ego_speed
    y_lo, y_hi = (-HALF - 15 + ve * t_lo, HALF + 15 + ve * t_hi) if y_span is None else y_span
    has_inter = (rng.random() < 0.6) if inter is None else inter is not False
    Y0 = (rng.uniform(-8, 20) if inter is None or inter is True else float(inter)) if has_inter else None
    sc = dict(ve=ve, Y0=Y0, statics=[], agents=[], t_lo=t_lo, t_hi=t_hi)

    def in_cross(y, margin):
        return Y0 is not None and abs(y - Y0) < margin

    # --- static structure (GSO): building blocks beyond the sidewalk, poles at the kerb
    for side in (-1, 1):
        y = y_lo
        while y < y_hi:
            L = rng.uniform(6, 18)
            if not in_cross(y + L / 2, BLD_X + L / 2):
                depth = rng.uniform(4, 12)
                sc["statics"].append((side * (BLD_X + depth / 2), y + L / 2, depth, L))
            y += L + rng.uniform(1.0, 6.0)
        y = y_lo
        while y < y_hi:
            y += rng.uniform(7, 16)
            if not in_cross(y, BLD_X):
                sc["statics"].append((side * 5.9, y, 0.6, 0.6))
    if Y0 is not None:                                   # building corners along the cross road are covered above
        for side in (-1, 1):
            for xs in (-1, 1):
                if rng.random() < 0.5:
                    sc["statics"].append((xs * rng.uniform(13, 22), Y0 + side * rng.uniform(11, 16), 6.0, 4.0))

    T = (t_lo, t_hi)

    def add(kind, x0, y0, h0, segs, beh, v0, size):
        P, sp = turtle_path(x0, y0, h0, segs)
        tt, v, s = speed_profile(beh, v0, rng, *T)
        sc["agents"].append(Agent(kind, P, sp, tt, v, s, 0.0, size, beh))

    def lane_beh():
        return rng.choice(["cruise", "cruise", "brake", "start", "stopped"], p=[0.35, 0.15, 0.25, 0.15, 0.10])

    span = y_hi - y_lo
    # --- parked vehicles (GMO but never move)
    for side in (-1, 1):
        y = y_lo + rng.uniform(0, 8)
        while y < y_hi:
            if rng.random() < 0.45 * density and not in_cross(y, 12):
                add(KIND_VEH, side * PARK_X, y, math.pi / 2, [("S", 1.0)], "stopped", 0.0, VEH)
            y += rng.uniform(5.5, 9)
    # --- northbound (ego lane) traffic ahead and behind: keep the ego's lane clear of overlaps
    n_nb = rng.poisson(1.0 * density * span / 60)
    for _ in range(n_nb):
        ahead = rng.random() < 0.6
        if ahead:
            y0 = rng.uniform(8 + ve * (t_hi - t_lo) * 0.5, y_hi)
            v0 = rng.uniform(ve + 1.0, ve + 5.0)
            beh = "cruise"
        else:
            y0 = rng.uniform(y_lo, -8)
            v0 = rng.uniform(max(ve - 4.0, 0.5), max(ve - 0.5, 0.6))
            beh = "cruise"
        segs = [("S", 200.0)]
        if Y0 is not None and ahead and rng.random() < 0.5 and y0 < Y0 - 6:
            turn = rng.choice(["L", "R"])
            R = 5.25 if turn == "L" else 3.5
            pre = (Y0 - (3.5 if turn == "L" else 1.75 + R)) - (y0 - v0 * (0 - t_lo))
            if pre > 0:
                segs = [("S", pre), (turn, R), ("S", 200.0)]
                beh = "cruise"
        add(KIND_VEH, LANE, y0 - v0 * (0 - t_lo), math.pi / 2, segs, beh, v0, VEH)
    # --- southbound (oncoming) traffic
    n_sb = rng.poisson(1.6 * density * span / 60)
    for _ in range(n_sb):
        y0 = rng.uniform(y_lo, y_hi)
        v0 = rng.uniform(3, 12)
        beh = lane_beh()
        segs = [("S", 300.0)]
        if Y0 is not None and y0 > Y0 + 6 and rng.random() < 0.35 and beh in ("cruise",):
            turn = rng.choice(["L", "R"])
            R = 5.25 if turn == "L" else 3.5
            start_y = y0 + v0 * (0 - t_lo)
            pre = start_y - (Y0 + (3.5 if turn == "L" else 1.75 + R))
            if pre > 0:
                segs = [("S", pre), (turn, R), ("S", 200.0)]
        start_y = y0 + v0 * (0 - t_lo) if beh == "cruise" else y0
        add(KIND_VEH, -LANE, start_y, -math.pi / 2, segs, beh, v0, VEH)
    # --- cross traffic
    if Y0 is not None:
        for _ in range(rng.poisson(1.6 * density)):
            east = rng.random() < 0.5
            lane_y = Y0 - LANE if east else Y0 + LANE
            beh = rng.choice(["cruise", "brake", "stopped", "start"], p=[0.35, 0.3, 0.2, 0.15])
            v0 = rng.uniform(3, 11)
            if beh == "brake":                           # comes to rest before the stop line
                x_stop = -(ROAD + 1.5 + VEH[0] / 2) if east else (ROAD + 1.5 + VEH[0] / 2)
                x0 = x_stop + (-1 if east else 1) * rng.uniform(8, 30)
            elif beh in ("stopped", "start"):
                x0 = (-1 if east else 1) * (ROAD + 2 + VEH[0] / 2 + rng.choice([0.0, 6.5, 13.0]))
            else:
                x0 = (-1 if east else 1) * rng.uniform(5, 40) + (-1 if east else 1) * v0 * (0 - t_lo)
            add(KIND_VEH, x0, lane_y, 0.0 if east else math.pi, [("S", 300.0)], beh, v0, VEH)
    # --- turning vehicles: timed so the turn starts at a random t_turn inside the scene's time range
    if Y0 is not None:
        for _ in range(rng.poisson(2.5 * density * (t_hi - t_lo) / 4.5)):
            v0 = rng.uniform(3.0, 7.0)
            t_turn = rng.uniform(t_lo + 1.0, t_hi - 1.0)
            turn = rng.choice(["L", "R"])
            R = 5.25 if turn == "L" else 3.5
            if rng.random() < 0.7:                       # oncoming (southbound) vehicle
                y_entry = Y0 + (3.5 if turn == "L" else 1.75 + R)
                start = y_entry + v0 * (t_turn - t_lo)
                add(KIND_VEH, -LANE, start, -math.pi / 2, [("S", v0 * (t_turn - t_lo)), (turn, R), ("S", 200.0)],
                    "cruise", v0, VEH)
            else:                                        # vehicle ahead of the ego in its lane
                y_entry = Y0 - (3.5 if turn == "L" else 1.75 + R)
                if y_entry - ve * t_turn < 9:            # would be inside / behind the ego: skip
                    continue
                v0 = max(v0, ve + 1.0)
                start = y_entry - v0 * (t_turn - t_lo)
                add(KIND_VEH, LANE, start, math.pi / 2, [("S", v0 * (t_turn - t_lo)), (turn, R), ("S", 200.0)],
                    "cruise", v0, VEH)
    # --- pedestrians on the sidewalks, and crossing at the crosswalk
    for _ in range(rng.poisson(2.0 * density * span / 60)):
        side = rng.choice([-1, 1])
        y0 = rng.uniform(y_lo, y_hi)
        beh = rng.choice(["cruise", "stopped", "start", "brake"], p=[0.6, 0.2, 0.1, 0.1])
        v0 = rng.uniform(0.9, 1.7)
        north = rng.random() < 0.5
        add(KIND_PED, side * WALK_X + rng.uniform(-0.8, 0.8), y0, math.pi / 2 if north else -math.pi / 2,
            [("S", 300.0)], beh, v0, PED)
    if Y0 is not None:
        for _ in range(rng.poisson(0.8 * density)):
            west_to_east = rng.random() < 0.5
            beh = rng.choice(["cruise", "start"], p=[0.5, 0.5])
            v0 = rng.uniform(1.0, 1.7)
            x0 = (-1 if west_to_east else 1) * rng.uniform(WALK_X - 1, WALK_X + 1)
            if beh == "cruise":
                x0 += (-1 if west_to_east else 1) * v0 * rng.uniform(0, 3)
            add(KIND_PED, x0, Y0 - ROAD - 2.0, 0.0 if west_to_east else math.pi, [("S", 300.0)], beh, v0, PED)
    return sc


# ---------------------------------------------------------------------------------------------- rasterisation
_CX = (np.arange(G) + 0.5) * CELL - HALF                 # cell-centre x (m), columns
_CY = HALF - (np.arange(G) + 0.5) * CELL                 # cell-centre y (m), rows (row 0 = front)


def world_to_frame(x, y, sc, t0):
    """World -> ego frame at t0 (ego at the origin, heading north)."""
    return x - LANE, y - sc["ve"] * t0


def to_cell(xf, yf):
    c = np.floor((xf + HALF) / CELL).astype(int)
    r = np.floor((HALF - yf) / CELL).astype(int)
    return r, c


def raster_rect(grid, xc, yc, h, size, value=1):
    """Fill the cells covered by a rotated rectangle (centre, heading, (length, width)) in a (G, G) array."""
    L, W = size
    u = np.arange(-L / 2 + 0.125, L / 2, 0.25)
    w = np.arange(-W / 2 + 0.125, W / 2, 0.25)
    U, V = np.meshgrid(u, w)
    ch, sh = math.cos(h), math.sin(h)
    X = xc + U * ch - V * sh
    Y = yc + U * sh + V * ch
    r, c = to_cell(X.ravel(), Y.ravel())
    ok = (r >= 0) & (r < G) & (c >= 0) & (c < G)
    grid[r[ok], c[ok]] = value


def frame_state(sc, t, t0):
    """Ground truth at time t in the ego frame of t0.
    Returns dict: gmo (G,G) bool, gso (G,G) bool, cls (G,G) int8 (0 empty, 1 vehicle, 2 pedestrian, 3 structure),
    flow (2, G, G) float32 (forward displacement over DT, in cells: d_col, d_row) on GMO cells,
    agents: list of (x_f, y_f, heading, speed, kind) in the t0 frame."""
    cls = np.zeros((G, G), np.int8)
    flow = np.zeros((2, G, G), np.float32)
    for (x, y, dx, dy) in sc["statics"]:
        xf, yf = world_to_frame(x, y, sc, t0)
        if abs(xf) - dx / 2 > HALF + 1 or abs(yf) - dy / 2 > HALF + 1:
            continue
        raster_rect(cls, xf, yf, 0.0, (dx, dy), 3)
    agents = []
    for a in sc["agents"]:
        x, y, h, v = (q[0] for q in a.pose(t))
        xf, yf = world_to_frame(x, y, sc, t0)
        agents.append((xf, yf, h, v, a.kind))
        if abs(xf) > HALF + 4 or abs(yf) > HALF + 4:
            continue
        m = np.zeros((G, G), np.int8)
        raster_rect(m, xf, yf, h, a.size, 1)
        x2, y2, _, _ = (q[0] for q in a.pose(t + DT))
        sel = m.astype(bool) & (cls != 3)
        cls[sel] = 1 if a.kind == KIND_VEH else 2
        flow[0][sel] = (x2 - x) / CELL
        flow[1][sel] = -(y2 - y) / CELL
    gmo = (cls == 1) | (cls == 2)
    return dict(gmo=gmo, gso=cls == 3, cls=cls, flow=flow * gmo, agents=agents)


# ---------------------------------------------------------------------------------------------- observation
_RAY_F = np.linspace(0.0, 1.0, 40, endpoint=False)[1:]


def visibility(occ, ex, ey):
    """Cells visible from the ego position (ex, ey) (frame metres): a ray to each cell centre must not pass
    through another occupied cell. occ (G, G) bool -> (G, G) bool."""
    CX, CY = np.meshgrid(_CX, _CY)
    PX = ex + (CX[None] - ex) * _RAY_F[:, None, None]
    PY = ey + (CY[None] - ey) * _RAY_F[:, None, None]
    r, c = to_cell(PX, PY)
    r, c = np.clip(r, 0, G - 1), np.clip(c, 0, G - 1)
    rr, cc = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    own = (r == rr[None]) & (c == cc[None])
    blocked = (occ[r, c] & ~own).any(0)
    return ~blocked


def observe(sc, t, t0, rng, depth_sigma=0.07, p_miss=0.12, p_confuse=0.05):
    """Camera-lifted BEV evidence at history time t, aligned to the ego frame of t0. -> (OBS_CH, G, G) float32."""
    st = frame_state(sc, t, t0)
    occ = st["cls"] > 0
    ex, ey = 0.0, sc["ve"] * (t - t0)
    vis = visibility(occ, ex, ey)
    out = np.zeros((OBS_CH, G, G), np.float32)
    out[1] = (vis & ~occ).astype(np.float32)
    rr, cc = np.nonzero(vis & occ)
    for r, c in zip(rr, cc):
        xm, ym = _CX[c], _CY[r]
        rng_m = math.hypot(xm - ex, ym - ey) + 1e-6
        if rng.random() < p_miss * rng_m / HALF:
            continue
        k = int(st["cls"][r, c])
        if rng.random() < p_confuse:
            k = int(rng.integers(1, 4))
        # monocular depth noise: 4 samples along the viewing ray at range * (1 + eps)
        eps = rng.normal(0, depth_sigma, 4)
        f = 1 + eps
        r2, c2 = to_cell(ex + (xm - ex) * f, ey + (ym - ey) * f)
        ok = (r2 >= 0) & (r2 < G) & (c2 >= 0) & (c2 < G)
        np.add.at(out[0], (r2[ok], c2[ok]), 0.25)
        np.add.at(out[1 + k], (r2[ok], c2[ok]), 0.25)
    out[0] = np.clip(out[0], 0, 1)
    out[2:] = np.clip(out[2:], 0, 1)
    out[1] = np.clip(out[1] - out[0], 0, 1)
    return out


def sample(sc, t0, rng):
    """One training sample at reference time t0: history observations + current/future labels."""
    obs = np.stack([observe(sc, t0 + dt, t0, rng) for dt in T_HIST])                    # (HIST, C, G, G)
    states = [frame_state(sc, t0 + dt, t0) for dt in T_FUT]
    gmo = np.stack([s["gmo"] for s in states])                                          # (5, G, G)
    gso = np.stack([s["gso"] for s in states])
    flow = np.stack([s["flow"] for s in states[:FUT]])                                  # (4, 2, G, G)
    return dict(obs=obs.astype(np.float16), gmo=gmo, gso=gso, flow=flow.astype(np.float16), states=states)
