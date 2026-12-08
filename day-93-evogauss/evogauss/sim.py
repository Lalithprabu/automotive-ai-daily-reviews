"""Synthetic urban driving world for a toy EvoGauss (Gaussian-evolution occupancy world model).

World (my construction):
    * a north-south road (|x| < 7 m): southbound lane x = -1.75, northbound (ego) lane x = +1.75,
      parking lanes x = +-5.25; sidewalks 7 < |x| < 10; walls at |x| ~ 11.5 (with driveways); poles at |x| = 7.6
    * in 60 % of scenes an intersection at y = y_int with an east-west road, traffic signals (NS / EW phases),
      a crosswalk south of it, right-turners from the ego lane and left-turners from the oncoming lane
    * vehicles follow IDM in their lane (signals act as virtual stopped obstacles), pedestrians walk sidewalks
      or cross at the crosswalk during the NS-red phase; the ego drives north in its lane with IDM too

Frames: everything is expressed in the ego frame at a reference time t_ref (origin = ego position, north up).
The ego heading is always north, so the frame change is a translation.

    history  T_HIST = (-1.0, -0.5, 0.0) s      perception at each history time
    future   T_FUT  = (0.5, 1.0, ..., 3.0) s   GT occupancy (3 classes) + ego positions; metrics at 1 / 2 / 3 s

Perception ("semantic Gaussians", the stand-in for the paper's camera-LiDAR perception head):
    an angular z-buffer from the ego decides which objects are seen; each detected object emits 2D Gaussians on a
    fixed body-frame lattice (car 4 x 2, truck 7 x 2, pedestrian 1, wall chunk 2, pole 1) with sensor noise.
    sensor = "fusion": LiDAR-grade geometry (cm-level noise, detects anything with ~4 % of its outline visible)
    sensor = "camera": monocular depth error grows with range (5 % along the ray), shape/heading noise, misses
                        weakly visible and distant objects.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

G = 48                                   # grid cells per side (1 m cells, 48 m x 48 m)
HALF = G / 2
CLASSES = ("vehicle", "pedestrian", "structure")
NC = len(CLASSES)
T_HIST = (-1.0, -0.5, 0.0)
T_FUT = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
NMAX = 224                               # max Gaussians per scene (padded)
SIGMA = 0.55                             # render std of every Gaussian (m)
DT = 0.05
LANE_N, LANE_S, PARK = 1.75, -1.75, 5.25

# cell centres (row 0 = north edge); used by the numpy renderer
_ys = HALF - (np.arange(G) + 0.5)
_xs = -HALF + (np.arange(G) + 0.5)
CX, CY = np.meshgrid(_xs, _ys)            # (G, G)


# ------------------------------------------------------------------------------------------------- paths
class Path:
    """Dense polyline parametrised by arclength s -> (x, y, heading)."""

    def __init__(self, pts):
        pts = np.asarray(pts, float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.p = pts
        d = np.diff(pts, axis=0)
        h = np.arctan2(d[:, 1], d[:, 0])
        self.h = np.unwrap(np.concatenate([h, h[-1:]]))

    def __call__(self, s):
        s = np.asarray(s, float)
        x = np.interp(s, self.s, self.p[:, 0], left=np.nan, right=np.nan)
        y = np.interp(s, self.s, self.p[:, 1], left=np.nan, right=np.nan)
        # extrapolate linearly outside the polyline
        for side, idx in ((s < 0, 0), (s > self.s[-1], -1)):
            if np.any(side):
                ds = s[side] - self.s[idx]
                x[side] = self.p[idx, 0] + ds * math.cos(self.h[idx])
                y[side] = self.p[idx, 1] + ds * math.sin(self.h[idx])
        h = np.interp(s, self.s, self.h)
        return x, y, h


def straight(x0, y0, heading, length=400.0):
    return Path([[x0 - 200 * math.cos(heading), y0 - 200 * math.sin(heading)],
                 [x0 + length * math.cos(heading), y0 + length * math.sin(heading)]])


def arc_path(start, h0, turn, R, before=200.0, after=200.0, n=24):
    """Straight -> quarter arc (turn=+1 left / -1 right) of radius R -> straight."""
    x0, y0 = start
    pts = [[x0 - before * math.cos(h0), y0 - before * math.sin(h0)], [x0, y0]]
    cx, cy = x0 - turn * R * math.sin(h0), y0 + turn * R * math.cos(h0)
    a0 = math.atan2(y0 - cy, x0 - cx)
    for k in range(1, n + 1):
        a = a0 + turn * (math.pi / 2) * k / n
        pts.append([cx + R * math.cos(a), cy + R * math.sin(a)])
    h1 = h0 + turn * math.pi / 2
    xe, ye = pts[-1]
    pts.append([xe + after * math.cos(h1), ye + after * math.sin(h1)])
    return Path(pts)


# ------------------------------------------------------------------------------------------------- IDM
def idm_lane(veh, stop_s, red_fn, tg, v_cap=None):
    """Simulate one lane with IDM. veh: list of dict(s, v, v0, L, exit) sorted arbitrarily.
    stop_s: stop-line arclength (or None); red_fn(t) -> bool. exit: arclength where the vehicle leaves the lane
    (turners) - beyond it nobody follows it. Returns s (Nt, n)."""
    n = len(veh)
    s = np.array([v["s"] for v in veh], float)
    v = np.array([v["v"] for v in veh], float)
    v0 = np.array([q["v0"] for q in veh], float)
    L = np.array([q["L"] for q in veh], float)
    ex = np.array([q.get("exit", 1e9) for q in veh], float)
    out = np.zeros((len(tg), n))
    a_max, b, T, s0 = 1.6, 2.2, 1.2, 2.0
    for k, t in enumerate(tg):
        out[k] = s
        in_lane = s < ex
        acc = np.zeros(n)
        red = stop_s is not None and red_fn(t)
        for i in range(n):
            gap, dv = 1e9, 0.0
            for j in range(n):
                if j != i and in_lane[j] and s[j] > s[i]:
                    g_ = s[j] - s[i] - 0.5 * (L[i] + L[j])
                    if g_ < gap:
                        gap, dv = g_, v[i] - v[j]
            if red:
                front = s[i] + 0.5 * L[i]
                d = stop_s - front
                if d > -0.5 and d > v[i] ** 2 / (2 * 4.5) - 1.0:          # can still stop: treat line as obstacle
                    if d + 0.5 < gap:
                        gap, dv = max(d, 0.1), v[i]
            ss = s0 + max(0.0, v[i] * T + v[i] * dv / (2 * math.sqrt(a_max * b)))
            acc[i] = a_max * (1 - (v[i] / max(v0[i], 0.1)) ** 4 - (ss / max(gap, 0.1)) ** 2)
        acc = np.clip(acc, -7.0, a_max)
        v = np.maximum(v + acc * DT, 0.0)
        if v_cap is not None:
            v = np.minimum(v, v_cap)
        s = s + v * DT
    return out


# ------------------------------------------------------------------------------------------------- scene
def make_scene(rng, t_lo=-1.5, t_hi=3.5, inter=None, d_int=None, ego_v0=None, density=1.0):
    """Returns a scene dict. All coordinates are world coordinates with the ego near the origin at t=0."""
    tg = np.arange(t_lo - 4.0, t_hi + DT / 2, DT)
    inter = (rng.random() < 0.6) if inter is None else inter
    span = max(60.0, 14.0 * (t_hi + 1)) + 40
    y_int = (rng.uniform(8, 40) if d_int is None else d_int) if inter else 1e6
    phase0 = rng.random() < 0.5                                     # True: NS green at t_lo
    t_sw = rng.uniform(-1.0, 6.0)

    def ns_green(t):
        if not inter:
            return True
        k = 0 if t < t_sw else 1 + int((t - t_sw) // 9.0)
        return phase0 if k % 2 == 0 else (not phase0)

    agents, static = [], []
    ego_v0 = rng.uniform(6, 12) if ego_v0 is None else ego_v0

    def lane_vehicles(path_fn, stop_s, red_fn, s_lo, s_hi, ego=None, turner=None):
        """Place vehicles along a lane between s_lo and s_hi, run IDM, append agents."""
        veh, s = [], s_lo + rng.uniform(0, 15)
        while s < s_hi:
            L = 8.0 if rng.random() < 0.1 else 4.5
            veh.append(dict(s=s, v0=rng.uniform(7, 13), L=L, W=2.4 if L > 5 else 1.9))
            s += L + rng.uniform(6, 40) / density
        if ego is not None:
            veh = [q for q in veh if abs(q["s"] - ego["s"]) > 0.5 * (q["L"] + 4.5) + 6]
            veh.append(ego)
        for q in veh:
            q["v"] = q["v0"] * rng.uniform(0.5, 1.0)
        paths = [path_fn] * len(veh)
        if turner is not None and veh:
            # one vehicle ahead of the turn start becomes a turner (lower desired speed, leaves the lane)
            cand = [i for i, q in enumerate(veh) if q is not ego and turner["s_turn"] - 45 < q["s"] < turner["s_turn"] - 5]
            if cand:
                i = cand[rng.integers(len(cand))]
                veh[i]["exit"] = turner["s_turn"] + 3.0
                veh[i]["v0"] = rng.uniform(5.5, 7.5)
                veh[i]["L"], veh[i]["W"] = 4.5, 1.9
                paths[i] = turner["path"]
        S = idm_lane(veh, stop_s, red_fn, tg)
        for i, q in enumerate(veh):
            x, y, h = paths[i](S[:, i])
            rec = dict(cls=0, L=q["L"], W=q["W"], traj=np.stack([x, y, h], 1))
            if q is ego:
                return_ego.append(rec)
            else:
                agents.append(rec)

    return_ego = []
    # ---- northbound (ego) lane, heading +y; arclength s = y + 200
    pN = straight(LANE_N, 0.0, math.pi / 2)
    stopN = (y_int - 8.0) + 200.0 if inter else None
    ego = dict(s=200.0 - ego_v0 * (4.0 - t_lo) * 0.9, v0=ego_v0, L=4.5, W=1.9)
    turnN = None
    if inter and rng.random() < 0.5:
        R = 4.0
        start = (LANE_N, y_int - 1.75 - R)
        turnN = dict(s_turn=start[1] + 200.0, path=arc_path(start, math.pi / 2, -1, R))
    lane_vehicles(pN, stopN, lambda t: not ns_green(t), ego["s"] - 60, 200 + span, ego=ego, turner=turnN)
    # ---- southbound lane, heading -y; s = 200 - y
    pS = straight(LANE_S, 0.0, -math.pi / 2)
    stopS = 200.0 - (y_int + 8.0) if inter else None
    turnS = None
    if inter and rng.random() < 0.5:
        R = 4.5
        start = (LANE_S, y_int - 1.75 + R)
        turnS = dict(s_turn=200.0 - start[1], path=arc_path(start, -math.pi / 2, +1, R))
    lane_vehicles(pS, stopS, lambda t: not ns_green(t), 200 - span - 40, 200 + 60, turner=turnS)
    # ---- cross traffic
    if inter:
        pE = straight(-60.0, y_int - 1.75, 0.0)                    # eastbound, s = x + 60 + 200
        lane_vehicles(pE, 260.0 - 8.0, lambda t: ns_green(t), 150, 330)
        pW = straight(60.0, y_int + 1.75, math.pi)                 # westbound, s = 60 - x + 200
        lane_vehicles(pW, 260.0 - 8.0, lambda t: ns_green(t), 150, 330)
    ego_rec = return_ego[0]
    # shift so the ego is at the origin at t = 0
    k0 = int(round((0.0 - tg[0]) / DT))
    off = ego_rec["traj"][k0, :2].copy()
    off[0] = 0.0
    for a in agents + [ego_rec]:
        a["traj"][:, :2] -= off
    y_int -= off[1]
    y_lo, y_hi = ego_rec["traj"][:, 1].min() - 40, ego_rec["traj"][:, 1].max() + 40

    # ---- parked cars
    for side in (-1, 1):
        y = y_lo + rng.uniform(0, 8)
        while y < y_hi:
            if (not inter or abs(y - y_int) > 16) and rng.random() < 0.55 * density + 0.15:
                h = math.pi / 2 if side > 0 else -math.pi / 2
                tr = np.tile([side * PARK + rng.normal(0, 0.1), y, h + rng.normal(0, 0.03)], (len(tg), 1))
                agents.append(dict(cls=0, L=4.5, W=1.9, traj=tr))
            y += rng.uniform(6.0, 8.5)
    # ---- pedestrians on sidewalks
    for _ in range(rng.poisson(10 * density)):
        side = rng.choice([-1, 1])
        x = side * rng.uniform(7.8, 9.4)
        y0 = rng.uniform(y_lo, y_hi)
        v = rng.uniform(0.8, 1.6) * rng.choice([-1, 1])
        t_stop = rng.uniform(t_lo - 4, t_hi) if rng.random() < 0.3 else 1e9
        dur = rng.uniform(1, 3)
        moved = np.where(tg < t_stop, tg - tg[0], (t_stop - tg[0]) + np.clip(tg - t_stop - dur, 0, None))
        y = y0 + v * moved
        if inter:
            ok = np.abs(y - y_int) > 8
            if not ok.all():
                continue
        agents.append(dict(cls=1, L=0.7, W=0.7, traj=np.stack([np.full_like(y, x), y, np.full_like(y, math.copysign(math.pi / 2, v))], 1)))
    # ---- crossers during NS red
    if inter:
        y_cw = y_int - 10.0
        reds = [t for t in np.arange(t_lo - 2, t_hi, 0.5) if not ns_green(t)]
        for _ in range(rng.poisson(1.5 * density) if reds else 0):
            ts = rng.choice(reds)
            d = rng.choice([-1, 1])
            v = rng.uniform(1.0, 1.6)
            x = -d * 9.0 + d * v * np.clip(tg - ts, 0, None)
            x = np.clip(x, -9.5, 9.5)
            y = np.full_like(x, y_cw + rng.normal(0, 0.6))
            agents.append(dict(cls=1, L=0.7, W=0.7, traj=np.stack([x, y, np.full_like(x, 0.0 if d > 0 else math.pi)], 1)))
    # ---- static structure: wall chunks and poles
    for side in (-1, 1):
        y = y_lo
        while y < y_hi:
            if (not inter or abs(y - y_int) > 10) and rng.random() > 0.12:
                static.append(dict(cls=2, L=2.0, W=1.0, x=side * 11.5, y=y, h=math.pi / 2))
            y += 2.0
        y = y_lo + rng.uniform(0, 10)
        while y < y_hi:
            if not inter or abs(y - y_int) > 9:
                static.append(dict(cls=2, L=0.5, W=0.5, x=side * 7.6, y=y, h=0.0))
            y += rng.uniform(12, 20)
    if inter:
        for side in (-1, 1):
            for xs in (-1, 1):
                x = xs * 12.0
                while abs(x) < 40:
                    if rng.random() > 0.12:
                        static.append(dict(cls=2, L=2.0, W=1.0, x=x, y=y_int + side * 11.5, h=0.0))
                    x += xs * 2.0
    return dict(agents=agents, static=static, ego=ego_rec, tg=tg, inter=inter, y_int=y_int, ns_green=ns_green)


# ------------------------------------------------------------------------------------------------- state queries
def pose(a, t, tg):
    k = (t - tg[0]) / DT
    k0 = int(np.clip(math.floor(k), 0, len(tg) - 2))
    w = float(np.clip(k - k0, 0, 1))
    p = a["traj"][k0] * (1 - w) + a["traj"][k0 + 1] * w
    return p


def ego_pos(sc, t):
    return pose(sc["ego"], t, sc["tg"])[:2]


def objects_at(sc, t, t_ref):
    """List of (cls, x, y, h, L, W, obj_id) in the ego frame at t_ref."""
    e = ego_pos(sc, t_ref)
    out = []
    for i, a in enumerate(sc["agents"]):
        x, y, h = pose(a, t, sc["tg"])
        out.append((a["cls"], x - e[0], y - e[1], h, a["L"], a["W"], i))
    n = len(sc["agents"])
    for j, s in enumerate(sc["static"]):
        out.append((2, s["x"] - e[0], s["y"] - e[1], s["h"], s["L"], s["W"], n + j))
    return out


def corners(x, y, h, L, W):
    c, s = math.cos(h), math.sin(h)
    pts = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    return np.stack([x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c], 1)


def in_view(x, y, m=3.0):
    return abs(x) < HALF + m and abs(y) < HALF + m


def gt_occupancy(objs):
    """(NC, G, G) uint8 occupancy: a cell is occupied if more than 50 % of it is covered by a footprint (rasterised at 4x);
    small objects (pedestrians, poles) occupy the cell that contains their centre."""
    up = 4
    occ = np.zeros((NC, G * up, G * up), np.uint8)
    small = np.zeros((NC, G, G), np.uint8)
    for cls, x, y, h, L, W, _ in objs:
        if not in_view(x, y, 6):
            continue
        if L <= 1.0:
            c, r = int(math.floor(x + HALF)), int(math.floor(HALF - y))
            if 0 <= c < G and 0 <= r < G:
                small[cls, r, c] = 1
            continue
        cpts = corners(x, y, h, L, W)
        px = np.stack([(cpts[:, 0] + HALF) * up - 0.5, (HALF - cpts[:, 1]) * up - 0.5], 1)
        cv2.fillPoly(occ[cls], [np.round(px * 16).astype(np.int32)], 1, shift=4)
    return ((occ.reshape(NC, G, up, G, up).mean((2, 4)) > 0.5) | small).astype(np.uint8)


def body_lattice(cls, L, W):
    """Body-frame Gaussian anchor offsets (n, 2)."""
    if L <= 0.8:                                      # pedestrian / pole
        return np.zeros((1, 2))
    nl = max(2, int(round(L / 1.1)))
    al = np.linspace(-L / 2 + 0.55, L / 2 - 0.55, nl)
    if cls == 2:                                      # wall chunk 2 m x 1 m -> 2 Gaussians
        return np.stack([al, np.zeros_like(al)], 1)
    aw = np.array([-1, 1]) * (W / 2 - 0.5)
    return np.array([[u, v] for u in al for v in aw])


def to_world(off, x, y, h):
    c, s = math.cos(h), math.sin(h)
    return np.stack([x + off[:, 0] * c - off[:, 1] * s, y + off[:, 0] * s + off[:, 1] * c], 1)


# ------------------------------------------------------------------------------------------------- perception
NBIN = 1440


def visibility(objs, sensor):
    """Fraction of each object's outline visible from `sensor` (angular z-buffer)."""
    per = []
    for cls, x, y, h, L, W, _ in objs:
        c = corners(x, y, h, max(L, 0.5), max(W, 0.5))
        pts = []
        for k in range(4):
            a, b = c[k], c[(k + 1) % 4]
            n = max(2, int(np.linalg.norm(b - a) / 0.25))
            pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        p = np.concatenate(pts) - sensor
        per.append((np.hypot(p[:, 0], p[:, 1]), np.arctan2(p[:, 1], p[:, 0])))
    zb = np.full(NBIN, np.inf)
    bins = []
    for r, a in per:
        b = ((a + math.pi) / (2 * math.pi) * NBIN).astype(int) % NBIN
        np.minimum.at(zb, b, r)
        bins.append(b)
    return np.array([np.mean(r <= zb[b] + 0.25) for (r, _), b in zip(per, bins)]), per


def perceive(sc, t_obs, t_ref, rng, sensor="fusion"):
    """Perceived semantic Gaussians at t_obs in the ego frame at t_ref.
    Returns dict(pos (n,2), cls (n,), opa (n,), oid (n,), off (n,2) true body offsets, cent {oid: centroid})."""
    objs = [o for o in objects_at(sc, t_obs, t_ref) if in_view(o[1], o[2], 10)]
    sens = ego_pos(sc, t_obs) - ego_pos(sc, t_ref)
    if not objs:
        return dict(pos=np.zeros((0, 2)), cls=np.zeros(0, int), opa=np.zeros(0), oid=np.zeros(0, int),
                    off=np.zeros((0, 2)), cent={})
    vis, per = visibility(objs, sens)
    P, C, A, I, O, cent = [], [], [], [], [], {}
    for (cls, x, y, h, L, W, oid), v in zip(objs, vis):
        r = math.hypot(x - sens[0], y - sens[1])
        if sensor == "fusion":
            if v < 0.04 or r > 45:
                continue
            dx, dy = rng.normal(0, 0.1, 2)
            dh, sl, pn, opa = rng.normal(0, 0.03), 1.0, 0.08, 0.9
        else:
            p_det = np.clip(1.15 - r / 40.0, 0, 1) * (0.6 if cls == 1 and r > 20 else 1.0)
            if v < 0.12 or rng.random() > p_det:
                continue
            ux, uy = (x - sens[0]) / max(r, 1e-3), (y - sens[1]) / max(r, 1e-3)
            e_r, e_t = rng.normal(0, 0.05 * r + 0.1), rng.normal(0, 0.15)
            dx, dy = e_r * ux - e_t * uy, e_r * uy + e_t * ux
            dh, sl, pn, opa = rng.normal(0, 0.1), 1 + rng.normal(0, 0.08), 0.2, 0.8
        off = body_lattice(cls, L, W)
        pw = to_world(off * np.array([sl, 1.0]), x + dx, y + dy, h + (dh if cls == 0 else 0.0))
        pw = pw + rng.normal(0, pn, pw.shape)
        P.append(pw), C.append(np.full(len(pw), cls)), A.append(np.full(len(pw), opa))
        I.append(np.full(len(pw), oid)), O.append(off)
        cent[oid] = pw.mean(0)
    if not P:
        return dict(pos=np.zeros((0, 2)), cls=np.zeros(0, int), opa=np.zeros(0), oid=np.zeros(0, int),
                    off=np.zeros((0, 2)), cent={})
    pos = np.concatenate(P)
    keep = (np.abs(pos) < HALF + 2).all(1)
    return dict(pos=pos[keep], cls=np.concatenate(C)[keep], opa=np.concatenate(A)[keep],
                oid=np.concatenate(I)[keep], off=np.concatenate(O)[keep], cent=cent)


def splat(pos, cls, opa):
    """numpy renderer: (NC, G, G) occupancy prob = 1 - prod_i (1 - a_i exp(-|x - mu_i|^2 / 2 sigma^2))."""
    out = np.zeros((NC, G, G), np.float32)
    for c in range(NC):
        m = cls == c
        if not m.any():
            continue
        p = pos[m]
        d2 = (CX[None] - p[:, 0, None, None]) ** 2 + (CY[None] - p[:, 1, None, None]) ** 2
        g = opa[m, None, None] * np.exp(-d2 / (2 * SIGMA ** 2))
        out[c] = 1 - np.exp(np.log1p(-np.clip(g, 0, 0.999)).sum(0))
    return out


# ------------------------------------------------------------------------------------------------- sample
def make_sample(sc, t_ref, rng, sensor="fusion"):
    """One training/eval sample at reference time t_ref (history -1..0 s, future 0.5..3 s)."""
    hist = [perceive(sc, t_ref + dt, t_ref, rng, sensor) for dt in T_HIST]
    raster = np.stack([splat(h["pos"], h["cls"], h["opa"]) for h in hist])           # (3, NC, G, G)
    cur = hist[-1]
    n = len(cur["pos"])
    order = np.argsort(cur["cls"] == 2, kind="stable")                                # dynamic first
    if n > NMAX:
        order = order[:NMAX]
    n = len(order)
    gpos = np.zeros((NMAX, 2), np.float32)
    gcls = np.zeros(NMAX, np.int64)
    gopa = np.zeros(NMAX, np.float32)
    goid = np.full(NMAX, -1, np.int64)
    gmask = np.zeros(NMAX, bool)
    gvel = np.zeros((NMAX, 2), np.float32)                                            # tracker CV baseline
    gfut = np.zeros((len(T_FUT), NMAX, 2), np.float32)                               # GT body-point future
    gpos[:n], gcls[:n], gopa[:n], goid[:n], gmask[:n] = cur["pos"][order], cur["cls"][order], cur["opa"][order], cur["oid"][order], True
    prev = hist[-2]["cent"]
    na = len(sc["agents"])
    e0 = ego_pos(sc, t_ref)
    for k, i in enumerate(order):
        oid = cur["oid"][i]
        if oid in prev:
            gvel[k] = (cur["cent"][oid] - prev[oid]) / 0.5
        off = cur["off"][i:i + 1]
        for f, dt in enumerate(T_FUT):
            if oid < na:
                x, y, h = pose(sc["agents"][oid], t_ref + dt, sc["tg"])
                gfut[f, k] = to_world(off, x - e0[0], y - e0[1], h)[0]
            else:
                s = sc["static"][oid - na]
                gfut[f, k] = to_world(off, s["x"] - e0[0], s["y"] - e0[1], s["h"])[0]
    occ = np.stack([gt_occupancy(objects_at(sc, t_ref + dt, t_ref)) for dt in (0.0,) + T_FUT])   # (7, NC, G, G)
    ego_hist = np.stack([ego_pos(sc, t_ref + dt) - e0 for dt in T_HIST[:-1]]).astype(np.float32)  # (2, 2)
    ego_fut = np.stack([ego_pos(sc, t_ref + dt) - e0 for dt in T_FUT]).astype(np.float32)         # (6, 2)
    return dict(raster=(raster * 255).astype(np.uint8), gpos=gpos, gcls=gcls, gopa=gopa, goid=goid, gmask=gmask,
                gvel=gvel, gfut=gfut, occ=occ.astype(np.uint8), ego_hist=ego_hist, ego_fut=ego_fut)
