"""Synthetic driving snapshots, a full-information expert planner and a 4-sensor perception stand-in.

Everything is in the EGO frame at t0: x to the right, y forward (metres), ego centre at (0, 0) heading +y.
Lanes: ego lane x = 0, a same-direction LEFT lane x = -3.5 (lane changes go there), an oncoming lane x = +3.5.
Optional: a cross road at y = d_int (cross traffic in lanes y = d_int -/+ 2 moving along x) and a crosswalk at y = yc.

Sensors (angle theta = atan2(x, y) in degrees, 0 = straight ahead, + = right):
    front  |theta| <= 35,          r <= 45 m     (the only camera the "VLA" has by default)
    tele   |theta| <= 12,          r <= 120 m    (long-range forward camera)
    left   -170 <= theta <= -30,   r <= 40 m     (side camera, also sees the left lane behind)
    right    30 <= theta <= 170,   r <= 40 m
Pedestrians are detected at 0.7x the range. A sensor CONFIG is front + any subset of {tele, left, right}:
config index c uses bit 0 = tele, bit 1 = left, bit 2 = right (c = 0 front only, c = 7 all four cameras).

The expert sees everything (true states) and plans 3 s of ego motion with IDM plus three discrete decisions:
yield to conflicting cross traffic at the stop line, stop for a pedestrian about to enter the path, and execute a
commanded left lane change only if the left lane is free. A hidden driving style (desired speed, headway, comfort
acceleration) adds plan variability no sensor can explain.
"""
from __future__ import annotations

import math

import numpy as np

DT_PLAN = 0.5
T_FUT = np.arange(1, 7) * DT_PLAN                     # 0.5 ... 3.0 s
N_AG = 16                                            # agent token slots
F_AG = 7                                             # agent token features
F_EGO = 9                                            # ego / map / sensor-flag token features
LANE_W = 3.5
SENSORS = {                                          # name: (theta_lo, theta_hi, range)
    "front": (-35.0, 35.0, 45.0),
    "tele": (-12.0, 12.0, 120.0),
    "left": (-170.0, -30.0, 40.0),
    "right": (30.0, 170.0, 40.0),
}
CONFIG_NAMES = {0: "front", 1: "front+tele", 2: "front+left", 4: "front+right", 6: "front+sides", 7: "all 4"}


def config_sensors(c: int):
    s = ["front"]
    if c & 1:
        s.append("tele")
    if c & 2:
        s.append("left")
    if c & 4:
        s.append("right")
    return s


# --------------------------------------------------------------------------------------------- scenes
def sample_style(rng):
    return dict(v_des=rng.uniform(11.0, 15.0), T=rng.uniform(0.9, 1.6), a_max=rng.uniform(1.2, 2.5), b=3.0,
                s0=rng.uniform(2.0, 4.0))


def make_scene(rng):
    """Random snapshot. Agents: array (n, 7) = [type (0 vehicle, 1 pedestrian), x, y, vx, vy, length, width]."""
    v0 = rng.uniform(0.0, 15.0) if rng.random() < 0.85 else 0.0
    ag = []
    has_int = rng.random() < 0.5
    d_int = rng.uniform(7.0, 50.0) if has_int else 0.0
    if has_int:
        for _ in range(rng.poisson(1.4)):                                     # cross traffic
            side = rng.choice([-1.0, 1.0])                                     # -1 comes from the left
            x0 = side * rng.uniform(8.0, 65.0)
            sp = rng.uniform(5.0, 13.0)
            lane_y = d_int + (2.0 if side < 0 else -2.0)
            ag.append([0, x0, lane_y, -side * sp, 0.0, rng.uniform(4.2, 5.0), 1.9])
    has_cw = rng.random() < 0.3
    yc = rng.uniform(9.0, 40.0) if has_cw else 0.0
    if has_int and has_cw:
        yc = d_int - 6.5                                                       # crosswalk before the junction
        has_cw = yc > 6.0
        yc = yc if has_cw else 0.0
    if has_cw:
        for _ in range(rng.integers(0, 3)):
            side = rng.choice([-1.0, 1.0])
            x0 = side * rng.uniform(3.5, 10.0)
            sp = rng.uniform(1.0, 1.7) if rng.random() < 0.55 else 0.0          # walking towards the road or waiting
            ag.append([1, x0, yc + rng.normal(0, 0.6), -side * sp, 0.0, 0.6, 0.6])
    if rng.random() < 0.75:                                                    # lead vehicle(s) in the ego lane
        y = rng.uniform(8.0, 115.0)
        vy = 0.0 if rng.random() < 0.3 else rng.uniform(2.0, min(v0 + 3.0, 15.0) + 0.1)
        ag.append([0, rng.normal(0, 0.25), y, 0.0, vy, rng.uniform(4.2, 5.0), 1.9])
        if rng.random() < 0.3:
            ag.append([0, rng.normal(0, 0.25), y + rng.uniform(10, 30), 0.0, vy, 4.6, 1.9])
    for _ in range(rng.integers(0, 3)):                                        # left-lane traffic
        y = rng.uniform(-40.0, 60.0)
        ag.append([0, -LANE_W + rng.normal(0, 0.2), y, 0.0, max(v0 + rng.uniform(-5.0, 6.0), 0.0), 4.6, 1.9])
    for _ in range(rng.integers(0, 3)):                                        # oncoming traffic (distractor)
        ag.append([0, LANE_W + rng.normal(0, 0.2), rng.uniform(5.0, 80.0), 0.0, -rng.uniform(5.0, 14.0), 4.6, 1.9])
    A = np.array(ag, np.float64).reshape(-1, 7)
    A = remove_overlaps(A)
    cmd = float(rng.random() < 0.4)
    return dict(A=A, v0=v0, has_int=float(has_int), d_int=d_int, has_cw=float(has_cw), yc=yc, cmd=cmd,
                style=sample_style(rng))


def remove_overlaps(A):
    keep = []
    for i in range(len(A)):
        if abs(A[i, 1]) < 1.6 and abs(A[i, 2]) < 4.0:                         # on top of the ego
            continue
        ok = True
        for j in keep:
            if abs(A[i, 1] - A[j, 1]) < 2.0 and abs(A[i, 2] - A[j, 2]) < 0.5 * (A[i, 5] + A[j, 5]) + 1.0:
                ok = False
                break
        if ok:
            keep.append(i)
    return A[keep]


# --------------------------------------------------------------------------------------------- expert
def left_lane_free(A, v0):
    for a in A:
        if a[0] != 0 or abs(a[1] + LANE_W) > 1.8:
            continue
        y, vy = a[2], a[4]
        if y < 0:                                                              # behind: needs a time gap
            if -y - 4.6 < 6.0 + max(0.0, vy - v0) * 3.0:
                return False
        elif y - 4.6 < 8.0 + max(0.0, v0 - vy) * 2.5:
            return False
    return True


def cross_conflict_until(A, v0, d_int):
    """Time until which the expert must hold at the stop line (0 = no conflict). Uses the TRUE cross traffic."""
    if d_int <= 0:
        return 0.0
    vv = max(v0, 4.0)
    t_e_in, t_e_out = max(d_int - 6.0, 0.0) / vv, (d_int + 6.0 + 4.6) / vv
    until = 0.0
    for a in A:
        if a[0] != 0 or abs(a[4]) > 0.5 or abs(a[3]) < 0.5 or abs(a[2] - d_int) > 4.0:
            continue
        x, vx = a[1], a[3]
        if x * vx > 0 and abs(x) > 7.0:                                        # moving away, already past
            continue
        t_in = max((abs(x) - 7.0) / abs(vx), 0.0) if x * vx < 0 else 0.0
        t_out = (abs(x) + 7.0 + a[5]) / abs(vx) if x * vx < 0 else max((7.0 + a[5] - abs(x)) / abs(vx), 0.0)
        if t_in < t_e_out + 1.0 and t_out > t_e_in - 1.0 and t_in < 6.0:
            until = max(until, t_out)
    return until


def expert_plan(sc, A=None, return_meta=False):
    """IDM rollout with full information. Returns (6, 2) ego positions at 0.5 ... 3.0 s."""
    A = sc["A"] if A is None else A
    st, v0, d_int = sc["style"], sc["v0"], sc["d_int"] if sc["has_int"] else 0.0
    lc = bool(sc["cmd"]) and left_lane_free(A, v0)
    hold = cross_conflict_until(A, v0, d_int) if d_int > 6.5 else 0.0
    yc = sc["yc"] if sc["has_cw"] else -1.0
    dt, y, v = 0.1, 0.0, v0
    out, reasons = [], set()
    for k in range(1, 31):
        t = (k - 1) * dt
        xe = -LANE_W * (1 - math.cos(math.pi * min(t, 3.0) / 3.0)) / 2 if lc else 0.0
        gap, dv = 1e9, 0.0
        for a in A:
            xa, ya = a[1] + a[3] * t, a[2] + a[4] * t
            if a[0] == 0:
                if abs(xa - xe) < 2.0 and ya > y:
                    g = ya - y - a[5] / 2 - 2.3
                    if g < gap:
                        gap, dv = g, v - a[4]
                        r = "lead"
            elif yc > 0 and y + 2.3 < yc:
                band = (-LANE_W - 2.0, 2.5) if lc else (-2.5, 2.5)
                xs = [a[1] + a[3] * (t + tau) for tau in (0.0, 0.75, 1.5)]
                if any(band[0] < xx < band[1] for xx in xs):
                    g = yc - 3.0 - (y + 2.3)
                    if g < gap:
                        gap, dv, r = g, v, "pedestrian"
        if t < hold and y + 2.3 < d_int - 6.0 + 0.5:
            g = d_int - 6.0 - (y + 2.3)
            if g < gap:
                gap, dv, r = g, v, "yield"
        s_star = st["s0"] + v * st["T"] + v * dv / (2 * math.sqrt(st["a_max"] * st["b"]))
        acc = st["a_max"] * (1 - (v / st["v_des"]) ** 4)
        if gap < 1e8:
            acc -= st["a_max"] * (max(s_star, 0.0) / max(gap, 0.1)) ** 2
            if acc < -0.5:
                reasons.add(r)
        acc = float(np.clip(acc, -8.0, st["a_max"]))
        v = max(v + acc * dt, 0.0)
        y += v * dt
        if k == 1:
            first = (y, v)
        if k % 5 == 0:
            xe2 = -LANE_W * (1 - math.cos(math.pi * min(t + dt, 3.0) / 3.0)) / 2 if lc else 0.0
            out.append((xe2, y))
    P = np.array(out, np.float32)
    if return_meta:
        return P, dict(lane_change=lc, hold=hold, reasons=sorted(reasons), first=first)
    return P


# --------------------------------------------------------------------------------------------- perception
def visible_mask(A, sensors):
    """(n,) bool: agent visible to the union of sensors (centre or any corner inside a sensor sector)."""
    vis = np.zeros(len(A), bool)
    for i, a in enumerate(A):
        hl, hw = a[5] / 2, a[6] / 2
        pts = [(a[1], a[2])] + [(a[1] + sx * hw, a[2] + sy * hl) for sx in (-1, 1) for sy in (-1, 1)]
        for s in sensors:
            lo, hi, rmax = SENSORS[s]
            rmax = rmax * (0.7 if a[0] == 1 else 1.0)
            for (px, py) in pts:
                r = math.hypot(px, py)
                th = math.degrees(math.atan2(px, py))
                if r <= rmax and lo <= th <= hi:
                    vis[i] = True
                    break
            if vis[i]:
                break
    return vis


def perceive_all(sc, rng):
    """Tokens for all 8 sensor configs with SHARED per-agent noise draws (so configs differ only by visibility).
    Returns tok (8, N_AG, F_AG), mask (8, N_AG) bool, ego (8, F_EGO)."""
    A = sc["A"]
    n = len(A)
    r = np.hypot(A[:, 1], A[:, 2]) if n else np.zeros(0)
    pn = rng.normal(size=(n, 2)) * (0.05 + 0.008 * r)[:, None]
    vn = rng.normal(size=(n, 2)) * (0.2 + 0.015 * r)[:, None]
    tok = np.zeros((8, N_AG, F_AG), np.float32)
    msk = np.zeros((8, N_AG), bool)
    ego = np.zeros((8, F_EGO), np.float32)
    base = [sc["v0"] / 15.0, sc["has_int"], sc["d_int"] / 50.0, sc["has_cw"], sc["yc"] / 50.0, sc["cmd"]]
    for c in range(8):
        vis = visible_mask(A, config_sensors(c)) if n else np.zeros(0, bool)
        idx = np.nonzero(vis)[0]
        idx = idx[np.argsort(r[idx])][:N_AG]
        for j, i in enumerate(idx):
            a = A[i]
            tok[c, j] = [(a[1] + pn[i, 0]) / 40.0, (a[2] + pn[i, 1]) / 40.0, (a[3] + vn[i, 0]) / 10.0,
                         (a[4] + vn[i, 1]) / 10.0, a[0], a[5] / 5.0, r[i] / 60.0]
            msk[c, j] = True
        ego[c] = base + [float(c & 1), float(bool(c & 2)), float(bool(c & 4))]
    return tok, msk, ego


def build_dataset(n, seed):
    rng = np.random.default_rng(seed)
    TOK = np.zeros((n, 8, N_AG, F_AG), np.float32)
    MSK = np.zeros((n, 8, N_AG), bool)
    EGO = np.zeros((n, 8, F_EGO), np.float32)
    GT = np.zeros((n, 6, 2), np.float32)
    META = np.zeros((n, 5), np.float32)                 # lane_change, yield, ped_stop, lead_brake, cmd
    for i in range(n):
        sc = make_scene(rng)
        P, m = expert_plan(sc, return_meta=True)
        TOK[i], MSK[i], EGO[i] = perceive_all(sc, rng)
        GT[i] = P
        META[i] = [m["lane_change"], "yield" in m["reasons"], "pedestrian" in m["reasons"], "lead" in m["reasons"],
                   sc["cmd"]]
    return dict(tok=TOK, msk=MSK, ego=EGO, gt=GT, meta=META)


# --------------------------------------------------------------------------------------------- clip episode
class Episode:
    """A continuous scripted drive for the simulation clip. World frame = ego lane centre line at x = 0, y along the
    road. All agents move with constant velocity; the ego drives closed-loop with the expert (replanned every 0.1 s).
        0-6 s   route asks for a LEFT lane change, but a platoon is overtaking in the left lane from behind
        ~8 s    a junction with cross traffic arriving from the RIGHT (outside the front camera's 35 deg)
        late    a stopped car far ahead, beyond the front camera's 45 m (only the tele camera sees it)
    """

    def __init__(self, seed=94):
        rng = np.random.default_rng(seed)
        self.style = dict(v_des=13.0, T=1.3, a_max=1.8, b=3.0, s0=3.0)
        self.ego_y, self.v = 0.0, 11.0
        self.int_y, self.cw_y = 95.0, 0.0
        ag = []
        for k, y in enumerate((-16.0, -36.0, -58.0)):                         # left-lane platoon, 16 m/s
            ag.append([0, -LANE_W, y, 0.0, 16.0, 4.6, 1.9])
        ag.append([0, LANE_W, 160.0, 0.0, -11.0, 4.6, 1.9])                    # oncoming
        ag.append([0, LANE_W, 260.0, 0.0, -12.0, 4.6, 1.9])
        ag.append([0, 70.0, self.int_y - 2.0, -12.0, 0.0, 4.6, 1.9])             # cross traffic from the right
        ag.append([0, 92.0, self.int_y - 2.0, -12.0, 0.0, 4.6, 1.9])
        ag.append([0, 0.0, 185.0, 0.0, 0.0, 4.6, 1.9])                          # stopped car far ahead
        ag.append([1, 6.5, 70.0, 0.0, 0.0, 0.6, 0.6])                           # waiting pedestrian (no crosswalk)
        self.A0 = np.array(ag, np.float64)
        self.rng = rng

    def cmd(self, t):
        return 1.0 if t < 6.0 else 0.0

    def snapshot(self, t):
        A = self.A0.copy()
        A[:, 1] += A[:, 3] * t
        A[:, 2] += A[:, 4] * t
        A[:, 2] -= self.ego_y
        keep = (A[:, 2] > -60) & (A[:, 2] < 140) & (np.abs(A[:, 1]) < 80)
        A = A[keep]
        d = self.int_y - self.ego_y
        has_int = 7.0 < d < 50.0
        return dict(A=A, v0=self.v, has_int=float(has_int), d_int=d if has_int else 0.0, has_cw=0.0, yc=0.0,
                    cmd=self.cmd(t), style=self.style, d_int_raw=d)

    def step(self, t, dt=0.1):
        sc = self.snapshot(t)
        P, m = expert_plan(sc, return_meta=True)
        self.ego_y += m["first"][0]                                          # advance 0.1 s along the expert's IDM
        self.v = m["first"][1]
        return sc, P, m
