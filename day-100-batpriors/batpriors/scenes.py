"""Synthetic 3-lane road scenes, a stochastic rule-based expert (ONE demonstration per scene) and a NAVSIM-style
toy PDM score. Everything here is my construction; the paper uses NAVSIM (OpenScene / nuPlan logs).

Frame: ego-centred at t = 0, x forward, y left (metres). Ego starts on its lane centre (y = 0), heading +x.
Lanes: 3 lanes of 3.5 m, lane index 0 = rightmost; ego lane e; lane l centre at y = (l - e) * 3.5.
Plan: 6 waypoints at 0.5 s (3 s horizon), as (x, y). Scoring interpolates them with a cubic spline at 0.1 s.

Why the expert matters: in many scenes several behaviours are feasible and nearly equally good (brake behind a
slow lead, or change lane left, or right). The expert samples ONE of them (softmax over utilities, hidden desired
speed), so the dataset has one trajectory per scene while the true future is multimodal: exactly the problem the
paper attacks.

Behaviours (9) = lateral {left, keep, right} x longitudinal {accel, cruise, decel}; index = 3 * lat + lon.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import CubicSpline

T, DT = 6, 0.5
T_WP = DT * np.arange(1, T + 1)                         # waypoint times (6,)
FINE = np.round(np.arange(0, 3.0 + 1e-9, 0.1), 2)      # scoring grid (31,)
LANE_W = 3.5
XMIN, XMAX, YMIN, YMAX, RES = -12.0, 52.0, -9.0, 9.0, 0.5
H_PX, W_PX = int((YMAX - YMIN) / RES), int((XMAX - XMIN) / RES)   # 36 x 128 raster
EGO_L, EGO_W = 4.6, 1.9
VMAX = 20.0
LAT = ("left", "keep", "right")
LON = ("accel", "cruise", "decel")
BEHAVIORS = [f"{la}-{lo}" for la in LAT for lo in LON]
LAT_DIR = {0: 1.0, 1: 0.0, 2: -1.0}                     # left = +y
A_RANGE = {0: (0.8, 2.0), 1: (-0.3, 0.3), 2: (-3.5, -1.0)}
A_NOM = {0: (1.4,), 1: (0.0,), 2: (-1.5, -2.5, -3.5)}   # decel: least braking that is feasible
D_RANGE, D_NOM = (3.0, 4.0), (3.4, 3.0, 3.8)   # >= 3.0 s keeps quintic lane-change jerk < 8.37
COMFORT = dict(lon_min=-4.05, lon_max=2.4, lat=4.89, lon_jerk=4.13, jerk=8.37)  # NAVSIM comfort thresholds


# ================================================================================================ trajectories
def quintic(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def make_traj(v0: float, a: float, lat_dir: float, D: float, lat_jit: float = 0.0) -> np.ndarray:
    """Constant acceleration (speed clamped to [0, VMAX]) + quintic lane change of duration D. -> (6, 2)."""
    tt = np.arange(0, 3.0 + 1e-9, 0.01)
    v = np.clip(v0 + a * tt, 0.0, VMAX)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * 0.01)])
    y = (lat_dir * LANE_W + lat_jit) * quintic(tt / D) if lat_dir != 0 else lat_jit * quintic(tt / 2.0)
    idx = np.round(T_WP / 0.01).astype(int)
    return np.stack([x[idx], y[idx]], -1)


def label_traj(traj: np.ndarray, v0: float) -> int:
    """Behaviour label of a (6, 2) plan: lateral from the final offset, longitudinal from the mean acceleration
    implied by the 3 s displacement."""
    y_end, x_end = traj[-1, 1], traj[-1, 0]
    lat = 0 if y_end > LANE_W / 2 else (2 if y_end < -LANE_W / 2 else 1)
    a_est = 2.0 * (x_end - 3.0 * v0) / 9.0
    lon = 0 if a_est > 0.4 else (2 if a_est < -0.5 else 1)
    return 3 * lat + lon


def label_trajs(trajs: np.ndarray, v0: float) -> np.ndarray:
    return np.array([label_traj(t, v0) for t in trajs])


_TS = np.concatenate([[0.0], T_WP]) / 3.0
_BASIS = np.stack([T_WP / 3.0] * 4, 1) ** np.arange(2, 6)            # (6, 4): s^2 .. s^5, s = t / 3
_PINV = np.linalg.pinv(_BASIS)                                        # (4, 6)


def track(trajs: np.ndarray, v0: float):
    """Executed trajectory: what a tracking controller would drive. Stand-in for NAVSIM's LQR + bicycle-model
    simulation: per axis a quintic p(t) with p(0) = 0, p'(0) = (v0, 0) fitted by least squares to the 6 waypoints.
    Returns pos, vel, acc, jerk at 0.1 s, each (M, 31, 2)."""
    s = FINE / 3.0
    base = np.stack([v0 * FINE, np.zeros_like(FINE)], -1)              # (31, 2)
    resid = trajs - np.stack([v0 * T_WP, np.zeros_like(T_WP)], -1)[None]   # (M, 6, 2)
    c = np.einsum("kt,mtd->mkd", _PINV, resid)                          # (M, 4, 2) coefficients of s^2..s^5
    n = np.arange(2, 6)
    pos = base[None] + np.einsum("sk,mkd->msd", s[:, None] ** n, c)
    vel = np.stack([np.full_like(FINE, v0), np.zeros_like(FINE)], -1)[None] + \
        np.einsum("sk,mkd->msd", n * s[:, None] ** (n - 1), c) / 3.0
    acc = np.einsum("sk,mkd->msd", n * (n - 1) * s[:, None] ** np.clip(n - 2, 0, None), c) / 9.0
    jerk = np.einsum("sk,mkd->msd", n * (n - 1) * (n - 2) * s[:, None] ** np.clip(n - 3, 0, None), c) / 27.0
    return pos, vel, acc, jerk


def densify(trajs: np.ndarray, v0: float):
    """(M, 6, 2) waypoints -> spline at 0.1 s: pos (M, 31, 2), vel (M, 31, 2), acc (M, 31, 2), jerk (M, 31, 2).
    Start clamped to (0, 0) with velocity (v0, 0)."""
    M = trajs.shape[0]
    t = np.concatenate([[0.0], T_WP])
    P = np.concatenate([np.zeros((M, 1, 2)), trajs], 1)                 # (M, 7, 2)
    P = P.transpose(1, 0, 2).reshape(7, M * 2)                          # (7, M*2)
    d0 = np.tile(np.array([v0, 0.0]), M)
    cs = CubicSpline(t, P, axis=0, bc_type=((1, d0), (2, np.zeros(M * 2))))
    out = [cs(FINE, nu).reshape(len(FINE), M, 2).transpose(1, 0, 2) for nu in range(4)]
    return out


# ================================================================================================ geometry
def circles(cx, cy, hx, hy, L, W):
    """Circle cover of an oriented box. cx, cy, hx, hy broadcastable (...); returns centres (..., n, 2), radius."""
    n = max(3, int(np.ceil(L / W)) + 1) if L > 5 else 3
    offs = (np.arange(n) - (n - 1) / 2) * (L / n)
    r = float(np.sqrt((L / (2 * n)) ** 2 + (W / 2) ** 2))
    c = np.stack([cx[..., None] + offs * hx[..., None], cy[..., None] + offs * hy[..., None]], -1)
    return c, r


def box_corners(cx, cy, hx, hy, L, W):
    """(...,) -> (..., 4, 2) corners of an oriented box (heading unit vector hx, hy)."""
    px, py = -hy, hx
    sl = np.array([1, 1, -1, -1]) * L / 2
    sw = np.array([1, -1, -1, 1]) * W / 2
    return np.stack([cx[..., None] + sl * hx[..., None] + sw * px[..., None],
                     cy[..., None] + sl * hy[..., None] + sw * py[..., None]], -1)


# ================================================================================================ scenes
def sample_scene(rng: np.random.Generator) -> dict:
    """Random road + traffic. Agents keep their lane at constant speed (non-reactive, as in NAVSIM's PDM score)."""
    e = int(rng.integers(0, 3))
    v0 = float(rng.uniform(5.0, 14.0))
    vd = float(np.clip(v0 + rng.normal(1.5, 2.5), 6.0, 17.0))           # hidden desired speed of the driver
    kind = rng.choice(["slow_lead", "stopped", "closure", "free"], p=[0.35, 0.15, 0.15, 0.35])
    agents = []                                                          # [x, y, vx, L, W]
    closure = None
    lane_y = lambda l: (l - e) * LANE_W
    if kind == "slow_lead":
        agents.append([rng.uniform(12, 32), 0.0, v0 * rng.uniform(0.2, 0.75), 4.6, 1.9])
    elif kind == "stopped":
        L = rng.choice([4.6, 9.0])
        agents.append([rng.uniform(20, 42), 0.0, 0.0, L, 1.9 if L < 5 else 2.5])
    elif kind == "closure":
        x0 = rng.uniform(24, 44)
        closure = [x0, x0 + 40.0, -LANE_W / 2, LANE_W / 2]            # ego lane blocked from x0 on
    # random traffic in the other lanes (and maybe far ahead in ego lane)
    for l in range(3):
        n = int(rng.integers(0, 3)) if l != e else int(rng.integers(0, 2)) * (kind == "free")
        for _ in range(n):
            truck = rng.random() < 0.2
            L, W = (9.0, 2.5) if truck else (4.6, 1.9)
            x = rng.uniform(-12, 50) if l != e else rng.uniform(30, 50)
            vx = float(np.clip(rng.normal(v0, 3.0), 2.0, 17.0))
            agents.append([x, lane_y(l), vx, L, W])
    # drop agents overlapping each other / the ego at t = 0 (gap > 6 m along the lane)
    keep = []
    for a in agents:
        if abs(a[1]) < 0.1 and -a[3] / 2 - EGO_L / 2 - 6 < a[0] < a[3] / 2 + EGO_L / 2 + 6:
            continue
        if any(abs(a[1] - b[1]) < 0.1 and abs(a[0] - b[0]) < (a[3] + b[3]) / 2 + 6 for b in keep):
            continue
        # same-lane follower faster than its leader would crash within 3 s: match speeds
        keep.append(a)
    for a in keep:
        for b in keep:
            if a is not b and abs(a[1] - b[1]) < 0.1 and b[0] > a[0] and a[2] > b[2]:
                gap = b[0] - a[0] - (a[3] + b[3]) / 2
                if gap - 3.0 * (a[2] - b[2]) < 4.0:
                    a[2] = b[2]
    A = np.zeros((10, 5), np.float32)
    A[:len(keep)] = np.array(keep[:10], np.float32).reshape(-1, 5)
    return dict(e=e, v0=v0, vd=vd, kind=str(kind), agents=A, n_agents=min(len(keep), 10),
                road=(-e * LANE_W - LANE_W / 2, (2 - e) * LANE_W + LANE_W / 2),
                closure=np.array(closure if closure else [0, 0, 0, 0], np.float32), has_closure=closure is not None)


# ================================================================================================ scoring
def score(trajs: np.ndarray, sc: dict, margin: float = 0.0, mode: str = "track") -> dict:
    """NAVSIM-style toy PDM score for M plans of ONE scene. trajs (M, 6, 2) -> dict of (M,) arrays.

    NC   no at-fault collision (agent ahead of the ego, or any agent once the ego has left its lane)
    DAC  all four ego corners inside the road and outside a lane closure at every 0.1 s step
    TTC  no at-fault collision when ego and agents are projected 1 s ahead at constant velocity
    C    comfort: lon acc in [-4.05, 2.4], |lat acc| < 4.89, |lon jerk| < 4.13, |jerk| < 8.37 (m/s^2, m/s^3)
    EP   ego progress / best progress among the scene's feasible oracle behaviours (1 if that is < 5 m)
    PDMS = NC * DAC * (5 TTC + 2 C + 5 EP) / 12

    mode "track" (default, used by the expert and the evaluation): the plan is first turned into an executed
    trajectory by track() (controller stand-in). mode "spline": cubic spline through the waypoints (kept for tests).
    """
    M = trajs.shape[0]
    pos, vel, acc, jerk = (track if mode == "track" else densify)(trajs, sc["v0"])   # (M, 31, 2) each
    sp = np.linalg.norm(vel, axis=-1).clip(1e-3)
    hx, hy = vel[..., 0] / sp, vel[..., 1] / sp
    still = sp < 0.3                                                    # heading undefined at standstill
    hx, hy = np.where(still, 1.0, hx), np.where(still, 0.0, hy)
    # ---- agents over time (A, 31)
    A = sc["agents"][:sc["n_agents"]]
    ax = A[:, 0:1] + A[:, 2:3] * FINE[None]
    ay = np.repeat(A[:, 1:2], len(FINE), 1)
    ec, er = circles(pos[..., 0], pos[..., 1], hx, hy, EGO_L, EGO_W)    # (M, 31, 3, 2)
    off_lane = np.abs(pos[..., 1]) > 1.0                                # (M, 31)

    def collide(ego_c, axx, ayy):
        """ego_c (M, S, 3, 2); axx, ayy (A, S) -> (M, S) any at-fault overlap."""
        hit = np.zeros(ego_c.shape[:2], bool)
        for i in range(len(A)):
            L, W = float(A[i, 3]), float(A[i, 4])
            acn, ar = circles(axx[i], ayy[i], np.ones_like(axx[i]), np.zeros_like(axx[i]), L, W)  # (S, n, 2)
            d = np.linalg.norm(ego_c[:, :, :, None, :] - acn[None, :, None, :, :], axis=-1)   # (M, S, 3, n)
            ov = (d < er + ar + margin).any((-1, -2))
            ctr = ego_c.mean(2)                                         # (M, S, 2)
            lon = (axx[i][None] - ctr[..., 0]) * hx_s + (ayy[i][None] - ctr[..., 1]) * hy_s
            at_fault = (lon > -(EGO_L / 2)) | off_s
            hit |= ov & at_fault
        return hit

    hx_s, hy_s, off_s = hx, hy, off_lane
    nc = ~collide(ec, ax, ay).any(1)
    # ---- TTC: project 1 s ahead at constant velocity (every 0.2 s of projection)
    ttc_ok = np.ones(M, bool)
    for tau in (0.2, 0.4, 0.6, 0.8, 1.0):
        pc, _ = circles(pos[..., 0] + vel[..., 0] * tau, pos[..., 1] + vel[..., 1] * tau, hx, hy, EGO_L, EGO_W)
        ttc_ok &= ~collide(pc, ax + A[:, 2:3] * tau, ay).any(1)
    # ---- DAC
    cor = box_corners(pos[..., 0], pos[..., 1], hx, hy, EGO_L, EGO_W)  # (M, 31, 4, 2)
    lo, hi = sc["road"]
    inside = (cor[..., 1] >= lo - 1e-6) & (cor[..., 1] <= hi + 1e-6)
    if sc["has_closure"]:
        x0, x1, y0, y1 = sc["closure"]
        inside &= ~((cor[..., 0] > x0) & (cor[..., 0] < x1) & (cor[..., 1] > y0) & (cor[..., 1] < y1))
    dac = inside.all((-1, -2))
    # ---- comfort (heading-frame lon / lat acceleration)
    lon_a = acc[..., 0] * hx + acc[..., 1] * hy
    lat_a = -acc[..., 0] * hy + acc[..., 1] * hx
    jm = np.linalg.norm(jerk, axis=-1)
    jlon = jerk[..., 0] * hx + jerk[..., 1] * hy
    comf = ((lon_a >= COMFORT["lon_min"]) & (lon_a <= COMFORT["lon_max"]) & (np.abs(lat_a) <= COMFORT["lat"])
            & (np.abs(jlon) <= COMFORT["lon_jerk"]) & (jm <= COMFORT["jerk"])).all(1)
    # ---- progress
    prog = trajs[:, -1, 0]
    ref = sc.get("best_progress", None)
    ep = np.ones(M) if (ref is None or ref < 5.0) else np.clip(prog / ref, 0.0, 1.0)
    pdms = nc * dac * (5 * ttc_ok + 2 * comf + 5 * ep) / 12.0
    return dict(nc=nc.astype(float), dac=dac.astype(float), ttc=ttc_ok.astype(float), comf=comf.astype(float),
                ep=ep, pdms=pdms)


def feasible(trajs, sc, margin=0.4):
    s = score(trajs, sc, margin)                                        # same tracked execution as evaluation
    return (s["nc"] * s["dac"] * s["ttc"] * s["comf"]) > 0


# ================================================================================================ expert
def expert(sc: dict, rng: np.random.Generator, tau: float = 0.35):
    """Nominal (oracle) plan per behaviour, feasibility mask, then ONE sampled demonstration.

    Utility = progress / 12 - |v_end - v_desired| / 4 - 0.6 * lane change - 0.3 * braking.
    The demonstration's behaviour is drawn from softmax(utility / tau) over feasible behaviours, then its
    parameters (acceleration, lane-change duration, small lateral offset) are drawn inside the behaviour's range.
    """
    v0 = sc["v0"]
    cands, owner = [], []                                               # every nominal (a, D) per behaviour
    for b in range(9):
        lat, lon = divmod(b, 3)
        for a in A_NOM[lon]:
            for D in (D_NOM if lat != 1 else (3.4,)):
                cands.append(make_traj(v0, a, LAT_DIR[lat], D))
                owner.append(b)
    cands, owner = np.array(cands), np.array(owner)
    ok = feasible(cands, sc)                                            # one batched scoring call
    oracle = np.zeros((9, T, 2), np.float32)
    feas = np.zeros(9, bool)
    util = np.full(9, -np.inf)
    for b in range(9):
        idx = np.where(owner == b)[0]
        good = idx[ok[idx]]
        lat, lon = divmod(b, 3)
        if len(good) == 0:
            oracle[b] = cands[idx[0]]
            continue
        oracle[b], feas[b] = cands[good[0]], True                       # first feasible = least braking
        v_end = (oracle[b][-1, 0] - oracle[b][-2, 0]) / DT
        util[b] = oracle[b][-1, 0] / 12 - abs(v_end - sc["vd"]) / 4 - 0.6 * (lat != 1) - 0.3 * (lon == 2)
    if not feas.any():
        return None
    p = np.exp((util - util[feas].max()) / tau) * feas
    p /= p.sum()
    b = int(rng.choice(9, p=p))
    lat, lon = divmod(b, 3)
    demo = oracle[b]
    tries = np.array([make_traj(v0, rng.uniform(*A_RANGE[lon]), LAT_DIR[lat], rng.uniform(*D_RANGE),
                                rng.normal(0, 0.15)) for _ in range(12)])
    lab = label_trajs(tries, v0)
    okt = (lab == b) & feasible(tries, sc)
    if okt.any():
        demo = tries[np.argmax(okt)].astype(np.float32)
    sc["best_progress"] = float(oracle[feas, -1, 0].max())
    return dict(demo=demo, label=label_traj(demo, v0), oracle=oracle, feasible=feas, probs=p.astype(np.float32))


# ================================================================================================ raster
def to_px(x, y):
    return (x - XMIN) / RES, (y - YMIN) / RES


def rasterize(sc: dict) -> np.ndarray:
    """4 x 36 x 128 uint8 BEV: drivable area, lane markings, agents now, agents 0.5 s ago. Row index grows with y."""
    R = np.zeros((4, H_PX, W_PX), np.uint8)
    lo, hi = sc["road"]
    r0, r1 = to_px(0, lo)[1], to_px(0, hi)[1]
    R[0, int(round(max(r0, 0))):int(round(min(r1, H_PX))), :] = 255
    if sc["has_closure"]:
        x0, x1, y0, y1 = sc["closure"]
        p = np.array([to_px(x0, y0), to_px(x1, y0), to_px(x1, y1), to_px(x0, y1)])
        cv2.fillPoly(R[0], [np.round(p * 4).astype(np.int32)], 0, shift=2)
    for k in range(4):                                                   # 2 dashed lane lines + 2 solid edges
        yb = lo + k * LANE_W
        r = int(round(to_px(0, yb)[1]))
        if 0 <= r < H_PX:
            if k in (0, 3):
                R[1, r, :] = 255
            else:
                R[1, r, (np.arange(W_PX) // 6) % 2 == 0] = 255
    A = sc["agents"][:sc["n_agents"]]
    for ch, dt in ((2, 0.0), (3, -0.5)):
        for x, y, vx, L, W in A:
            xc = x + vx * dt
            p = np.array([to_px(xc - L / 2, y - W / 2), to_px(xc + L / 2, y - W / 2),
                          to_px(xc + L / 2, y + W / 2), to_px(xc - L / 2, y + W / 2)])
            cv2.fillPoly(R[ch], [np.round(p * 4).astype(np.int32)], 255, shift=2)
    return R


def generate(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("raster", "ego", "demo", "label", "oracle", "feasible", "probs", "agents", "n_agents",
                           "road", "closure", "has_closure", "e", "v0", "vd", "kind", "best_progress")}
    while len(out["label"]) < n:
        sc = sample_scene(rng)
        ex = expert(sc, rng)
        if ex is None:
            continue
        out["raster"].append(rasterize(sc))
        out["ego"].append(np.array([sc["v0"] / 10.0], np.float32))
        for k in ("demo", "label", "oracle", "feasible", "probs"):
            out[k].append(ex[k])
        for k in ("agents", "n_agents", "road", "closure", "has_closure", "e", "v0", "vd", "kind", "best_progress"):
            out[k].append(sc[k])
    return {k: np.array(v) for k, v in out.items()}


def scene_at(D: dict, i: int) -> dict:
    """Rebuild the scoring dict of scene i from a generated split."""
    return dict(v0=float(D["v0"][i]), agents=D["agents"][i], n_agents=int(D["n_agents"][i]),
                road=tuple(D["road"][i]), closure=D["closure"][i], has_closure=bool(D["has_closure"][i]),
                best_progress=float(D["best_progress"][i]), e=int(D["e"][i]), kind=str(D["kind"][i]))
