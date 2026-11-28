"""Synthetic ego-centric 3D semantic occupancy sequences for 4D occupancy forecasting (my construction).

The GeoTex abstract (arXiv 2611.33693) is about forecasting how a 3D semantic occupancy grid evolves around a
driving ego vehicle. No benchmark (e.g. Occ3D-nuScenes) is bundled here, so this file builds a small, fully
synthetic stand-in whose columns have the structure the paper says matters:

  WORLD (a straight urban street, x = forward, y = lateral, z = up)
    ground   road (4 lanes, y 10..21), sidewalks (y 7..9, 22..24), terrain beyond
    static   buildings of varying height (3-8 voxels), trees (trunk + canopy: occupied, EMPTY, occupied in one
             column), overhead sign gantries / bridges (road at z = 0, EMPTY z 1-5, structure at z 6-7)
    dynamic  cars (2 x 4 x 2), trucks (2 x 7 x 3) in 2 same-direction and 2 oncoming lanes, with random braking;
             pedestrians walking along sidewalks, some crossing at a crosswalk
  EGO      drives in lane 1 at 0.6-2.2 cells / step with smooth random acceleration; its own body is not voxelised.
           The ego's future displacement (its plan) is given to every model as conditioning.

  GRID     ego-centric, X = 32 (8 behind, 24 ahead), Y = 32, Z = 8 voxels. dt = 0.5 s.
           3 observed frames (1.0 s), 6 future frames (3.0 s).

Classes (10): 0 empty, 1 road, 2 sidewalk, 3 terrain, 4 building, 5 vegetation, 6 car, 7 truck, 8 pedestrian,
9 overhead.  Arrays are uint8 (T, Z, X, Y).
"""
from __future__ import annotations

import numpy as np

X, Y, Z = 32, 32, 8
EGO_X = 8                      # ego's grid row (x index)
T_OBS, T_FUT = 3, 6
DT = 0.5
N_CLS = 10
CLASSES = ["empty", "road", "sidewalk", "terrain", "building", "vegetation", "car", "truck", "pedestrian",
           "overhead"]
LANES_Y = [10.0, 13.0, 16.0, 19.0]          # lane left edges; lanes 0, 1 go +x, lanes 2, 3 oncoming
EGO_LANE = 1


def _box(g, x0, x1, y0, y1, z0, z1, c):
    """Paint an integer box [x0, x1) x [y0, y1) x [z0, z1) of class c into g (Z, L, Y), clipped."""
    L = g.shape[1]
    x0, x1 = max(int(x0), 0), min(int(x1), L)
    y0, y1 = max(int(y0), 0), min(int(y1), Y)
    if x0 < x1 and y0 < y1:
        g[z0:z1, x0:x1, y0:y1] = c


def static_world(rng, L):
    """Static street of length L (world x cells). -> (Z, L, Y) uint8."""
    g = np.zeros((Z, L, Y), np.uint8)
    g[0, :, :] = 3
    g[0, :, 7:10] = 2
    g[0, :, 22:25] = 2
    g[0, :, 10:22] = 1
    for side in (0, 1):                                            # buildings / trees on both outer strips
        x = rng.integers(0, 6)
        while x < L:
            kind = rng.random()
            if kind < 0.55:                                        # building block
                w, d, h = rng.integers(4, 11), rng.integers(3, 8), rng.integers(3, 9)
                y0 = 7 - d if side == 0 else 25
                y0 = max(y0 - rng.integers(0, 2), 0) if side == 0 else y0 + rng.integers(0, 2)
                _box(g, x, x + w, y0, y0 + d, 1, h, 4)
                x += w + rng.integers(1, 4)
            elif kind < 0.85:                                      # tree: trunk + canopy
                yc = rng.integers(1, 6) if side == 0 else rng.integers(26, 31)
                top = rng.integers(4, 7)
                _box(g, x + 1, x + 2, yc, yc + 1, 1, top - 1, 5)   # trunk
                _box(g, x, x + 3, yc - 1, yc + 2, top - 1, top + 1, 5)   # canopy (empty below it)
                x += rng.integers(3, 6)
            else:
                x += rng.integers(2, 6)
    gx = rng.integers(10, 40)                                      # overhead gantries / bridges
    while gx < L:
        thick = 2 if rng.random() < 0.3 else 1
        _box(g, gx, gx + 1 + thick, 8, 9, 1, 7, 9)                 # left post (on the sidewalk)
        _box(g, gx, gx + 1 + thick, 23, 24, 1, 7, 9)               # right post
        _box(g, gx, gx + 1 + thick, 8, 24, 8 - thick, 8, 9)        # beam over the road
        gx += rng.integers(25, 60)
    return g


def make_agents(rng, L, ego_x0):
    """Dynamic agents as dicts with continuous world position and per-step speed."""
    ags = []
    for lane in range(4):
        sgn = 1.0 if lane < 2 else -1.0
        x = rng.uniform(-10, 0) + ego_x0
        while x < L:
            truck = rng.random() < 0.2
            ln = 7 if truck else 4
            if not (lane == EGO_LANE and abs(x - ego_x0) < 8):
                v = sgn * (rng.uniform(0.4, 2.0) if lane < 2 else rng.uniform(1.0, 2.6))
                ags.append(dict(kind=7 if truck else 6, x=x, y=LANES_Y[lane] + 0.5, w=2, l=ln,
                                h=3 if truck else 2, v=v, v0=v, brake=0))
            x += ln + rng.uniform(4, 18)
    for side, ys in ((0, (7, 9)), (1, (22, 24))):
        for _ in range(rng.integers(2, 7)):
            ags.append(dict(kind=8, x=rng.uniform(ego_x0 - 8, L), y=float(rng.integers(*ys)), w=1, l=1, h=2,
                            v=rng.choice([-1, 1]) * rng.uniform(0.3, 0.7), v0=0.0, brake=0, vy=0.0,
                            cross=rng.random() < 0.25, side=side))
    return ags


def step_agents(ags, rng):
    for a in ags:
        if a["kind"] == 8:
            if a.get("cross") and a["vy"] == 0.0 and rng.random() < 0.08:
                a["vy"] = 0.6 if a["side"] == 0 else -0.6       # start crossing the road
                a["v"] = 0.0
            a["x"] += a["v"]
            a["y"] += a["vy"]
            if a["vy"] != 0.0 and (a["y"] > 23 or a["y"] < 8):
                a["vy"] = 0.0
                a["v"] = rng.choice([-1, 1]) * 0.5
        else:
            if a["brake"] == 0 and rng.random() < 0.04:
                a["brake"] = int(rng.integers(3, 8))
            target = 0.0 if a["brake"] > 0 else a["v0"]
            a["v"] += np.clip(target - a["v"], -0.5, 0.35)
            a["brake"] = max(a["brake"] - 1, 0)
            a["x"] += a["v"]


def render(static, ags, ego_x):
    """Ego-centric grid (Z, X, Y) at continuous ego position ego_x."""
    e = int(round(ego_x))
    g = np.zeros((Z, X, Y), np.uint8)
    lo = e - EGO_X
    src0, src1 = max(lo, 0), min(lo + X, static.shape[1])
    g[:, src0 - lo:src1 - lo] = static[:, src0:src1]
    for a in ags:
        gx = int(round(a["x"])) - e + EGO_X
        gy = int(round(a["y"]))
        if a["kind"] == 8:
            _box(g, gx, gx + 1, gy, gy + 1, 1, 3, 8)                      # 1 x 1 x 2 voxels
        else:
            _box(g, gx, gx + a["l"], gy, gy + a["w"], 1, 1 + a["h"], a["kind"])
    return g


def rollout(rng, T, agents=False):
    """agents=True additionally returns, per frame, the vehicle / pedestrian boxes in GRID coordinates
    (list of (id, kind, x, y, l, w) with continuous x, y) for drawing tracking boxes and true paths.
    -> occ (T, Z, X, Y) uint8, ego_dx (T,) float32: ego displacement from step t-1 to t (dx[0] = 0),
    ego_x (T,) float32: absolute ego position (the grid is cut at round(ego_x))."""
    v = rng.uniform(0.6, 2.2)
    L = int(T * 2.6 + X + 40)
    static = static_world(rng, L)
    ego_x = rng.uniform(EGO_X + 2, EGO_X + 10)
    ags = make_agents(rng, L, ego_x)
    for a in ags:                                                  # the ego's own lane slot is free
        if a["kind"] != 8 and abs(a["y"] - (LANES_Y[EGO_LANE] + 0.5)) < 0.1 and abs(a["x"] - ego_x) < 6:
            a["x"] += 12
    occ, dxs, exs, boxes = [], [], [], []
    for t in range(T):
        if t > 0:
            v = float(np.clip(v + rng.normal(0, 0.15), 0.4, 2.4))
            ego_x += v
            step_agents(ags, rng)
            dxs.append(v)
        else:
            dxs.append(0.0)
        occ.append(render(static, ags, ego_x))
        exs.append(ego_x)
        if agents:
            e = round(ego_x)
            boxes.append([(i, a["kind"], a["x"] - e + EGO_X, a["y"], a["l"], a["w"]) for i, a in enumerate(ags)])
    out = (np.stack(occ), np.array(dxs, np.float32), np.array(exs, np.float32))
    return out + (boxes,) if agents else out


def _worker(args):
    n, T, seed = args
    rng = np.random.default_rng(seed)
    o, d, e = zip(*[rollout(rng, T) for _ in range(n)])
    return np.stack(o), np.stack(d), np.stack(e)


def make_dataset(n, T, seed, workers=2):
    from multiprocessing import Pool
    chunk = max(n // (workers * 4), 1)
    sizes = [min(chunk, n - i) for i in range(0, n, chunk)]
    with Pool(workers) as p:
        parts = p.map(_worker, [(s, T, seed * 100000 + i) for i, s in enumerate(sizes)])
    return tuple(np.concatenate([q[i] for q in parts]) for i in range(3))


def windows(n_roll, T, w=T_OBS + T_FUT, stride=1):
    """All (rollout, start) pairs for sliding windows of length w."""
    return [(r, s) for r in range(n_roll) for s in range(0, T - w + 1, stride)]


if __name__ == "__main__":
    import time
    t = time.time()
    occ, dx, ex = _worker((20, 20, 0))
    print(occ.shape, dx.shape, f"{(time.time() - t) / 20 * 1000:.1f} ms / rollout")
    frac = np.bincount(occ.ravel(), minlength=N_CLS) / occ.size
    print({c: f"{f:.4f}" for c, f in zip(CLASSES, frac)})
