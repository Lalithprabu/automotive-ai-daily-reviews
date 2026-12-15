"""Synthetic BEV detection world for a toy of scene-level conformal box guarantees (arXiv 2612.12332).

Everything here is my construction; the paper's datasets (nuScenes, Waymo) and detectors were not available.

A SCENE is one LiDAR sweep around an ego vehicle at the origin (x forward, y left, metres):
    * a shared CONDITION: clear (50 %), rain (30 %) or fog / heavy spray (20 %), with a severity jitter. It sets point
      noise, point keep rate and clutter for every object in the scene.
    * a shared, UNOBSERVABLE sensor error: an extrinsic yaw bias (tangential shift r * d_theta) and a range bias. One
      object's points cannot reveal it, so box errors are CORRELATED within a scene: the property that makes
      object-level conformal coverage fail at the scene level.
    * 3-20 objects (car / truck / cyclist / pedestrian) with true BEV boxes (x, y, length, width, yaw).
For each object we simulate the LiDAR returns on its sensor-facing edges (with occlusion truncation, Gaussian noise,
dropout and clutter) and a coarse first-stage PROPOSAL box. Objects with < 3 returns are "not detected" and dropped,
as a real detector would never output them.
"""
from __future__ import annotations

import numpy as np

N_PTS = 64                      # max points per object (padded)
CLASSES = ["car", "truck", "cyclist", "pedestrian"]
CLS_P = [0.6, 0.12, 0.1, 0.18]
SIZE = {"car": (4.5, 1.9, 0.35, 0.12), "truck": (10.0, 2.5, 1.8, 0.1), "cyclist": (1.8, 0.7, 0.15, 0.08),
        "pedestrian": (0.7, 0.7, 0.12, 0.12)}            # mean length, width, std length, std width
COND = ["clear", "rain", "fog"]
COND_P = [0.5, 0.3, 0.2]
COND_NOISE = [1.0, 1.8, 3.0]    # point-noise multiplier
COND_KEEP = [0.9, 0.65, 0.4]    # point keep probability
COND_CLUTTER = [0.0, 1.5, 3.0]  # mean clutter points per object
X_RANGE, Y_RANGE = (4.0, 62.0), (-26.0, 26.0)
FEAT_G = 10                     # global per-object features


def box_corners(x, y, l, w, yaw):
    """(...,) arrays -> (..., 4, 2) corners in order front-left, rear-left, rear-right, front-right."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx = np.stack([l / 2, -l / 2, -l / 2, l / 2], -1)
    dy = np.stack([w / 2, w / 2, -w / 2, -w / 2], -1)
    px = x[..., None] + c[..., None] * dx - s[..., None] * dy
    py = y[..., None] + s[..., None] * dx + c[..., None] * dy
    return np.stack([px, py], -1)


def _place_objects(rng, n):
    """Non-overlapping objects on a loose road layout (most aligned with the ego lane, some crossing)."""
    out = []
    tries = 0
    while len(out) < n and tries < 400:
        tries += 1
        cls = rng.choice(4, p=CLS_P)
        L0, W0, sl, sw = SIZE[CLASSES[cls]]
        l, w = max(0.4, L0 + sl * rng.standard_normal()), max(0.4, W0 + sw * rng.standard_normal())
        x, y = rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE)
        if np.hypot(x, y) < 5:
            continue
        u = rng.random()
        if cls == 3:
            yaw = rng.uniform(-np.pi, np.pi)
        elif u < 0.7:
            yaw = rng.choice([0.0, np.pi]) + 0.08 * rng.standard_normal()
        else:
            yaw = rng.choice([np.pi / 2, -np.pi / 2]) + 0.1 * rng.standard_normal()
        r = 0.5 * np.hypot(l, w) + 0.6
        if any(np.hypot(x - o[1], y - o[2]) < r + o[6] for o in out):
            continue
        out.append((cls, x, y, l, w, yaw, r))
    return out


def _edge_points(rng, corners, n, trunc):
    """Sample n points on the sensor-facing edges of one box. corners (4, 2). trunc = visible fraction (occlusion)."""
    edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    vis = []
    centre = corners.mean(0)
    for a, b in edges:
        mid = 0.5 * (a + b)
        nrm = mid - centre                                          # outward normal direction
        if np.dot(nrm, mid) < 0:                                    # faces the sensor at the origin
            vis.append((a, b))
    if not vis:
        return np.zeros((0, 2))
    lens = np.array([np.linalg.norm(b - a) for a, b in vis])
    # concatenate visible edges into one polyline parameter t in [0, total], keep a contiguous visible fraction
    tot = lens.sum()
    start = rng.uniform(0, 1 - trunc) * tot
    t = start + rng.random(n) * trunc * tot
    cum = np.concatenate([[0], np.cumsum(lens)])
    idx = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(vis) - 1)
    fr = (t - cum[idx]) / np.maximum(lens[idx], 1e-6)
    A = np.array([vis[i][0] for i in idx])
    B = np.array([vis[i][1] for i in idx])
    return A + fr[:, None] * (B - A)


def make_scene(rng, n_obj=None, cond=None, sev=None):
    """One scene -> dict with per-object arrays (only detected objects are kept)."""
    cond = rng.choice(3, p=COND_P) if cond is None else cond
    sev = rng.uniform(0.85, 1.15) if sev is None else sev
    nm, keep, clut = COND_NOISE[cond] * sev, COND_KEEP[cond] / sev ** 0.5, COND_CLUTTER[cond] * sev
    d_theta = rng.normal(0, 0.0025 * nm)                            # shared extrinsic yaw bias (rad)
    d_range = rng.normal(0, 0.05 * nm)                              # shared range bias (m)
    n_obj = rng.integers(3, 21) if n_obj is None else n_obj
    objs = _place_objects(rng, n_obj)
    return objects_to_detections(rng, objs, cond, nm, keep, clut, d_theta, d_range)


def objects_to_detections(rng, objs, cond, nm, keep, clut, d_theta, d_range):
    """Simulate returns + proposals for a list of (cls, x, y, l, w, yaw, r). Used by make_scene and the clip."""
    rows = dict(cls=[], gt=[], pts=[], mask=[], prop=[], glob=[])
    for cls, x, y, l, w, yaw, _ in objs:
        corners = box_corners(np.array(x), np.array(y), np.array(l), np.array(w), np.array(yaw))
        rng_m = np.hypot(x, y)
        vis_len = 0.5 * (l + w)
        lam = keep * 900.0 / rng_m ** 1.15 * min(1.0, vis_len / 3.0)
        n = min(N_PTS, rng.poisson(lam))
        trunc = rng.uniform(0.4, 1.0) if rng.random() < 0.25 else 1.0
        p = _edge_points(rng, corners, n, trunc)
        if len(p) > 0:
            sig = 0.03 * nm * (1 + rng_m / 30)
            p = p + rng.normal(0, sig, p.shape)
            # shared sensor error: rotate about the origin by d_theta, scale range by +d_range
            r = np.hypot(p[:, 0], p[:, 1])
            th = np.arctan2(p[:, 1], p[:, 0]) + d_theta
            r = r + d_range
            p = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        nc = rng.poisson(clut) if len(p) >= 3 else 0
        if nc:
            cen = p.mean(0)
            p = np.concatenate([p, cen + rng.normal(0, 1.2, (nc, 2))])[:N_PTS]
        if len(p) < 3:
            continue                                                 # not detected
        # first-stage proposal: centre of the returns + noise, class-prior size, noisy yaw (orientation from road prior)
        cen = p.mean(0) + rng.normal(0, 0.25 * nm, 2)
        L0, W0, _, _ = SIZE[CLASSES[cls]]
        pyaw = yaw + rng.normal(0, 0.06 * nm)
        rows["cls"].append(cls)
        rows["gt"].append([x, y, l, w, yaw])
        rows["prop"].append([cen[0], cen[1], L0, W0, pyaw])
        # points in the proposal frame
        c, s = np.cos(pyaw), np.sin(pyaw)
        q = p - cen
        loc = np.stack([c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]], 1)
        pad = np.zeros((N_PTS, 2))
        pad[: len(loc)] = loc
        m = np.zeros(N_PTS, bool)
        m[: len(loc)] = True
        rows["pts"].append(pad)
        rows["mask"].append(m)
        rng_c = np.hypot(*cen)
        bearing = np.arctan2(cen[1], cen[0]) - pyaw                   # viewing angle in the proposal frame
        oh = np.eye(4)[cls]
        rows["glob"].append([rng_c / 60, np.cos(bearing), np.sin(bearing), len(p) / N_PTS, L0 / 10, W0 / 3, *oh])
    out = {k: np.asarray(v, np.float32) for k, v in rows.items() if k != "cls"}
    out["cls"] = np.asarray(rows["cls"], np.int64)
    out["cond"] = cond
    return out


def make_split(n_scenes, seed):
    """Flat object arrays + scene index. Scenes with < 3 detected objects are skipped."""
    rng = np.random.default_rng(seed)
    acc = dict(cls=[], gt=[], pts=[], mask=[], prop=[], glob=[], scene=[], cond=[])
    sid = 0
    while sid < n_scenes:
        sc = make_scene(rng)
        n = len(sc["cls"])
        if n < 3:
            continue
        for k in ("cls", "gt", "pts", "mask", "prop", "glob"):
            acc[k].append(sc[k])
        acc["scene"].append(np.full(n, sid))
        acc["cond"].append(np.full(n, sc["cond"]))
        sid += 1
    return {k: np.concatenate(v) for k, v in acc.items()}
