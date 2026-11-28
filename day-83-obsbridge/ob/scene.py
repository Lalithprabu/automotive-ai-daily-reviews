"""Synthetic ego-view pedestrian scenes with corrupted observation histories (my construction).

The ObsBridge abstract (arXiv 2611.32447) is about pedestrians seen from a moving ego camera, where occlusion, limited
field of view and tracking errors corrupt the observed history. This file builds that setting in 2D:

  WORLD     an ego (walking robot / slow vehicle, 0.4-1.4 m/s, slowly drifting yaw) moves through 4-10 pedestrians
            driven by a social-force model (goal attraction, mutual repulsion, ego avoidance). Pedestrians switch goals
            or stop at random, so futures are multimodal. dt = 0.4 s, 8 observed steps (3.2 s), 12 future (4.8 s).
  CAMERA    90 deg horizontal field of view, 0.5-15 m range, mounted on the ego.
  CORRUPTION
            * out of view                      -> no detection
            * occluded by a closer pedestrian  -> no detection (85% when the angular extents overlap)
            * track loss bursts (30% of agents get a 1-4 step gap) + 8% random misses
            * monocular depth noise sigma = 0.05 + 0.03 r  along the line of sight, bearing noise 0.6 deg
            * identity switches: 4% of detections take the position of a nearby other pedestrian (or jump 1 m)

Everything is expressed in the ego frame at the LAST observed step t0 (x forward, y left).

Per-step observation features (7):  [x, y in t0 frame | x, y in the ego frame of THAT step | u = bearing / FOV,
inverse depth 1/r (proportional to bounding-box height) | visibility flag]. Invisible steps are zeros.
"agent-relative and ego-relative positions, image-plane locations and visibility states" = the abstract's list.
"""
from __future__ import annotations

import numpy as np

DT = 0.4
T_OBS, T_FUT = 8, 12
N_MAX = 10
FOV = np.deg2rad(45.0)           # half-angle
R_MIN, R_MAX = 0.5, 15.0
N_FEAT = 7
SUB = 4                          # physics sub-steps per DT


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


# --------------------------------------------------------------------------------------------- world simulation
def init_world(rng, n=None):
    n = int(rng.integers(4, N_MAX + 1)) if n is None else n
    pos = np.stack([rng.uniform(1.0, 14.0, n), rng.uniform(-7.0, 7.0, n)], 1)
    goal = np.stack([rng.uniform(-2.0, 20.0, n), rng.uniform(-9.0, 9.0, n)], 1)
    vpref = rng.uniform(0.6, 1.5, n)
    d = goal - pos
    vel = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6) * vpref[:, None]
    return dict(pos=pos, vel=vel, goal=goal, vpref=vpref, stop=np.zeros(n, int),
                ego=np.array([0.0, 0.0]), yaw=rng.normal(0, 0.1), v_ego=rng.uniform(0.4, 1.4),
                yaw_rate=rng.normal(0, 0.04))


def step_world(w, rng):
    """Advance by DT with SUB social-force sub-steps. Returns a new dict (input unchanged)."""
    w = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in w.items()}
    n = len(w["pos"])
    # behaviour events (make futures multimodal)
    turn = rng.random(n) < 0.04
    w["goal"][turn] = w["pos"][turn] + rng.uniform(-8, 8, (turn.sum(), 2))
    start_stop = (rng.random(n) < 0.015) & (w["stop"] == 0)
    w["stop"][start_stop] = rng.integers(3, 9, start_stop.sum())
    reached = np.linalg.norm(w["goal"] - w["pos"], axis=1) < 1.0
    w["goal"][reached] = w["pos"][reached] + rng.uniform(-8, 8, (reached.sum(), 2))
    h = DT / SUB
    for _ in range(SUB):
        d = w["goal"] - w["pos"]
        e = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        vdes = e * (w["vpref"] * (w["stop"] == 0))[:, None]
        f = (vdes - w["vel"]) / 0.5
        diff = w["pos"][:, None] - w["pos"][None]                                 # (n, n, 2)
        dist = np.linalg.norm(diff, axis=2) + np.eye(n) * 1e3
        f += (2.0 * np.exp(-(dist - 0.6) / 0.3)[..., None] * diff / dist[..., None]).sum(1)
        de = w["pos"] - w["ego"]
        dd = np.linalg.norm(de, axis=1, keepdims=True)
        f += 3.0 * np.exp(-(dd - 0.9) / 0.4) * de / np.maximum(dd, 1e-6)
        w["vel"] = w["vel"] + h * f
        sp = np.linalg.norm(w["vel"], axis=1, keepdims=True)
        w["vel"] = w["vel"] * np.minimum(1.0, 2.0 / np.maximum(sp, 1e-6))
        w["pos"] = w["pos"] + h * w["vel"]
        w["yaw"] += h * w["yaw_rate"]
        w["ego"] = w["ego"] + h * w["v_ego"] * np.array([np.cos(w["yaw"]), np.sin(w["yaw"])])
    w["stop"] = np.maximum(w["stop"] - 1, 0)
    w["yaw_rate"] = float(np.clip(w["yaw_rate"] + rng.normal(0, 0.02), -0.15, 0.15))
    return w


def rollout(rng, steps, warm=4, n=None):
    """-> peds (steps, n, 2) world, ego (steps, 2), yaw (steps,)"""
    w = init_world(rng, n)
    for _ in range(warm):
        w = step_world(w, rng)
    P, E, Y = [], [], []
    for _ in range(steps):
        P.append(w["pos"].copy()); E.append(w["ego"].copy()); Y.append(w["yaw"])
        w = step_world(w, rng)
    return np.array(P), np.array(E), np.array(Y)


# --------------------------------------------------------------------------------------------- camera / corruption
def to_ego(p, e, yaw):
    """world points (..., 2) -> ego frame of pose (e, yaw)"""
    return (p - e) @ rot(yaw)                                                   # == R(-yaw) (p - e)


def from_ego(q, e, yaw):
    return q @ rot(yaw).T + e


def observe(P, E, Y, rng, t0):
    """Corrupted detections for history steps t0-7..t0.

    P (T, n, 2) world pedestrians, E (T, 2), Y (T,).
    Returns feats (n, T_OBS, 7), vis (n, T_OBS) bool, occl (n, T_OBS) bool (occluded by another pedestrian),
            in_view (n, T_OBS) bool.
    """
    n = P.shape[1]
    ks = range(t0 - T_OBS + 1, t0 + 1)
    feats = np.zeros((n, T_OBS, N_FEAT), np.float32)
    vis = np.zeros((n, T_OBS), bool)
    occl = np.zeros((n, T_OBS), bool)
    inview = np.zeros((n, T_OBS), bool)
    gap = np.full(n, -1)
    has_gap = rng.random(n) < 0.3
    gap[has_gap] = rng.integers(0, T_OBS, has_gap.sum())
    glen = rng.integers(1, 5, n)
    for j, k in enumerate(ks):
        q = to_ego(P[k], E[k], Y[k])                                            # (n, 2) ego frame of step k
        r = np.linalg.norm(q, axis=1)
        b = np.arctan2(q[:, 1], q[:, 0])
        iv = (r > R_MIN) & (r < R_MAX) & (np.abs(b) < FOV)
        oc = np.zeros(n, bool)
        for i in range(n):
            closer = iv & (r < r[i])
            overlap = np.abs(b - b[i]) < (0.25 / np.maximum(r, 0.1) + 0.25 / max(r[i], 0.1))
            if (closer & overlap).any():
                oc[i] = rng.random() < 0.85
        lost = (gap >= 0) & (j >= gap) & (j < gap + glen)
        v = iv & ~oc & ~lost & (rng.random(n) > 0.08)
        # noisy measurement in the step-k ego frame
        rn = r + rng.normal(0, 1, n) * (0.05 + 0.03 * r)
        bn = b + rng.normal(0, np.deg2rad(0.6), n)
        qn = np.stack([rn * np.cos(bn), rn * np.sin(bn)], 1)
        sw = v & (rng.random(n) < 0.04)                                          # identity switch
        for i in np.where(sw)[0]:
            dd = np.linalg.norm(q - q[i], axis=1)
            dd[i] = 1e9
            jn = int(np.argmin(dd))
            qn[i] = q[jn] if dd[jn] < 2.0 else q[i] + rng.normal(0, 1, 2) / np.sqrt(2) * 1.0
        rn, bn = np.linalg.norm(qn, axis=1), np.arctan2(qn[:, 1], qn[:, 0])
        cur = to_ego(from_ego(qn, E[k], Y[k]), E[t0], Y[t0])                     # into the t0 frame (odometry)
        f = np.concatenate([cur, qn, (bn / FOV)[:, None], (1.0 / np.maximum(rn, 0.3))[:, None],
                            np.ones((n, 1))], 1)
        feats[v, j] = f[v]
        vis[:, j], occl[:, j], inview[:, j] = v, oc & iv, iv
    return feats, vis, occl, inview


def make_sample(rng, n=None):
    T = T_OBS + T_FUT
    P, E, Y = rollout(rng, T, n=n)
    t0 = T_OBS - 1
    feats, vis, _, _ = observe(P, E, Y, rng, t0)
    loc = to_ego(P, E[t0], Y[t0])                                                # (T, n, 2) t0 frame
    n = P.shape[1]
    out = dict(feats=np.zeros((N_MAX, T_OBS, N_FEAT), np.float32),
               hist=np.zeros((N_MAX, T_OBS, 2), np.float32), fut=np.zeros((N_MAX, T_FUT, 2), np.float32),
               vis=np.zeros((N_MAX, T_OBS), bool), mask=np.zeros(N_MAX, bool))
    out["feats"][:n], out["vis"][:n] = feats, vis
    out["hist"][:n] = loc[:T_OBS].transpose(1, 0, 2)
    out["fut"][:n] = loc[T_OBS:].transpose(1, 0, 2)
    out["mask"][:n] = vis.sum(1) >= 2                                            # a tracker needs >= 2 detections
    return out


def _worker(args):
    n, seed = args
    rng = np.random.default_rng(seed)
    s = [make_sample(rng) for _ in range(n)]
    return {k: np.stack([x[k] for x in s]) for k in s[0]}


def make_dataset(n, seed, workers=2, chunk=500):
    from multiprocessing import Pool
    sizes = [min(chunk, n - i) for i in range(0, n, chunk)]
    with Pool(workers) as p:
        parts = p.map(_worker, [(s, seed * 100000 + i) for i, s in enumerate(sizes)])
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


if __name__ == "__main__":
    import time
    t = time.time()
    d = _worker((200, 0))
    print({k: v.shape for k, v in d.items()}, f"{(time.time() - t) / 200 * 1000:.1f} ms/scene")
    m = d["mask"]
    print("agents/scene", m.sum(1).mean(), "visible history share", d["vis"][m].mean())
    err = np.linalg.norm(d["feats"][..., :2] - d["hist"], axis=-1)[d["vis"]]
    print("detection error (m): median", np.median(err), "p95", np.percentile(err, 95))
