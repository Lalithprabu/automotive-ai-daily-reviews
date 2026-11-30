"""Synthetic signalised intersection watched by two roadside RGB cameras at OPPOSITE CORNERS.

Everything in this file is my construction (the paper uses a Blender benchmark built from SIND trajectories, R3ST++,
and TUMTraf-V2X). It produces, at 10 Hz:
  * ground-truth agents (cars, vans, cyclists, pedestrians) with 3-D boxes and BEV centres
  * per-camera 2-D detections (pinhole projection of the 3-D box, pixel noise, misses, occlusion drops, class flips)
  * a cross-camera matching step (Hungarian on ground-plane points), which sometimes pairs the wrong objects

World frame: x east, y north, z up, metres, origin = centre of the junction. Right-hand traffic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

DT = 0.1                 # 10 Hz, as in the paper
T_OBS, T_FUT = 12, 12    # 12 observed + 12 predicted frames (the paper's setting)
ROI = 30.0               # agents inside |x|, |y| <= ROI are "in the scene"
BOX = 8.0                # half-size of the junction box; stop lines at 8 m
LANE = 3.5
CYCLE = (20.0, 3.0, 20.0, 3.0)   # NS green, all-red, EW green, all-red
CLASSES = ("car", "van", "cyclist", "ped")
DIMS = {"car": (4.5, 1.8, 1.5), "van": (6.0, 2.2, 2.6), "cyclist": (1.8, 0.6, 1.7), "ped": (0.5, 0.5, 1.75)}
IMG_W, IMG_H, FOCAL = 1280, 720, 760.0


# ============================================================================== cameras
@dataclass
class Camera:
    """Pinhole camera. R maps world -> camera (x right, y down, z forward)."""
    pos: np.ndarray
    R: np.ndarray
    f: float = FOCAL
    cx: float = IMG_W / 2
    cy: float = IMG_H / 2

    @staticmethod
    def look_at(pos, target):
        pos, target = np.asarray(pos, float), np.asarray(target, float)
        z = target - pos
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return Camera(pos, np.stack([x, y, z]))

    def project(self, P):
        """P (..., 3) world -> (u, v) (..., 2) pixels and depth (...)."""
        Pc = (np.asarray(P) - self.pos) @ self.R.T
        z = Pc[..., 2]
        zs = np.where(z > 1e-3, z, 1e-3)
        return np.stack([self.f * Pc[..., 0] / zs + self.cx, self.f * Pc[..., 1] / zs + self.cy], -1), z

    def ipm(self, uv):
        """Inverse perspective mapping: intersect the pixel ray with the ground plane z = 0. uv (..., 2) -> (..., 2).
        This is the classic geometric baseline: the bottom-centre of a 2-D box is assumed to touch the ground."""
        uv = np.asarray(uv, float)
        d = np.stack([(uv[..., 0] - self.cx) / self.f, (uv[..., 1] - self.cy) / self.f, np.ones(uv.shape[:-1])], -1)
        dw = d @ self.R                                    # camera -> world direction
        t = -self.pos[2] / np.minimum(dw[..., 2], -1e-3)   # rays above the horizon are clamped far away
        return (self.pos[:2] + t[..., None] * dw[..., :2])


def make_cameras():
    """Two cameras on 8 m poles at opposite corners (SW and NE), both looking at the centre of the junction."""
    return [Camera.look_at([-17.0, -17.0, 8.0], [0, 0, 0]), Camera.look_at([17.0, 17.0, 8.0], [0, 0, 0])]


# ============================================================================== paths
def _rot(k):
    c, s = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
    return np.array([[c, -s], [s, c]])


def _poly(segments, step=0.1):
    pts = np.concatenate(segments, 0)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)


def make_path(arm, turn, lane_x=LANE / 2, r_right=None):
    """Polyline for an agent entering from `arm` (0 S, 1 E, 2 N, 3 W) going straight / left / right.
    Built for the south approach (heading north at x = lane_x) and rotated by arm * 90 deg."""
    L = 75.0
    a = [np.array([[lane_x, -L], [lane_x, -BOX]])]
    if turn == "straight":
        a.append(np.array([[lane_x, -BOX], [lane_x, L]]))
    elif turn == "right":
        c = np.array([BOX, -BOX])
        r = BOX - lane_x
        th = np.linspace(math.pi, math.pi / 2, 40)
        a.append(c + r * np.stack([np.cos(th), np.sin(th)], 1))
        a.append(np.array([[BOX, -BOX + r], [L, -BOX + r]]))
    else:  # left
        c = np.array([-BOX, -BOX])
        r = BOX + lane_x
        th = np.linspace(0, math.pi / 2, 60)
        a.append(c + r * np.stack([np.cos(th), np.sin(th)], 1))
        a.append(np.array([[-BOX, -BOX + r], [-L, -BOX + r]]))
    p = _poly(a)
    return p @ _rot(arm).T


def make_crosswalk(arm, direction):
    """Pedestrian path across `arm` on the crosswalk 10 m from the centre, kerb to kerb (plus 3 m of footpath)."""
    y = -10.5
    xs = np.array([-11.0, 11.0]) if direction > 0 else np.array([11.0, -11.0])
    p = _poly([np.array([[xs[0], y - 4.0], [xs[0], y]]), np.array([[xs[0], y], [xs[1], y]]),
               np.array([[xs[1], y], [xs[1], y - 4.0]])])
    return p @ _rot(arm).T


def light(arm, t, offset=0.0):
    """1 if the approach `arm` has a red light at time t. NS (arms 0, 2) are green first."""
    tc = (t + offset) % sum(CYCLE)
    ns_green = tc < CYCLE[0]
    ew_green = CYCLE[0] + CYCLE[1] <= tc < CYCLE[0] + CYCLE[1] + CYCLE[2]
    return int(not (ns_green if arm % 2 == 0 else ew_green))


# ============================================================================== agents
@dataclass
class Agent:
    id: int
    cls: str
    path: np.ndarray
    arm: int
    v0: float
    s: float = 0.0
    v: float = 0.0
    stop_s: float = 1e9           # arc length of the stop line / kerb on this path
    is_ped: bool = False
    rec: list = field(default_factory=list)   # (t, x, y, yaw)

    def pos(self, s=None):
        s = self.s if s is None else s
        i = min(int(s / 0.1), len(self.path) - 2)
        f = s / 0.1 - i
        p = self.path[i] * (1 - f) + self.path[i + 1] * f
        d = self.path[i + 1] - self.path[i]
        return p, math.atan2(d[1], d[0])


def simulate(seed, duration=600.0, rates=(0.16, 0.035, 0.07)):
    """Run the junction for `duration` s. rates = spawn rate per second per arm for (motor vehicles, cyclists,
    pedestrians per crosswalk). Returns the list of agents (with 10 Hz records) and the signal offset."""
    rng = np.random.default_rng(seed)
    offset = float(rng.uniform(0, sum(CYCLE)))
    agents, live, nid = [], [], 0
    n = int(round(duration / DT))
    for k in range(n):
        t = k * DT
        for arm in range(4):                                   # ---- spawning
            if rng.random() < rates[0] * DT:
                cls = "van" if rng.random() < 0.18 else "car"
                turn = rng.choice(["straight", "left", "right"], p=[0.55, 0.25, 0.2])
                path = make_path(arm, turn)
                v0 = float(rng.uniform(9.0, 13.0) if turn == "straight" else rng.uniform(6.5, 9.0))
                a = Agent(nid, cls, path, arm, v0, s=0.0, v=v0 * 0.9, stop_s=75.0 - BOX - 1.0)
                if _free(live, a, 12.0):
                    agents.append(a), live.append(a)
                    nid += 1
            if rng.random() < rates[1] * DT:
                turn = rng.choice(["straight", "right"], p=[0.7, 0.3])
                path = make_path(arm, turn, lane_x=LANE - 0.4)
                a = Agent(nid, "cyclist", path, arm, float(rng.uniform(4.0, 6.5)), v=4.0, stop_s=75.0 - BOX - 1.0)
                if _free(live, a, 6.0):
                    agents.append(a), live.append(a)
                    nid += 1
            if rng.random() < rates[2] * DT:
                path = make_crosswalk(arm, rng.choice([-1, 1]))
                a = Agent(nid, "ped", path, arm, float(rng.uniform(1.1, 1.6)), v=1.2, stop_s=3.6, is_ped=True)
                path += rng.normal(0, 0.25, 2)                 # people do not walk on the exact centreline
                agents.append(a), live.append(a)
                nid += 1
        for a in live:                                          # ---- dynamics
            if a.is_ped:
                # pedestrians cross the arm while that arm's traffic is red, wait at the kerb otherwise
                red = light(a.arm, t, offset)
                wait = (not red) and a.s < a.stop_s and a.stop_s - a.s < 0.6
                a.v = 0.0 if wait else a.v0
            else:
                gap, vl = 1e9, 0.0
                for b in live:      # leader: same arm and lane; paths share arc length up to the stop line
                    if b is a or b.is_ped or b.arm != a.arm or False:
                        continue
                    if (b.cls == "cyclist") != (a.cls == "cyclist"):
                        continue
                    same = b.path is a.path or (a.s < a.stop_s + 2 and b.s < a.stop_s + 6)
                    ds = b.s - a.s
                    if same and 0 < ds < gap + DIMS[b.cls][0]:
                        gap, vl = ds - DIMS[b.cls][0], b.v
                if light(a.arm, t, offset) and a.s < a.stop_s:
                    dstop = a.stop_s - a.s
                    if dstop > a.v * a.v / (2 * 4.5) - 1.0:     # can still stop comfortably -> virtual leader
                        if dstop < gap:
                            gap, vl = dstop, 0.0
                acc = _idm(a.v, a.v0, gap, vl)
                a.v = max(0.0, a.v + acc * DT)
            a.s += a.v * DT
            p, yaw = a.pos()
            a.rec.append((t, p[0], p[1], yaw))
        live = [a for a in live if a.s < (len(a.path) - 2) * 0.1]
    return agents, offset


def _free(live, a, d):
    p, _ = a.pos()
    return all(np.linalg.norm(b.pos()[0] - p) > d for b in live)


def _idm(v, v0, gap, vl, amax=1.8, b=2.5, s0=2.0, T=1.2):
    ss = s0 + max(0.0, v * T + v * (v - vl) / (2 * math.sqrt(amax * b)))
    return amax * (1 - (v / v0) ** 4 - (ss / max(gap, 0.1)) ** 2)


# ============================================================================== frames, detections, matching
def to_frames(agents, n_frames):
    """Dense arrays: X (N, n, 4) = (x, y, yaw, valid) for every agent and frame; cls (N,) class index."""
    N = len(agents)
    X = np.zeros((N, n_frames, 4), np.float32)
    for i, a in enumerate(agents):
        r = np.asarray(a.rec)
        k = np.round(r[:, 0] / DT).astype(int)
        m = k < n_frames
        X[i, k[m], :3] = r[m, 1:4]
        X[i, k[m], 3] = 1.0
    inroi = (np.abs(X[..., 0]) <= ROI) & (np.abs(X[..., 1]) <= ROI)
    X[..., 3] *= inroi
    return X, np.array([CLASSES.index(a.cls) for a in agents])


def box_corners(x, y, yaw, cls):
    """(M,) arrays -> (M, 8, 3) corners of the 3-D boxes."""
    L = np.array([DIMS[CLASSES[c]][0] for c in cls])
    W = np.array([DIMS[CLASSES[c]][1] for c in cls])
    H = np.array([DIMS[CLASSES[c]][2] for c in cls])
    sx = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * 0.5
    sy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * 0.5
    sz = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    lx, ly = sx[None] * L[:, None], sy[None] * W[:, None]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    return np.stack([x[:, None] + c * lx - s * ly, y[:, None] + s * lx + c * ly, sz[None] * H[:, None]], -1)


def detect(cam, X_t, cls, rng, px_sigma=1.5, rel_sigma=0.02, p_miss=0.03, p_flip=0.04):
    """One camera, one frame. X_t (N, 4). Returns dict agent index -> (box [u1, v1, u2, v2], detected class,
    occluded fraction). Boxes are the projected 3-D box, clipped, with noise; heavily occluded or mostly
    off-image objects are dropped."""
    idx = np.where(X_t[:, 3] > 0)[0]
    if len(idx) == 0:
        return {}
    C = box_corners(X_t[idx, 0], X_t[idx, 1], X_t[idx, 2], cls[idx])
    uv, z = cam.project(C)
    front = (z > 0.5).all(1)
    u1, v1 = uv[..., 0].min(1), uv[..., 1].min(1)
    u2, v2 = uv[..., 0].max(1), uv[..., 1].max(1)
    full = np.maximum(u2 - u1, 1) * np.maximum(v2 - v1, 1)
    cu1, cv1, cu2, cv2 = np.clip(u1, 0, IMG_W), np.clip(v1, 0, IMG_H), np.clip(u2, 0, IMG_W), np.clip(v2, 0, IMG_H)
    vis = front & ((cu2 - cu1) * (cv2 - cv1) / full > 0.6) & ((cv2 - cv1) > 8)
    depth = np.linalg.norm(X_t[idx, :2] - cam.pos[:2], axis=1)
    out = {}
    for j in np.where(vis)[0]:
        occ = 0.0                                           # fraction of box j covered by nearer boxes
        for k in np.where(vis & (depth < depth[j]))[0]:
            iw = max(0.0, min(cu2[j], cu2[k]) - max(cu1[j], cu1[k]))
            ih = max(0.0, min(cv2[j], cv2[k]) - max(cv1[j], cv1[k]))
            occ = max(occ, iw * ih / ((cu2[j] - cu1[j]) * (cv2[j] - cv1[j])))
        if rng.random() < p_miss or (occ > 0.55 and rng.random() < 0.85):
            continue
        b = np.array([cu1[j], cv1[j], cu2[j], cv2[j]])
        sz = np.array([cu2[j] - cu1[j], cv2[j] - cv1[j]] * 2)
        b = b + rng.normal(0, 1, 4) * (px_sigma + rel_sigma * sz)
        if occ > 0.25:                                       # partial occlusion cuts the visible box
            b[rng.integers(0, 4)] += rng.normal(0, 0.25) * sz[0]
        c = int(cls[idx[j]])
        if rng.random() < p_flip:
            c = int(rng.integers(0, 4))
        out[int(idx[j])] = (b.astype(np.float32), c, float(occ))
    return out


def bottom_centre(b):
    return np.array([(b[0] + b[2]) / 2, b[3]])


HALF_DEPTH = np.array([1.5, 2.0, 0.5, 0.25])    # typical centre-to-near-edge distance per class (orientation unknown)


def ground_point(cam, b, c):
    """Size-compensated IPM: back-project the box bottom-centre, then push the point AWAY from the camera by the
    class's typical half-depth (the bottom edge of a box is the object's nearest ground point, not its centre).
    This is the stronger geometric baseline and what the matcher uses."""
    g = cam.ipm(bottom_centre(b))
    r = g - cam.pos[:2]
    return g + HALF_DEPTH[c] * r / max(np.linalg.norm(r), 1e-3)


def match(cams, dets_a, dets_b, gate=3.5):
    """Cross-camera association by Hungarian matching of IPM ground points (my stand-in for the paper's
    cross-camera matching block). Detections carry the agent index only so we can SCORE the matching later;
    the matcher itself never looks at it. Returns a list of (key_a or None, key_b or None)."""
    ka, kb = list(dets_a), list(dets_b)
    if not ka or not kb:
        return [(k, None) for k in ka] + [(None, k) for k in kb]
    pa = np.stack([ground_point(cams[0], *dets_a[k][:2]) for k in ka])
    pb = np.stack([ground_point(cams[1], *dets_b[k][:2]) for k in kb])
    cost = np.linalg.norm(pa[:, None] - pb[None], axis=-1)
    ca = np.array([dets_a[k][1] for k in ka])
    cb = np.array([dets_b[k][1] for k in kb])
    cost = cost + 2.0 * ((ca[:, None] >= 2) != (cb[None] >= 2))   # vehicle vs vulnerable road user
    r, c = linear_sum_assignment(cost)
    pairs, used_a, used_b = [], set(), set()
    for i, j in zip(r, c):
        if cost[i, j] < gate:
            pairs.append((ka[i], kb[j])), used_a.add(i), used_b.add(j)
    pairs += [(ka[i], None) for i in range(len(ka)) if i not in used_a]
    pairs += [(None, kb[j]) for j in range(len(kb)) if j not in used_b]
    return pairs


# ============================================================================== per-agent observation tokens
TOK = 10   # per-view token: [u1, v1, u2, v2 (normalised), log w, log h, ipm_x, ipm_y (/ROI), present, occ]


def view_token(cam, det):
    b, c, occ = det
    u = (b[[0, 2]] / IMG_W) * 2 - 1
    v = (b[[1, 3]] / IMG_H) * 2 - 1
    w, h = max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)
    g = np.clip(cam.ipm(bottom_centre(b)), -80, 80) / ROI
    return np.array([u[0], v[0], u[1], v[1], math.log(w) / 5, math.log(h) / 5, g[0], g[1], 1.0, 0.0], np.float32), c


def build_observations(X, cls, cams, seed):
    """Run both detectors + the matcher on every frame. For every agent i and frame t that is anchored by at least
    one detection, store the two view tokens the PIPELINE would associate with it:
      tok (N, n, 2, TOK), dcls (N, n) detected class, obs (N, n) bool, mism (N, n) bool = paired with a wrong object.
    Anchoring: a pair (a, b) is attributed to the agent of its view-A detection (else view-B). The per-view tracker
    is assumed perfect (track IDs per camera), the cross-camera matching is not."""
    rng = np.random.default_rng(seed)
    N, n = X.shape[:2]
    tok = np.zeros((N, n, 2, TOK), np.float32)
    dcls = np.zeros((N, n), np.int64)
    obs = np.zeros((N, n), bool)
    mism = np.zeros((N, n), bool)
    dup = 0
    for t in range(n):
        da = detect(cams[0], X[:, t], cls, rng)
        db = detect(cams[1], X[:, t], cls, rng)
        for ka, kb in match(cams, da, db):
            anchor = ka if ka is not None else kb
            if obs[anchor, t]:          # the same object left unmatched in both views = a duplicate track; the
                dup += 1                # pipeline would output it twice. Keep the first (view-A) one for scoring.
                continue
            if ka is not None:
                tok[anchor, t, 0], dcls[anchor, t] = view_token(cams[0], da[ka])
            if kb is not None:
                tok[anchor, t, 1], c = view_token(cams[1], db[kb])
                if ka is None:
                    dcls[anchor, t] = c
            obs[anchor, t] = True
            mism[anchor, t] = ka is not None and kb is not None and ka != kb
    return tok, dcls, obs, mism, dup


def make_split(seed, duration):
    """Simulate + observe one split. Returns a dict of numpy arrays."""
    agents, offset = simulate(seed, duration)
    n = int(round(duration / DT))
    X, cls = to_frames(agents, n)
    cams = make_cameras()
    tok, dcls, obs, mism, dup = build_observations(X, cls, cams, seed + 1000)
    return dict(X=X, cls=cls, tok=tok, dcls=dcls, obs=obs, mism=mism, dup=np.int64(dup), offset=np.float32(offset))


def windows(D, stride=2):
    """Forecasting windows: (agent, t0) with 12 observed frames that are all detected and 12 future GT frames.
    Returns int array (M, 2)."""
    obs, valid = D["obs"], D["X"][..., 3] > 0
    N, n = obs.shape
    W = T_OBS + T_FUT
    out = []
    for i in range(N):
        o = obs[i, :].astype(np.int32)
        v = valid[i, :].astype(np.int32)
        co = np.r_[0, np.cumsum(o)]
        cv = np.r_[0, np.cumsum(v)]
        for t0 in range(0, n - W + 1, stride):
            if co[t0 + T_OBS] - co[t0] == T_OBS and cv[t0 + W] - cv[t0] == W:
                out.append((i, t0))
    return np.array(out, np.int64).reshape(-1, 2)
