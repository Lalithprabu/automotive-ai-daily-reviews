"""Synthetic PIE-like pedestrian-crossing world, a perspective renderer, and dataset generation.

Every track is one pedestrian on the right-hand sidewalk, seen by a front camera on a car that drives towards them.
Time runs on a grid of `tau` = seconds BEFORE THE EVENT (PIE's "crossing point"): a crosser steps onto the road at
tau = 0. Windows of OBS = 8 frames at 15 Hz (0.53 s, the paper's 16 frames at 30 Hz) end at a time-to-event (TTE).

The world is built around the paper's cue analysis (supplementary A.3, PIE, 4 s before the event): motion looks
almost the same for crossers and non-crossers 2-4 s ahead ("moving towards the road" 38 % vs 30 %), while
PLANNING cues already differ: head turned to the road 73 % vs 37 %, standing still 34 % vs 64 %, plus traffic light,
crosswalk, other people crossing and the ego car slowing down. Crossers only walk towards the road in the last
~0.3-2 s. Everything here is my construction; only the qualitative cue story and the rough rates come from the paper.

Camera: pinhole, f = 1000 px on a 1920 x 1080 virtual sensor (PIE is 1920 x 1080), height 1.4 m. X right, Y up, Z ahead.
Road X in [-3.5, 3.5] m, kerb at X = 3.5, sidewalk beyond. Pedestrian at X = 3.5 + x_side (x_side < 0: on the road).
"""
from __future__ import annotations

import cv2
import numpy as np

HZ = 15
DT = 1.0 / HZ
OBS = 8                      # frames per window (0.53 s) = the 8-frame contact sheet
TAU_MAX = 6.0                # simulate from 6 s before the event ...
TAU_MIN = -0.4               # ... to 0.4 s after it
T = int(round((TAU_MAX - TAU_MIN) * HZ)) + 1
TAU = TAU_MAX - np.arange(T) * DT
F_PX, CU, CV, IMG_W, IMG_H, CAM_H = 1000.0, 960.0, 540.0, 1920, 1080, 1.4
KERB_X = 3.5
CROP = 48                    # model input: 48 x 48 context crop per frame
HEAD_DIRS = ("road", "away", "camera", "back")   # head orientation classes; 'road' = facing the road (to the left)


def idx_of(tau):
    return int(round((TAU_MAX - tau) * HZ))


# ----------------------------------------------------------------------------------------------- world simulation
def _markov(rng, p_on, rate, n, init=None):
    """Binary Markov chain with time-varying stationary probability p_on[t] and switching rate (1/s)."""
    out = np.zeros(n, bool)
    s = rng.random() < (p_on[0] if init is None else init)
    k = 1 - np.exp(-rate * DT)
    for t in range(n):
        if rng.random() < k:
            s = rng.random() < p_on[t]
        out[t] = s
    return out


def simulate_track(rng, crosser=None):
    """One pedestrian track. Returns a dict of per-frame arrays (length T) and scene constants."""
    c = bool(rng.random() < 0.42) if crosser is None else bool(crosser)
    n = T
    x_side = np.zeros(n)                 # lateral distance from the kerb (m), < 0 on the road
    z_walk = np.zeros(n)                 # along-sidewalk displacement (m, + = away from the car)
    walk_dir = rng.choice([-1, 1])
    hidden = False
    if c:
        hidden = rng.random() < 0.10                      # intent not visible before stepping off
        tau_p = 0.4 if hidden else rng.uniform(3.0, 7.5)  # planning onset (73 % head-to-road at 4 s, as on PIE)
        kind = "waiter" if rng.random() < 0.4 else "walker"
        if kind == "waiter":
            x0 = rng.uniform(0.25, 0.7)
            tau_go = x0 / 1.3
            for t in range(1, n):
                tau = TAU[t]
                if tau > tau_p:                            # arriving along the pavement
                    z_walk[t] = z_walk[t - 1] + walk_dir * 1.25 * DT
                    x_side[t] = x0
                elif tau > tau_go:                         # waiting at the kerb
                    z_walk[t] = z_walk[t - 1]
                    x_side[t] = x0
                else:                                      # stepping out
                    z_walk[t] = z_walk[t - 1]
                    x_side[t] = x_side[t - 1] - 1.3 * DT
            x_side[0] = x0
        else:
            x0 = rng.uniform(0.8, 2.6)
            sp = rng.uniform(1.1, 1.5)
            tau_turn = x0 / sp
            x_side[0] = x0
            for t in range(1, n):
                tau = TAU[t]
                if tau > tau_turn:
                    z_walk[t] = z_walk[t - 1] + walk_dir * sp * DT
                    x_side[t] = x0
                else:
                    z_walk[t] = z_walk[t - 1]
                    x_side[t] = x_side[t - 1] - sp * DT
        # shift so the kerb is crossed exactly at tau = 0
        i0 = idx_of(0.0)
        cross_t = np.argmax(x_side < 0) if (x_side < 0).any() else i0
        x_side = np.roll(x_side, i0 - cross_t)
        z_walk = np.roll(z_walk, i0 - cross_t)
        if i0 - cross_t > 0:
            x_side[: i0 - cross_t] = x_side[i0 - cross_t]
            z_walk[: i0 - cross_t] = z_walk[i0 - cross_t]
        elif i0 - cross_t < 0:
            k = cross_t - i0
            x_side[-k:] = x_side[-k - 1] - np.arange(1, k + 1) * 1.3 * DT
            z_walk[-k:] = z_walk[-k - 1]
        p_head = np.where(TAU > tau_p, 0.32, 0.86)
        head_road = _markov(rng, p_head, 1.6, n)
    else:
        kind = rng.choice(["stander", "walker", "fake_planner"], p=[0.55, 0.35, 0.10])
        tau_p = np.inf
        if kind == "walker":
            x0 = rng.uniform(0.5, 3.0)
            sp = rng.uniform(1.0, 1.5)
            drift = rng.random() < 0.3                     # wanders towards the road, does not cross
            t_d = rng.uniform(0.5, 5.0)
            for t in range(n):
                z_walk[t] = (z_walk[t - 1] + walk_dir * sp * DT) if t else 0.0
                dx = 0.0
                if drift and t_d - 0.9 < TAU[t] < t_d:
                    dx = -0.6 * DT
                elif drift and t_d - 1.8 < TAU[t] <= t_d - 0.9:
                    dx = +0.6 * DT
                x_side[t] = max(0.15, (x_side[t - 1] if t else x0) + dx)
            p_head = np.full(n, 0.36)
        else:
            x0 = rng.uniform(0.2, 0.7) if kind == "fake_planner" else rng.uniform(0.2, 3.0)
            x_side[:] = x0
            p_head = np.full(n, 0.82 if kind == "fake_planner" else 0.36)
        head_road = _markov(rng, p_head, 1.6, n)
    # other head directions when not facing the road
    other = rng.choice([1, 2, 3], size=n, p=[0.4, 0.35, 0.25])
    for t in range(1, n):                                   # keep them sticky
        if rng.random() > 0.15:
            other[t] = other[t - 1]
    head = np.where(head_road, 0, other)
    # walking along the pavement faces the walking direction
    moving_along = np.r_[0, np.abs(np.diff(z_walk))] > 0.02
    head = np.where(moving_along & ~head_road, np.where(walk_dir > 0, 3, 2), head)
    moving_out = np.r_[0, -np.diff(x_side)] > 0.02
    head = np.where(moving_out, 0, head)

    # scene: crosswalk, traffic light, other people crossing
    has_cw = rng.random() < (0.62 if c else 0.33)
    has_light = rng.random() < ((0.55 if has_cw else 0.15))
    light_red = rng.random() < (0.75 if c else 0.38)        # red for the car (pedestrians may go)
    other_x = None
    if rng.random() < (0.45 if c else 0.15):
        t_start = rng.uniform(1.0, 5.5)                       # another person steps off OUR kerb at tau = t_start,
        other_x = KERB_X + 0.3 - 1.3 * (t_start - TAU)      # 1.5 m further ahead, and walks across the road
        other_x = np.where((TAU <= t_start + 0.3) & (other_x > -KERB_X), other_x, np.nan)
    # ego car: speed profile (m/s) and distance to the pedestrian
    v_end = rng.uniform(1.5, 7.0)
    decel = rng.random() < (0.6 if c else 0.3)
    a = rng.uniform(0.8, 2.0) if decel else rng.uniform(-0.3, 0.3)
    tau_d = rng.uniform(1.0, 4.5)
    v_ego = np.clip(v_end + a * np.clip(TAU, 0, tau_d), 0.5, 13.0)
    z0 = rng.uniform(7.0, 15.0)
    s = np.cumsum(v_ego[::-1])[::-1] * DT               # distance driven from frame t to the end
    s = s - s[idx_of(0.0)]
    z_ped0 = z0 + s
    z = z_ped0 + z_walk - z_walk[idx_of(0.0)]
    # crosswalk / light: fixed in the WORLD, so their camera distance shrinks as the car drives (zc[t] = zc_0 + s[t])
    zc0 = (z[idx_of(0.0)] + rng.uniform(-1.0, 1.0)) if (c and has_cw) else (z[idx_of(0.0)] + rng.uniform(-6, 6))
    zc = zc0 + s
    return dict(crosser=c, kind=kind, hidden=hidden, tau_p=tau_p, x_side=x_side, z=z, head=head.astype(np.int8),
                v_ego=v_ego, has_cw=has_cw, zc=zc, has_light=has_light, light_red=light_red,
                other_x=other_x if other_x is not None else np.full(n, np.nan), walk_dir=walk_dir,
                cloth=rng.integers(40, 220, 3), skin=rng.integers(150, 230), bright=rng.uniform(0.8, 1.15),
                phase0=rng.uniform(0, 2 * np.pi))


# ----------------------------------------------------------------------------------------------- projection / bbox
def project(X, Y, Z):
    Z = np.maximum(Z, 0.5)
    return CU + F_PX * X / Z, CV - F_PX * (Y - CAM_H) / Z


def bbox(tr, t):
    """Pedestrian box (x1, y1, x2, y2) in 1920 x 1080 pixels at frame t."""
    X, Z = KERB_X + tr["x_side"][t], tr["z"][t]
    u, vf = project(X, 0.0, Z)
    _, vh = project(X, 1.75, Z)
    w = 0.25 * (vf - vh)
    return np.array([u - w, vh, u + w, vf], np.float32)


# ----------------------------------------------------------------------------------------------- renderer
def _poly(img, pts, col, M):
    p = (np.asarray(pts) - M[:2]) * M[2]
    cv2.fillPoly(img, [np.round(p).astype(np.int32)], col, cv2.LINE_AA)


def _person(img, X, Z, M, cloth, skin, head_dir, phase, moving, scale=1.0, box=None):
    u, vf = project(X, 0.0, Z)
    _, vh = project(X, 1.75 * scale, Z)
    h = (vf - vh)
    k = M[2]
    cx, top, bot = (u - M[0]) * k, (vh - M[1]) * k, (vf - M[1]) * k
    H = (bot - top)
    if H < 1.5:
        return
    leg_spread = (0.12 * np.sin(phase) if moving else 0.03) * H
    th = max(1, int(round(0.07 * H)))
    hip = top + 0.52 * H
    dark = tuple(int(x) for x in (np.array(cloth) * 0.5))
    cv2.line(img, (int(cx), int(hip)), (int(cx - leg_spread), int(bot)), dark, th, cv2.LINE_AA)
    cv2.line(img, (int(cx), int(hip)), (int(cx + leg_spread), int(bot)), dark, th, cv2.LINE_AA)
    tw = 0.13 * H
    cv2.rectangle(img, (int(cx - tw), int(top + 0.17 * H)), (int(cx + tw), int(hip)), tuple(int(x) for x in cloth), -1)
    r = max(1.0, 0.10 * H)
    hc = (int(round(cx)), int(round(top + 0.10 * H)))
    cv2.circle(img, hc, int(round(r)), (skin - 40, skin - 20, skin), -1, cv2.LINE_AA)
    hair = (30, 30, 40)
    if head_dir == 0:      # facing the road (left): face on the left, hair on the right half
        cv2.ellipse(img, hc, (int(round(r)), int(round(r))), 0, -90, 90, hair, -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(cx - r)), hc[1]), max(1, int(r * 0.35)), (skin - 70, skin - 50, skin - 20), -1)
    elif head_dir == 1:    # facing away from the road (right)
        cv2.ellipse(img, hc, (int(round(r)), int(round(r))), 0, 90, 270, hair, -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(cx + r)), hc[1]), max(1, int(r * 0.35)), (skin - 70, skin - 50, skin - 20), -1)
    elif head_dir == 2:    # facing the camera: hair only on top
        cv2.ellipse(img, hc, (int(round(r)), int(round(r))), 0, 180, 360, hair, -1, cv2.LINE_AA)
    else:                  # facing away from the camera: all hair
        cv2.circle(img, hc, int(round(r)), hair, -1, cv2.LINE_AA)
    if box is not None:
        cv2.rectangle(img, (int(cx - 0.3 * H), int(top - 0.04 * H)), (int(cx + 0.3 * H), int(bot + 0.03 * H)),
                      (0, 0, 255), max(1, int(round(0.025 * H))))


def render_view(tr, t, view, size, red_box=True, noise_rng=None):
    """Render frame t of track tr inside `view` = (u0, v0, side) of the 1920 x 1080 image, to size x size (BGR)."""
    u0, v0, side = view
    k = size / side
    M = np.array([u0, v0, k])
    img = np.zeros((size, size, 3), np.uint8)
    b = tr["bright"]
    # sky / buildings above the horizon, pavement below
    hy = int((CV - v0) * k)
    img[:] = (int(120 * b), int(125 * b), int(128 * b))                              # pavement
    if hy > 0:
        img[: min(size, hy)] = (int(150 * b), int(140 * b), int(130 * b))            # facades
    zs = np.array([3.0, 200.0])
    _poly(img, np.stack(project(np.array([-30, -30, KERB_X, KERB_X]), 0.0, np.r_[zs, zs[::-1]]), 1),
          (int(70 * b), int(70 * b), int(72 * b)), M)                                 # road
    _poly(img, np.stack(project(np.array([KERB_X - 0.08, KERB_X - 0.08, KERB_X + 0.08, KERB_X + 0.08]), 0.0,
                                np.r_[zs, zs[::-1]]), 1), (200, 200, 200), M)        # kerb
    if tr["has_cw"]:
        zc = tr["zc"][t]
        for xs in np.arange(-3.3, KERB_X - 0.3, 0.8):
            _poly(img, np.stack(project(np.array([xs, xs + 0.45, xs + 0.45, xs]), 0.0,
                                        np.array([zc - 1.4, zc - 1.4, zc + 1.4, zc + 1.4])), 1), (225, 225, 225), M)
    items = []
    if tr["has_light"]:
        items.append(("light", tr["zc"][t] - 1.8))
    if not np.isnan(tr["other_x"][t]):
        items.append(("other", tr["z"][t] + 1.5))
    items.append(("target", tr["z"][t]))
    for kind, zz in sorted(items, key=lambda q: -q[1]):
        if kind == "light":
            X = KERB_X + 0.4
            p0, p1 = project(X, 0.0, zz), project(X, 2.9, zz)
            w = (p0[1] - p1[1]) * 0.06
            cv2.line(img, (int((p0[0] - u0) * k), int((p0[1] - v0) * k)), (int((p1[0] - u0) * k), int((p1[1] - v0) * k)),
                     (40, 40, 40), max(1, int(w * k * 0.6)))
            bx, by = (p1[0] - u0) * k, (p1[1] - v0) * k
            bw, bh = 2.2 * w * k, 5.0 * w * k
            cv2.rectangle(img, (int(bx - bw), int(by)), (int(bx + bw), int(by + bh)), (20, 20, 20), -1)
            col, yy = ((0, 0, 255), by + bh * 0.25) if tr["light_red"] else ((0, 230, 0), by + bh * 0.75)
            cv2.circle(img, (int(bx), int(yy)), max(1, int(bw * 0.7)), col, -1, cv2.LINE_AA)
        elif kind == "other":
            _person(img, tr["other_x"][t], zz, M, (60, 90, 160), 180, 1, t * 0.9, True, 0.95)
        else:
            walking = t > 0 and (abs(tr["x_side"][t] - tr["x_side"][t - 1]) > 0.02 or
                                 abs((tr["z"][t] - tr["z"][t - 1]) + tr["v_ego"][t] * DT) > 0.02)
            _person(img, KERB_X + tr["x_side"][t], zz, M, tr["cloth"], int(tr["skin"]), int(tr["head"][t]),
                    tr["phase0"] + t * 0.95, walking, 1.0, box=red_box)
    if noise_rng is not None:
        img = np.clip(img.astype(np.int16) + noise_rng.normal(0, 5, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    return img


def crop_view(tr, t):
    """Context crop around the target: 2.4 box heights square, target in the right third (road on the left)."""
    b = bbox(tr, t)
    h = b[3] - b[1]
    side = 2.4 * h
    cx = 0.5 * (b[0] + b[2])
    return (cx - 0.62 * side, 0.5 * (b[1] + b[3]) - 0.5 * side, side)


def render_crop(tr, t, rng):
    """Model input: render the crop at its NATIVE pixel resolution (far pedestrians are small and blurry), then
    resize to CROP x CROP, as a VLM would see a region of a 1920 x 1080 frame."""
    view = crop_view(tr, t)
    native = int(np.clip(view[2], 12, 160))
    img = render_view(tr, t, view, native, red_box=True, noise_rng=rng)
    return cv2.resize(img, (CROP, CROP), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------------------------- labels / features
def attributes(tr, t_end):
    """Per-window perception attributes at the last frame (for backbone pretraining and cue read-outs)."""
    t0 = t_end - OBS + 1
    lat_v = -(tr["x_side"][t_end] - tr["x_side"][t0]) / ((OBS - 1) * DT)
    zv = (tr["z"][t_end] - tr["z"][t0]) / ((OBS - 1) * DT) + tr["v_ego"][t0:t_end + 1].mean()
    near_light = tr["has_light"] and abs(tr["zc"][t_end] - 1.8 - tr["z"][t_end]) < 3.5
    v0, v1 = tr["v_ego"][t0], tr["v_ego"][t_end]
    return dict(head_road=int(tr["head"][t_end] == 0),
                waiting=int(abs(lat_v) < 0.15 and abs(zv) < 0.3 and tr["x_side"][t_end] < 0.9),
                standing=int(abs(lat_v) < 0.15 and abs(zv) < 0.3),
                moving_out=int(lat_v > 0.3),
                at_cw=int(tr["has_cw"] and abs(tr["zc"][t_end] - tr["z"][t_end]) < 3.0),
                light=0 if not near_light else (1 if tr["light_red"] else 2),
                other=int(not np.isnan(tr["other_x"][t_end]) and tr["other_x"][t_end] > KERB_X - 2.2),  # in view
                ego=0 if v1 < v0 - 0.28 else (2 if v1 > v0 + 0.28 else 1),
                on_road=int(tr["x_side"][t_end] < 0))


ATTR_KEYS = ("head_road", "waiting", "standing", "moving_out", "at_cw", "light", "other", "ego", "on_road")


def pose_features(tr, t, rng):
    """'Pose' for the PVIM-like baseline: noisy head-orientation one-hot (4), leg activity, validity.
    The detector fails more often when the pedestrian is far (box shorter than ~55 px)."""
    h = bbox(tr, t)[3] - bbox(tr, t)[1]
    valid = rng.random() > (0.05 + 0.5 * np.clip((60 - h) / 40, 0, 1))
    oh = np.zeros(4, np.float32)
    if valid:
        hd = tr["head"][t] if rng.random() > 0.2 else rng.integers(0, 4)
        oh[hd] = 1
    walking = t > 0 and (abs(tr["x_side"][t] - tr["x_side"][t - 1]) > 0.02 or
                         abs((tr["z"][t] - tr["z"][t - 1]) + tr["v_ego"][t] * DT) > 0.02)
    legs = (float(walking) + rng.normal(0, 0.3)) * valid
    return np.r_[oh, legs, float(valid)].astype(np.float32)


def geo_features(tr, t):
    """Box (normalised by the 1920 x 1080 image) + ego speed (m/s / 10): TrEP's inputs (B, S)."""
    b = bbox(tr, t)
    return np.r_[b / np.array([IMG_W, IMG_H, IMG_W, IMG_H]), tr["v_ego"][t] / 10.0].astype(np.float32)


def make_windows(tr, tte_list, rng):
    out = []
    for tte in tte_list:
        te = idx_of(tte)
        ts = range(te - OBS + 1, te + 1)
        out.append(dict(img=np.stack([render_crop(tr, t, rng) for t in ts]),
                        geo=np.stack([geo_features(tr, t) for t in ts]),
                        pose=np.stack([pose_features(tr, t, rng) for t in ts]),
                        attr=np.array([attributes(tr, te)[k] for k in ATTR_KEYS], np.int8),
                        speed=np.array([tr["v_ego"][te - OBS + 1], tr["v_ego"][te]], np.float32),
                        y=int(tr["crosser"]), tte=float(tte)))
    return out


def generate(n_tracks, tte_mode, seed):
    """tte_mode: 'train' (4 windows per track, TTE uniform in 2-4 s), 'test' (TTE 1, 2, 3, 4 s),
    'pretrain' (4 windows per track, TTE uniform in 0-5 s, crossing labels never used)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_tracks):
        tr = simulate_track(rng)
        if tte_mode == "test":
            ttes = [1.0, 2.0, 3.0, 4.0]
        elif tte_mode == "train":
            ttes = list(np.round(rng.uniform(2.0, 4.0, 4) * HZ) / HZ)
        else:
            ttes = list(np.round(rng.uniform(-0.3, 5.0, 4) * HZ) / HZ)
        for w in make_windows(tr, ttes, rng):
            w["track"] = i
            w["kind"] = tr["kind"]
            rows.append(w)
    keys = ("img", "geo", "pose", "attr", "speed", "y", "tte", "track")
    d = {k: np.stack([r[k] for r in rows]) for k in keys}
    d["kind"] = np.array([r["kind"] for r in rows])
    return d
