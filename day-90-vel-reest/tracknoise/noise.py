"""Tracking-noise model C_lambda, vectorised over a batch of scenes.

A NumPy port of `PerceptionNoise` from the authors' repository
(github.com/fengshaoyue1221-ui/velocity-reestimation-tracking-noise, mtr/datasets/waymo/perception_noise.py,
Apache-2.0), same parameters and defaults, applied to (S, N, T, 10) at once instead of one scene at a time. Additions
used by the paper's controls are switches: VEL_FROM_POS, POS_FOR_VEL_ONLY, FORCE_FULL_REEST, VEL_ESTIMATOR (fd | ls | kf),
KF_POSITIONS. The feature-pathway switches (ACC_FROM_CLEAN, VEL_FEAT_CLEAN) live in features.py.

Error types (each off when its strength is 0):
  1 pos     AR(1) position jitter, sigma = (0.15 m + 0.005 * range_to_SDC) * class_scale * lambda, rho = 0.8
  2 heading AR(1) heading jitter, 0.05 rad * class_scale * lambda
  3 vel     velocity RE-ESTIMATED by finite differences of the noisy positions, blended with the clean velocity by
            alpha = min(1, lambda), plus 0.2 m/s * lambda white noise
  4 size    constant per-track box-size error, 5 % * lambda
  5 drop    frame dropout 5 % * lambda (never the current frame)
  6 trunc   history truncation ("track just appeared") 10 % * lambda
  7 idswap  history swap between two same-class agents < 3 m apart, 5 % * lambda per scene
Only the past (T_HIST frames) is touched; the future / ground truth stays clean. The ego (agent 0) stays clean.

Closed form for the dominant term (error type 1 -> 3, alpha = 1, white noise off, per axis):
    position error        n_t ~ AR(1), sd sigma
    velocity error        (n_t - n_{t-1}) / dt               sd = sigma * sqrt(2 (1 - rho)) / dt
    acceleration error    (n_t - 2 n_{t-1} + n_{t-2}) / dt^2 sd = sigma * sqrt(6 - 8 rho + 2 rho^2) / dt^2
    CV extrapolation, tau x_0 + tau v_0 - truth        sd = sigma * sqrt((1+k)^2 + k^2 - 2 k (1+k) rho),  k = tau / dt
With sigma = 0.15 m, rho = 0.8, dt = 0.1 s: velocity sd 0.95 m/s (6.3x the position sd, per second), acceleration
sd 14 m/s^2, and an 8 s constant-velocity extrapolation sd of 7.6 m, versus the 0.15 m offset itself.
"""
from __future__ import annotations

import numpy as np

CLASS_SCALE = np.array([1.0, 1.5], np.float32)        # vehicle, pedestrian (paper: cyclist 1.3, absent here)

DEFAULT = dict(LEVEL=1.0, POS_STD=0.15, POS_RANGE_COEF=0.005, POS_RHO=0.8, HEAD_STD=0.05, VEL_STD=0.2,
               SIZE_STD=0.05, DROP_PROB=0.05, TRUNC_PROB=0.1, IDSWAP_PROB=0.05, IDSWAP_DIST=3.0, DT=0.1,
               VEL_FROM_POS=True, POS_FOR_VEL_ONLY=False, FORCE_FULL_REEST=False, VEL_ESTIMATOR="fd",
               KF_POSITIONS=False, LS_K=5, KF_Q=2.0)


def theory(sigma=0.15, rho=0.8, dt=0.1, tau=8.0):
    k = tau / dt
    return dict(vel=sigma * np.sqrt(2 * (1 - rho)) / dt,
                acc=sigma * np.sqrt(6 - 8 * rho + 2 * rho ** 2) / dt ** 2,
                cv=sigma * np.sqrt((1 + k) ** 2 + k ** 2 - 2 * k * (1 + k) * rho))


def ar1(rng, shape, rho):
    """AR(1) along axis 2 (time) with unit marginal variance. shape = (S, N, T, ...)."""
    e = rng.standard_normal(shape).astype(np.float32)
    out = np.empty_like(e)
    out[:, :, 0] = e[:, :, 0]
    s = np.sqrt(1 - rho ** 2)
    for t in range(1, shape[2]):
        out[:, :, t] = rho * out[:, :, t - 1] + s * e[:, :, t]
    return out


def fd_velocity(xy, valid, v_clean, dt):
    """Finite difference where two consecutive frames are valid, else the given (clean) velocity (repo logic)."""
    fd = np.zeros_like(v_clean)
    both = valid[:, :, 1:] & valid[:, :, :-1]
    d = (xy[:, :, 1:] - xy[:, :, :-1]) / dt
    fd[:, :, 1:] = np.where(both[..., None], d, 0.0)
    fd[:, :, 0] = fd[:, :, 1]
    no_prev = np.concatenate([np.ones_like(valid[:, :, :1]) & False, ~both], axis=2)
    fd = np.where(no_prev[..., None], v_clean, fd)
    return fd


def ls_velocity(xy, valid, v_given, dt, k):
    """Least-squares slope over the last k valid frames (repo's smooth_velocity), vectorised."""
    S, N, T, _ = xy.shape
    out = v_given.copy()
    t = np.arange(T) * dt
    for e in range(T):
        s = max(0, e - k + 1)
        w = valid[:, :, s:e + 1].astype(np.float64)
        n = w.sum(-1)
        tt = t[s:e + 1]
        tm = (w * tt).sum(-1) / np.maximum(n, 1)
        dtc = tt[None, None] - tm[..., None]
        den = (w * dtc ** 2).sum(-1)
        ok = (n >= 2) & valid[:, :, e] & (den > 0)
        for d in range(2):
            p = xy[:, :, s:e + 1, d].astype(np.float64)
            pm = (w * p).sum(-1) / np.maximum(n, 1)
            v = (w * dtc * (p - pm[..., None])).sum(-1) / np.maximum(den, 1e-12)
            out[..., e, d] = np.where(ok, v, out[..., e, d])
    return out.astype(np.float32)


def kf_track(xy, valid, v0, dt, r_pos, q_acc):
    """Constant-velocity Kalman filter per axis (state [p, v]), started at the first valid frame with the given
    velocity; skips invalid frames (predict only). r_pos (S, N, T) measurement sd. Returns filtered p, v."""
    S, N, T, _ = xy.shape
    F = np.array([[1, dt], [0, 1]])
    Q = q_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    p_out, v_out = xy.copy(), v0.copy()
    for d in range(2):
        x = np.stack([xy[:, :, 0, d], v0[:, :, 0, d]], -1)             # (S, N, 2)
        P = np.broadcast_to(np.diag([1.0, 4.0]), (S, N, 2, 2)).copy()
        started = valid[:, :, 0].copy()
        for t in range(T):
            if t > 0:
                x = x @ F.T
                P = F @ P @ F.T + Q
            z, ok = xy[:, :, t, d], valid[:, :, t]
            new = ok & ~started                                            # first valid frame: initialise
            x[new] = np.stack([z[new], v0[:, :, t, d][new]], -1)
            P[new] = np.diag([1.0, 4.0])
            started |= ok
            upd = ok & ~new
            R = np.maximum(r_pos[:, :, t], 0.02) ** 2
            Sx = P[..., 0, 0] + R
            K = P[..., :, 0] / Sx[..., None]                               # (S, N, 2)
            innov = z - x[..., 0]
            x = np.where(upd[..., None], x + K * innov[..., None], x)
            P_new = P - K[..., :, None] * P[..., 0, None, :]
            P = np.where(upd[..., None, None], P_new, P)
            p_out[:, :, t, d], v_out[:, :, t, d] = x[..., 0], x[..., 1]
    return p_out, v_out


def corrupt(trajs_past, types, cfg=None, rng=None, protect=None):
    """trajs_past (S, N, T, 10) clean history; types (S, N); protect (S, N) bool keeps the CURRENT frame valid
    (agents to predict). Returns a noisy copy. All random draws happen regardless of the switches, so two calls
    with the same seed share their random numbers (paired interventions)."""
    c = dict(DEFAULT)
    c.update(cfg or {})
    rng = rng if rng is not None else np.random.default_rng()
    L = float(c["LEVEL"])
    x = trajs_past.copy()
    S, N, T, _ = x.shape
    valid = x[..., 9] > 0
    real = types >= 0
    ts = np.where(real, CLASS_SCALE[np.clip(types, 0, 1)], 0.0).astype(np.float32)
    noisy = real.copy()
    noisy[:, 0] = False                                               # ego / SDC stays clean
    protect = np.zeros((S, N), bool) if protect is None else protect
    # draws (fixed order)
    e_pos = ar1(rng, (S, N, T, 2), c["POS_RHO"])
    e_head = ar1(rng, (S, N, T), c["POS_RHO"])
    e_vel = rng.standard_normal((S, N, T, 2)).astype(np.float32)
    e_size = rng.standard_normal((S, N, 1, 3)).astype(np.float32)
    u_drop = rng.random((S, N, T))
    u_trunc = rng.random((S, N))
    trunc_len = rng.integers(1, T, size=(S, N))
    u_swap = rng.random(S)
    swap_pick = rng.random(S)
    swap_t = rng.integers(1, T, size=S)
    if L <= 0:
        return x
    # 1 position
    rng_d = np.linalg.norm(x[..., 0:2] - x[:, :1, :, 0:2], axis=-1)
    pos_sigma = (c["POS_STD"] + c["POS_RANGE_COEF"] * rng_d) * ts[..., None] * L
    x[..., 0:2] += e_pos * pos_sigma[..., None]
    # 2 heading
    x[..., 6] += e_head * c["HEAD_STD"] * ts[..., None] * L
    x[..., 6] = (x[..., 6] + np.pi) % (2 * np.pi) - np.pi
    # 3 velocity re-estimation
    v_clean = trajs_past[..., 7:9]
    if c["VEL_ESTIMATOR"] == "fd":
        est = fd_velocity(x[..., 0:2], valid, v_clean, c["DT"])
    elif c["VEL_ESTIMATOR"] == "ls":
        est = ls_velocity(x[..., 0:2], valid, fd_velocity(x[..., 0:2], valid, v_clean, c["DT"]), c["DT"], c["LS_K"])
    elif c["VEL_ESTIMATOR"] == "kf":
        p_kf, est = kf_track(x[..., 0:2], valid, v_clean, c["DT"], pos_sigma, c["KF_Q"])
        if c["KF_POSITIONS"]:
            x[..., 0:2] = np.where(valid[..., None], p_kf, x[..., 0:2])
    else:
        raise ValueError(c["VEL_ESTIMATOR"])
    alpha = 1.0 if c["FORCE_FULL_REEST"] else min(1.0, L)
    x[..., 7:9] = (1 - alpha) * v_clean + alpha * est if c["VEL_FROM_POS"] else v_clean
    x[..., 7:9] += e_vel * c["VEL_STD"] * L
    if c["POS_FOR_VEL_ONLY"]:
        x[..., 0:2] = trajs_past[..., 0:2]
    # 4 size
    x[..., 3:6] *= np.clip(1 + e_size * c["SIZE_STD"] * L, 0.5, 1.5)
    # 5 dropout, 6 truncation
    drop = u_drop < c["DROP_PROB"] * L
    drop[..., -1] = False
    new_valid = valid & ~drop
    trunc = u_trunc < c["TRUNC_PROB"] * L
    new_valid &= ~(trunc[..., None] & (np.arange(T)[None, None] < trunc_len[..., None]))
    # 7 identity swap
    for s in np.where(u_swap < c["IDSWAP_PROB"] * L)[0]:
        idx = np.where(valid[s, :, -1] & noisy[s])[0]
        cand = [(a, b) for i, a in enumerate(idx) for b in idx[i + 1:]
                if types[s, a] == types[s, b] and np.linalg.norm(x[s, a, -1, :2] - x[s, b, -1, :2]) < c["IDSWAP_DIST"]]
        if cand:
            a, b = cand[int(swap_pick[s] * len(cand))]
            ts_ = int(swap_t[s])
            x[s, [a, b], :ts_] = x[s, [b, a], :ts_]
            new_valid[s, [a, b], :ts_] = new_valid[s, [b, a], :ts_]
    # restore clean agents, keep protected current frames
    x[~noisy] = trajs_past[~noisy]
    new_valid[~noisy] = valid[~noisy]
    new_valid[..., -1] |= protect & valid[..., -1]
    x[..., 9] = new_valid.astype(np.float32)
    return x
