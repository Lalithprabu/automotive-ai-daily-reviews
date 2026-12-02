"""Synthetic ground truth for learning traffic dynamics from entry/exit timestamps (my construction around the
abstract of arXiv 2611.30577).

Scene: a single-lane 125 m road section. A camera at x = 0 and a camera at x = 125 m log each vehicle's
entry/exit timestamp (EET). A probe vehicle leads a platoon of N followers and reports its GPS position at 1 Hz.
Between the two cameras nothing else is observed.

Ground-truth worlds:
    "first"  : first-order follow-the-leader, homogeneous drivers:  dx_i/dt = V*(1 / (x_{i-1} - x_i))
    "second" : second-order relaxation, heterogeneous drivers:       dv_i/dt = (V_i(gap) - v_i) / tau_i
    "second_h": second-order relaxation (tau = 1 s), homogeneous drivers with V*
V* is a triangular-in-spacing relation (Newell-style): V = min(vmax, (s - s_jam) / T_h), clipped at 0. In density
rho = 1/s that is a free-flow plateau up to a critical density rho_c (the "regime change"), then a convex decrease
to 0 at the jam density 1/s_jam.
"""
from __future__ import annotations

import numpy as np

L_SEG = 125.0            # m, section length between the two cameras
CAR_LEN = 4.5            # m, a gap below this is an overlap (physical violation)
N_FOLLOW = 24            # followers behind the probe
DT_SIM = 0.05            # s, ground-truth integration step
DT = 0.2                 # s, grid used by the learned Neural ODE and for evaluation
HORIZON = 100.0          # s, every episode must have all exits before HORIZON - 5
T_GRID = int(round(HORIZON / DT))
TRUE = dict(vmax=15.0, s_jam=7.0, Th=1.5)      # world "first" (and the nominal driver in world "second")
RHO_JAM = 1.0 / TRUE["s_jam"]
RHO_C = 1.0 / (TRUE["s_jam"] + TRUE["vmax"] * TRUE["Th"])   # 0.0339 veh/m (29.5 m spacing)
PROBE_HZ = 1.0
PROBE_SIGMA = 0.5        # m, GPS noise
EET_SIGMA = 0.05         # s, camera timestamp noise


def v_of_gap(s, vmax, s_jam, Th):
    return np.clip(np.minimum(vmax, (s - s_jam) / Th), 0.0, None)


def v_true(rho):
    """Ground-truth speed-density relation of world 'first' (m/s), rho in veh/m."""
    s = 1.0 / np.maximum(rho, 1e-9)
    return v_of_gap(s, **TRUE)


def leader_profile(rng, t):
    """Probe speed over time: cruise, one or two stops (red light / incident downstream), partial slow-downs."""
    v_cruise = rng.uniform(10.0, 17.0)
    target = np.full_like(t, v_cruise)
    n_ev = rng.integers(1, 3)
    t0 = rng.uniform(6.0, 22.0)
    for _ in range(n_ev):
        hold = rng.uniform(4.0, 16.0)
        v_low = 0.0 if rng.random() < 0.75 else rng.uniform(2.0, 5.0)
        target[(t >= t0) & (t < t0 + hold)] = v_low
        after = rng.uniform(8.0, 17.0)
        target[t >= t0 + hold] = after
        t0 = t0 + hold + rng.uniform(15.0, 35.0)
    acc, dec = rng.uniform(1.2, 2.2), rng.uniform(2.0, 3.0)
    v = np.empty_like(t)
    v[0] = v_cruise
    for k in range(1, len(t)):
        dv = target[k] - v[k - 1]
        v[k] = v[k - 1] + np.clip(dv, -dec * DT_SIM, acc * DT_SIM)
    return v


def crossing_time(t, x, level):
    """First time x(t) crosses `level` (linear interpolation); nan if never."""
    idx = np.nonzero(x >= level)[0]
    if len(idx) == 0:
        return np.nan
    k = idx[0]
    if k == 0:
        return t[0]
    return t[k - 1] + (level - x[k - 1]) / max(x[k] - x[k - 1], 1e-9) * (t[k] - t[k - 1])


def simulate_episode(rng, world="first", n=N_FOLLOW, dense=False):
    """Returns dict with true trajectories on the DT grid (n+1, T_GRID) [row 0 = probe], EET observations and
    noisy 1 Hz probe GPS, or None if the platoon did not clear the section within the horizon."""
    t = np.arange(0.0, HORIZON + 1e-9, DT_SIM)
    K = len(t)
    v0 = leader_profile(rng, t)
    x0 = 10.0 + np.concatenate([[0.0], np.cumsum(v0[1:] * DT_SIM)])
    gaps0 = rng.uniform(7.5, 12.0, n) if dense else rng.uniform(10.0, 60.0, n)
    if world == "first":
        drv = dict(vmax=np.full(n, TRUE["vmax"]), s_jam=np.full(n, TRUE["s_jam"]), Th=np.full(n, TRUE["Th"]),
                   tau=np.zeros(n))
    elif world == "second_h":                       # second-order, homogeneous drivers (closest to the abstract)
        drv = dict(vmax=np.full(n, TRUE["vmax"]), s_jam=np.full(n, TRUE["s_jam"]), Th=np.full(n, TRUE["Th"]),
                   tau=np.full(n, 1.0))
    else:
        drv = dict(vmax=TRUE["vmax"] * rng.uniform(0.85, 1.15, n), s_jam=rng.uniform(6.0, 8.0, n),
                   Th=rng.uniform(1.2, 1.8, n), tau=rng.uniform(0.6, 1.4, n))
    X = np.empty((n + 1, K))
    X[0] = x0
    X[1:, 0] = x0[0] - np.cumsum(gaps0)
    lead_v0 = v0[0]
    vel = np.minimum(v_of_gap(np.diff(-X[:, 0]), drv["vmax"], drv["s_jam"], drv["Th"]), lead_v0)
    for k in range(1, K):
        xp = X[:, k - 1]
        gap = xp[:-1] - xp[1:]
        vt = v_of_gap(gap, drv["vmax"], drv["s_jam"], drv["Th"])
        if world == "first":
            vel = vt
        else:
            vel = vel + DT_SIM * (vt - vel) / drv["tau"]
            vel = np.maximum(vel, 0.0)
            vel = np.minimum(vel, np.maximum(gap - CAR_LEN - 0.3, 0.0) / DT_SIM)   # no overlaps in the truth
        X[1:, k] = xp[1:] + DT_SIM * vel
    entry = np.array([crossing_time(t, X[i], 0.0) for i in range(1, n + 1)])
    exit_ = np.array([crossing_time(t, X[i], L_SEG) for i in range(1, n + 1)])
    if np.any(np.isnan(exit_)) or exit_.max() > HORIZON - 5.0 or entry.min() < 0.5:
        return None
    step = int(round(DT / DT_SIM))
    Xg = X[:, ::step][:, :T_GRID]
    tp = np.arange(0.0, HORIZON + 1e-9, 1.0 / PROBE_HZ)
    probe_obs = np.interp(tp, t, x0) + rng.normal(0, PROBE_SIGMA, len(tp))
    return dict(x=Xg.astype(np.float32), entry_true=entry, exit_true=exit_,
                entry=(entry + rng.normal(0, EET_SIGMA, n)).astype(np.float32),
                exit=(exit_ + rng.normal(0, EET_SIGMA, n)).astype(np.float32),
                probe_t=tp.astype(np.float32), probe_obs=probe_obs.astype(np.float32),
                drivers={k: v.astype(np.float32) for k, v in drv.items()})


def probe_on_grid(probe_t, probe_obs):
    """Linear interpolation of the 1 Hz noisy probe GPS onto the DT grid: the only boundary input of the model."""
    tg = np.arange(T_GRID) * DT
    return np.interp(tg, probe_t, probe_obs).astype(np.float32)


def make_split(seed, n_eps, world, dense=False):
    rng = np.random.default_rng(seed)
    eps = []
    while len(eps) < n_eps:
        e = simulate_episode(rng, world, dense=dense)
        if e is not None:
            eps.append(e)
    return dict(x=np.stack([e["x"] for e in eps]), entry=np.stack([e["entry"] for e in eps]),
                exit=np.stack([e["exit"] for e in eps]), entry_true=np.stack([e["entry_true"] for e in eps]),
                exit_true=np.stack([e["exit_true"] for e in eps]),
                probe=np.stack([probe_on_grid(e["probe_t"], e["probe_obs"]) for e in eps]),
                probe_t=eps[0]["probe_t"], probe_obs=np.stack([e["probe_obs"] for e in eps]),
                vmax_i=np.stack([e["drivers"]["vmax"] for e in eps]),
                sjam_i=np.stack([e["drivers"]["s_jam"] for e in eps]))
