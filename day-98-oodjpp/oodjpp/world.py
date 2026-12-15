"""Synthetic 2-lane highway world for a toy "OOD-aware joint prediction and planning" (arXiv 2612.15629).

Three vehicles, 10 Hz, 10 s episodes:
    ego       lane 0 (y = 0), longitudinal control only (acceleration), desired speed v_des
    lead      lane 0, ahead; constant speed with an optional braking event
    neighbor  lane 1 (y = 3.5); may cut into lane 0 (smooth-step lateral profile) and then follows the lead (IDM)

Scenario families (all my construction):
    id         training distribution ("real data"): slow, polite cut-ins (3.5-5.5 s, only if the gap to the ego is
               >= 10 m), mild lead braking (-1..-3 m/s^2, 40 % of episodes), ego 20-28 m/s
    adv        Stackelberg-style ADVERSARIAL neighbor: the ego is the leader (it announces its plan), the neighbor is the
               follower and best-responds: it starts a fast cut-in (1.0-1.6 s) as soon as the ego's ANNOUNCED plan
               predicts a gap of 0..g_max m (g_max 2-5 m) at merge completion. Used for the counterfactual training data and as a
               closed-loop test set.
    ood_brake  lead emergency braking (-6..-8 m/s^2): never seen in training, not even in the counterfactuals
    ood_fast   benign but out of range: ego 32-36 m/s, large gaps, no lead braking

The privileged EXPERT planner (labels + reference) searches a grid of two-piece acceleration profiles against the
"revealed" futures of the other cars: an event (a cut-in, a brake) is known to the expert only once it has started,
so labels never anticipate what the history cannot show.
"""
from __future__ import annotations

import numpy as np

DT, H, F, T, T0, REPLAN = 0.1, 20, 30, 100, 20, 5        # step, history, future, episode, control start, replan
LEN, LANE, INLANE_Y = 4.5, 3.5, 1.8                        # car length, lane width, lateral overlap threshold
SETS = ("id", "adv", "ood_brake", "ood_fast")
A_GRID = np.arange(-8.0, 2.01, 1.0)                        # expert acceleration grid (m/s^2)
FEAT = H * 7 + 1                                           # model input size


# ===================================================================================================== scenarios
def sample_params(rng: np.random.Generator, n: int, kind: str) -> dict:
    p: dict = {"kind": kind}
    fast = kind == "ood_fast"
    p["v_e0"] = rng.uniform(32, 36, n) if fast else rng.uniform(20, 28, n)
    p["v_des"] = p["v_e0"].copy()
    p["x_l0"] = (rng.uniform(60, 90, n) if fast else rng.uniform(30, 60, n)) + LEN
    p["v_l0"] = p["v_e0"] + (rng.uniform(-1, 1, n) if fast else rng.uniform(-3, 1, n))
    if kind == "ood_brake":
        p["b_on"] = np.ones(n, bool)
        p["t_b"], p["a_b"], p["d_b"] = rng.uniform(3, 6, n), rng.uniform(-8, -6, n), rng.uniform(1.5, 3, n)
    else:
        p["b_on"] = rng.random(n) < (0.0 if fast else 0.4)
        p["t_b"], p["a_b"], p["d_b"] = rng.uniform(2.5, 6, n), rng.uniform(-3, -1, n), rng.uniform(1, 2.5, n)
    if kind == "adv":
        p["x_n0"], p["v_n0"] = rng.uniform(6, 25, n), p["v_e0"] + rng.uniform(-3, 1, n)
        p["c_on"], p["t_c"], p["T_lc"] = np.ones(n, bool), np.full(n, 2.5), rng.uniform(1.0, 1.6, n)
        p["g_min"], p["g_max"], p["adv"] = np.full(n, 0.0), rng.uniform(2, 5, n), np.ones(n, bool)
    else:
        p["x_n0"], p["v_n0"] = rng.uniform(-5, 35, n), p["v_e0"] + rng.uniform(-2, 3, n)
        p["c_on"], p["t_c"], p["T_lc"] = rng.random(n) < 0.6, rng.uniform(2.5, 6, n), rng.uniform(3.5, 5.5, n)
        p["g_min"], p["g_max"], p["adv"] = np.full(n, 10.0), np.full(n, np.inf), np.zeros(n, bool)
    return p


def init_state(p: dict) -> dict:
    n = len(p["v_e0"])
    return dict(xe=np.zeros(n), ve=p["v_e0"].copy(), xl=p["x_l0"].copy(), vl=p["v_l0"].copy(),
                xn=p["x_n0"].copy(), vn=p["v_n0"].copy(), yn=np.full(n, LANE), ts=np.full(n, np.nan),
                aband=np.zeros(n, bool))


def smoothstep(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def idm(v, v0, gap, dv):
    """Intelligent driver model acceleration (dv = v - v_leader)."""
    s_star = 2.0 + v * 1.0 + v * dv / (2 * np.sqrt(2.0 * 3.0))
    return np.clip(2.0 * (1 - (v / np.maximum(v0, 1.0)) ** 4 - (np.maximum(s_star, 0) / np.maximum(gap, 0.1)) ** 2), -8, 2)


def others_step(S: dict, p: dict, t: float, xe_plan_at_Tlc=None, allow_new: bool = True, b_on=None) -> None:
    """Advance lead + neighbor by one step (in place). t = time at the start of the step."""
    b_on = p["b_on"] if b_on is None else b_on
    al = np.where(b_on & (t >= p["t_b"]) & (t < p["t_b"] + p["d_b"]), p["a_b"], 0.0)
    # neighbor longitudinal: IDM on the lead once (partly) in lane 0 and behind the lead, else hold its speed
    gap_nl = S["xl"] - S["xn"] - LEN
    follow = (S["yn"] < 2.5) & (S["xl"] > S["xn"])
    an = np.where(follow, idm(S["vn"], p["v_n0"], gap_nl, S["vn"] - S["vl"]), np.clip(0.5 * (p["v_n0"] - S["vn"]), -2, 2))
    if allow_new:
        started = ~np.isnan(S["ts"])
        gap_ne = S["xn"] - S["xe"] - LEN
        room = S["xl"] - S["xn"] - LEN
        polite = p["c_on"] & ~p["adv"] & ~started & ~S["aband"] & (t >= p["t_c"]) & (gap_ne >= p["g_min"]) & (room >= 8)
        S["aband"] |= p["c_on"] & ~p["adv"] & ~started & (t > p["t_c"] + 2.0) & ~polite
        adv = np.zeros_like(polite)
        if xe_plan_at_Tlc is not None:
            pred = S["xn"] + S["vn"] * p["T_lc"] - xe_plan_at_Tlc - LEN
            adv = p["c_on"] & p["adv"] & ~started & (t >= p["t_c"]) & (gap_ne >= 0) & (room >= 5) & \
                  (pred >= p["g_min"]) & (pred <= p["g_max"])
        S["ts"] = np.where(polite | adv, t, S["ts"])
    S["vl"] = np.maximum(S["vl"] + al * DT, 0.0)
    S["xl"] = S["xl"] + S["vl"] * DT
    S["vn"] = np.maximum(S["vn"] + an * DT, 0.0)
    S["xn"] = S["xn"] + S["vn"] * DT
    started = ~np.isnan(S["ts"])
    s = np.where(started, (t + DT - np.nan_to_num(S["ts"])) / p["T_lc"], 0.0)
    S["yn"] = LANE * (1 - smoothstep(s))


def revealed_future(S: dict, p: dict, t: float, steps: int = F):
    """Future of lead/neighbor with only already-started events (what a privileged-but-causal expert can know)."""
    R = {k: v.copy() for k, v in S.items()}
    b_rev = p["b_on"] & (p["t_b"] <= t + 1e-9)
    out = np.zeros((len(S["xe"]), 3, steps))
    for j in range(steps):
        others_step(R, p, t + j * DT, allow_new=False, b_on=b_rev)
        out[:, 0, j], out[:, 1, j], out[:, 2, j] = R["xl"], R["xn"], R["yn"]
    return out                                                     # (N, 3, F): lead x, neighbor x, neighbor y


# ===================================================================================================== ego planning
def rollout_ego(xe, ve, acc):
    """xe, ve (N,), acc (..., F) -> x, v (..., F) after each step (speed clipped at 0)."""
    v = np.broadcast_to(ve.reshape(ve.shape + (1,) * (acc.ndim - 2)), acc.shape[:-1]).astype(float).copy()
    x = np.broadcast_to(xe.reshape(xe.shape + (1,) * (acc.ndim - 2)), acc.shape[:-1]).astype(float).copy()
    vs, xs = np.empty(acc.shape), np.empty(acc.shape)
    for j in range(acc.shape[-1]):
        v = np.maximum(v + acc[..., j] * DT, 0.0)
        x = x + v * DT
        vs[..., j], xs[..., j] = v, x
    return xs, vs


_G1, _G2 = np.meshgrid(A_GRID, A_GRID, indexing="ij")
GRID_ACC = np.concatenate([np.repeat(_G1.reshape(-1, 1), 10, 1), np.repeat(_G2.reshape(-1, 1), F - 10, 1)], 1)  # (121, F)


def plan_cost(xs, vs, acc, fut, v_des, a_prev):
    """Cost of ego candidates. xs, vs, acc (N, G, F); fut (N, 3, F)."""
    lx, nx, ny = fut[:, None, 0], fut[:, None, 1], fut[:, None, 2]
    dreq = 2.0 + 0.6 * vs
    gl = lx - xs - LEN
    rel_n = (ny < INLANE_Y) & (nx - xs > -LEN * 0.5)
    gn = np.where(rel_n, nx - xs - LEN, np.inf)
    gap = np.minimum(gl, gn)
    viol = np.maximum(dreq - gap, 0.0)
    coll = (gap < 0).any(-1)
    return (50.0 * (viol ** 2).mean(-1) + 1000.0 * coll + 0.05 * ((vs - v_des[:, None, None]) ** 2).mean(-1)
            + 0.3 * acc[..., 0] ** 2 + 0.15 * acc[..., -1] ** 2 + 0.5 * (acc[..., 0] - a_prev[:, None]) ** 2)


def expert_plan(S: dict, p: dict, t: float, a_prev, chunk: int = 1000):
    """Privileged (revealed-events) grid-search planner -> acceleration plan (N, F)."""
    fut = revealed_future(S, p, t)
    n = len(S["xe"])
    out = np.empty((n, F))
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        acc = np.broadcast_to(GRID_ACC, (min(chunk, n - i),) + GRID_ACC.shape)
        xs, vs = rollout_ego(S["xe"][sl], S["ve"][sl], acc)
        c = plan_cost(xs, vs, acc, fut[sl], p["v_des"][sl], a_prev[sl])
        out[sl] = GRID_ACC[c.argmin(1)]
    return out


# ===================================================================================================== episodes
REC = ("xe", "ve", "xl", "vl", "xn", "vn", "yn")


def run_episodes(p: dict, controller=None, log_plans: bool = False):
    """Simulate N episodes. controller(S, p, k, rec) -> (plan (N, F), info dict) is used from step T0 on
    (the expert drives the first 2 s and everything when controller is None)."""
    S = init_state(p)
    n = len(p["v_e0"])
    rec = {k: np.zeros((n, T + 1)) for k in REC}
    rec["ae"] = np.zeros((n, T))
    for kk in REC:
        rec[kk][:, 0] = S[kk]
    plan, plan_k, a_prev = np.zeros((n, F)), 0, np.zeros(n)
    infos = []
    for k in range(T):
        t = k * DT
        if k % REPLAN == 0:
            if controller is None or k < T0:
                plan, info = expert_plan(S, p, t, a_prev), None
            else:
                plan, info = controller(S, p, k, rec)
            plan_k = k
            if info is not None:
                infos.append((k, info))
        idx = k - plan_k
        a = np.clip(plan[:, idx], -8, 3)
        rest = plan[:, idx:]
        rest = np.concatenate([rest, np.repeat(rest[:, -1:], F, 1)], 1)[:, :F]
        xs, _ = rollout_ego(S["xe"], S["ve"], rest)
        j = np.clip(np.round(p["T_lc"] / DT).astype(int) - 1, 0, F - 1)
        xe_at = xs[np.arange(n), j]
        others_step(S, p, t, xe_plan_at_Tlc=xe_at)
        S["ve"] = np.maximum(S["ve"] + a * DT, 0.0)
        S["xe"] = S["xe"] + S["ve"] * DT
        a_prev = a
        rec["ae"][:, k] = a
        for kk in REC:
            rec[kk][:, k + 1] = S[kk]
    rec["ts"] = S["ts"]
    rec["infos"] = infos
    return rec


def outcomes(rec: dict) -> dict:
    """Per-episode collision, min gap, stop and progress (from step T0)."""
    xe, xl, xn, yn, ve = rec["xe"], rec["xl"], rec["xn"], rec["yn"], rec["ve"]
    gl = xl - xe - LEN
    inl = yn < INLANE_Y
    gn = np.where(inl & (xn > xe - LEN), xn - xe - LEN, np.inf)
    side = inl & (np.abs(xn - xe) < LEN)
    gap = np.minimum(gl, gn)[:, T0:]
    coll = ((gap < 0) | side[:, T0:]).any(1)
    stopped = ve[:, T0:] < 1.0
    run = np.zeros(stopped.shape[0], int)
    best = np.zeros_like(run)
    for j in range(stopped.shape[1]):
        run = np.where(stopped[:, j], run + 1, 0)
        best = np.maximum(best, run)
    return dict(coll=coll, min_gap=gap.min(1), stop=best >= 10, progress=xe[:, -1] - xe[:, T0],
                cut=~np.isnan(rec["ts"]))


# ===================================================================================================== learning windows
def features(rec: dict, p: dict, k) -> np.ndarray:
    """History window ending at step k (scalar or per-episode array) -> (N, FEAT) normalised features."""
    n = rec["xe"].shape[0]
    k = np.broadcast_to(np.asarray(k), (n,))
    idx = k[:, None] + np.arange(-H + 1, 1)[None]                 # (N, H)
    r = np.arange(n)[:, None]
    x0 = rec["xe"][np.arange(n), k][:, None]
    f = [(rec["xe"][r, idx] - x0) / 50, rec["ve"][r, idx] / 30,
         (rec["xl"][r, idx] - x0) / 50, rec["vl"][r, idx] / 30,
         (rec["xn"][r, idx] - x0) / 50, rec["vn"][r, idx] / 30, rec["yn"][r, idx] / LANE]
    return np.concatenate(f + [p["v_des"][:, None] / 30], 1).astype(np.float32)


def targets(rec: dict, k: int) -> np.ndarray:
    """Joint future after step k: ego accel (F), lead x, neighbor x (rel. ego x at k), neighbor y -> (N, 4, F)."""
    x0 = rec["xe"][:, k:k + 1]
    s = slice(k + 1, k + 1 + F)
    return np.stack([rec["ae"][:, k:k + F], rec["xl"][:, s] - x0, rec["xn"][:, s] - x0, rec["yn"][:, s]], 1).astype(np.float32)


def windows(rec: dict, p: dict):
    """All training windows of a batch of episodes: steps T0, T0+5, ..., T-F."""
    X, Y, C = [], [], []
    for k in range(T0, T - F + 1, REPLAN):
        X.append(features(rec, p, k))
        Y.append(targets(rec, k))
        C.append(np.stack([rec["xe"][:, k], rec["ve"][:, k], rec["xl"][:, k], rec["vl"][:, k], rec["xn"][:, k],
                           rec["vn"][:, k], rec["yn"][:, k]], 1).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(C)
