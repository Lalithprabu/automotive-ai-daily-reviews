"""PyTorch core of a toy CS-WAM: conformal safety-shielded latent world-action model.

CS-WAM (Cui, Wu, Yang; arXiv 2612.07204, abstract):
    * a latent WORLD-ACTION MODEL predicts the future scene given the ego's planned actions
    * ONLINE ADAPTIVE CONFORMAL INFERENCE (ACI) turns its predictions into calibrated safety bounds that keep their
      coverage when the traffic is out of distribution (89.8-90.5 % at a 90 % target vs 42.5-51.4 % for static
      conformal prediction, Occ3D-nuScenes / OccStress-nuScenes, five seeds)
    * a CLOSED-FORM LONGITUDINAL KKT SHIELD minimally edits the planner's acceleration so the ego stays behind the
      conformal bound (2,400 MetaDrive episodes: OOD collisions 49.0 % -> 0.0 %, violations 59.0 % -> 31.0 %;
      1.59 ms median latency, P99 3.56x lower than CBF-QP)

Toy mapping (my construction, abstract-only rebuild):
    WorldActionModel  obs history (B, 10, 9) -> GRU encoder -> latent z0 (B, 64)
                      action-conditioned latent rollout z_k = GRUCell(emb(a_k), z_{k-1}), k = 1..20 (2 s at 10 Hz)
                      decoder z_k -> predicted in-lane bumper gap g_hat_k (m): a 1-D "occupancy" of the ego corridor
    score             s = max_k (g_hat_k - g_k) / sigma_k   (one-sided: only an OVER-estimated gap is dangerous;
                      sigma_k = per-step residual scale from ID validation). Covered  <=>  g_k >= g_hat_k - q sigma_k
                      for every k.
    StaticCP          q = conformal quantile of ID calibration scores, fixed forever
    ACI               alpha_{t+1} = alpha_t + gamma (alpha - err_t), err_t = 1[s_t > q_t] (label arrives H steps late);
                      q_t = empirical (1 - alpha_t) quantile of calibration + recent scores (Gibbs & Candes 2021)
    kkt_shield        min_a (a - a_nom)^2  s.t.  ego displacement(a, k) + d_min <= lower-bound gap_k + obstacle
                      displacement_k  for all k,  a_min <= a <= a_max. One variable => KKT gives the closed form
                      a* = clip(min(a_nom, min_k u_k), a_min, a_max), with u_k solved analytically (incl. stopping)
    cbf_qp            baseline: discrete CBF h_{t+1} >= (1 - lam) h_t, solved by a generic QP solver (SLSQP)

Shapes: B batch, H = 10 history steps, K = 20 horizon steps, D = 9 obs features, d = 64 latent width.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

from .world import DT, H_OBS, H_PRED, OBS_DIM


# ============================================================================================= world-action model
class WorldActionModel(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(OBS_DIM, d), nn.GELU())
        self.enc = nn.GRU(d, d, batch_first=True)
        self.a_emb = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.cell = nn.GRUCell(d, d)
        self.dec = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 1))

    def encode(self, obs):
        """obs (B, H, 9) -> z0 (B, d)."""
        _, h = self.enc(self.inp(obs))
        return h[0]

    def forward(self, obs, act):
        """obs (B, H, 9), act (B, K) planned ego accelerations (m/s^2) -> g_hat (B, K) in metres.

        Prediction = currently observed gap + learned change, so the net only models the dynamics.
        """
        z = self.encode(obs)                                                       # (B, d)
        g0 = obs[:, -1, 8] * 50.0                                                  # observed in-lane gap now (m)
        out = []
        for k in range(act.shape[1]):
            u = torch.stack([act[:, k] / 5.0, torch.full_like(act[:, k], (k + 1) / H_PRED)], -1)
            z = self.cell(self.a_emb(u), z)                                         # action-conditioned latent step
            out.append(self.dec(torch.cat([z, g0[:, None] / 50.0], -1)).squeeze(-1))
        return g0[:, None] + 10.0 * torch.stack(out, 1)                             # (B, K)

    def loss(self, obs, act, gap):
        return nn.functional.smooth_l1_loss(self.forward(obs, act) / 10.0, gap / 10.0)


# ============================================================================================= conformal layer
def scores(g_hat, g, sigma):
    """One-sided normalised nonconformity: (N, K) -> (N,). Positive = the model promised more room than there was."""
    return ((g_hat - g) / sigma).max(-1)


def conformal_quantile(s, alpha):
    """Finite-sample split-conformal quantile ceil((n+1)(1-alpha))/n."""
    s = np.sort(np.asarray(s))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[min(k, n) - 1]) if k <= n else float("inf")


class StaticCP:
    def __init__(self, cal_scores, alpha=0.1):
        self.q = conformal_quantile(cal_scores, alpha)

    def quantile(self):
        return self.q

    def update(self, s):
        pass


class ACI:
    """Adaptive conformal inference with delayed feedback.

    alpha_t moves up when we cover too often and down after every miss; q_t is the (1 - alpha_t) quantile of the
    calibration scores plus a window of recent online scores (see quantile() for the alpha_t <= 0 case).
    """

    def __init__(self, cal_scores, alpha=0.1, gamma=0.005, window=400, a_floor=0.005):
        self.alpha, self.gamma, self.a_floor = alpha, gamma, a_floor
        self.a_t = alpha
        self.cal = np.asarray(cal_scores, float)
        self.recent = deque(maxlen=window)
        self.q = conformal_quantile(self.cal, alpha)

    def quantile(self):
        """q_t = (1 - alpha_t) quantile of calibration + recent scores, with alpha_t floored at a_floor.

        Plain ACI returns an infinite bound when alpha_t <= 0. With 2 s delayed, strongly correlated labels one
        cut-in produces ~20 misses in a row and alpha_t dips below 0 often, so I floor it (a_floor = 0.005, the
        99.5 % empirical quantile) instead of returning infinity. alpha_t itself is not clipped.
        """
        pool = np.concatenate([self.cal[:: max(1, len(self.cal) // 400)], np.asarray(self.recent)]) \
            if self.recent else self.cal
        level = 1 - min(max(self.a_t, self.a_floor), 1.0)
        self.q = float(np.quantile(pool, level))
        return self.q

    def update(self, s, q_used):
        """s: realised score of a prediction made H steps ago, q_used: the quantile that prediction was given."""
        err = float(s > q_used)
        self.a_t = self.a_t + self.gamma * (self.alpha - err)
        self.recent.append(s)
        return err


# ============================================================================================= shields
def ego_disp(v, a, tau):
    """Displacement after tau seconds at constant accel a, with the car stopping (no reversing). Broadcasts."""
    t_stop = np.where(a < 0, v / np.maximum(-a, 1e-9), np.inf)
    moving = tau < t_stop
    return np.where(moving, v * tau + 0.5 * a * tau ** 2, v ** 2 / np.maximum(-2 * a, 1e-9))


def kkt_shield(a_nom, v, room, a_min=-9.0, a_max=2.0):
    """Closed-form longitudinal shield, vectorised.

    a_nom (N,), v (N,) ego speed, room (N, K) = how far the ego may travel by step k (lower-bound gap_k + its own
    nominal displacement - d_min, i.e. absolute room in front of the ego's current bumper).
    Problem:  min (a - a_nom)^2  s.t.  disp(v, a, tau_k) <= room_k  for all k,  a_min <= a <= a_max.
    disp is monotone increasing in a, so each constraint is an upper bound a <= u_k:
        moving case  : u_k = 2 (room_k - v tau_k) / tau_k^2           (valid if u_k >= -v / tau_k)
        stopping case: u_k = -v^2 / (2 room_k)                        (car stops before tau_k)
        room_k <= 0  : infeasible -> a_min (maximum braking)
    KKT for one variable with active upper bounds: a* = clip(min(a_nom, min_k u_k), a_min, a_max).
    Returns a* (N,) and the index of the binding step (-1 if none).
    """
    K = room.shape[1]
    tau = DT * np.arange(1, K + 1)[None]                                            # (1, K)
    v = v[:, None]
    u_move = 2 * (room - v * tau) / tau ** 2
    u_stop = -v ** 2 / (2 * np.maximum(room, 1e-6))
    u = np.where(u_move >= -v / tau, u_move, u_stop)
    u = np.where(room <= 0, a_min, u)
    u_min = u.min(1)
    a = np.clip(np.minimum(a_nom, u_min), a_min, a_max)
    bind = np.where(u_min < a_nom, u.argmin(1), -1)
    return a, bind


def cbf_qp(a_nom, v, gap_lo, v_obs, a_min=-9.0, a_max=2.0, lam=0.3, t_h=0.5, d_min=2.0):
    """Baseline CBF-QP for ONE vehicle (scalar inputs), solved with a generic QP solver.

    h = gap_lo - d_min - t_h v, discrete-time CBF:  h_{t+1} >= (1 - lam) h_t, with gap_lo the conformal lower bound
    on the next-step gap and the obstacle moving at v_obs. Linear in a, solved by SLSQP as a generic QP would be.
    """
    h0 = gap_lo - d_min - t_h * v

    def h1(a):
        v1 = max(v + a[0] * DT, 0.0)
        d_ego = 0.5 * (v + v1) * DT
        return (gap_lo + v_obs * DT - d_ego) - d_min - t_h * v1 - (1 - lam) * h0

    res = minimize(lambda a: (a[0] - a_nom) ** 2, x0=[float(np.clip(a_nom, a_min, a_max))], method="SLSQP",
                   bounds=[(a_min, a_max)], constraints=[{"type": "ineq", "fun": h1}],
                   options=dict(maxiter=50, ftol=1e-9))
    return float(res.x[0]) if res.success else a_min
