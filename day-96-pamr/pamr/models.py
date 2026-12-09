"""PyTorch core of a toy PAMR: Precedence-Aware Mode Repair for multimodal trajectory forecasting.

PAMR (Shebly, Garaaghaji, Oner; arXiv 2612.09020, abstract only):
    * K-mode forecasters are scored on geometric error (minADE / minFDE) but interactive driving hinges on WHO ENTERS A
      SHARED CONFLICT ZONE FIRST: a precedence relation over agent-zone entry events.
    * three diagnostics: PRECEDENCE COVERAGE (is the true order among the K modes?), ORDER-COLLAPSE RATE (do all K
      modes tell the same order story?) and BAD-WINNER SELECTION (top mode has the wrong order although a right-order
      mode exists). Learned K-mode predictors fail all three on four datasets.
    * PAMR is POST-HOC on a FROZEN predictor:
        PAMR-Warp    re-times base modes with a MONOTONIC TIME WARP -> precedence-targeted candidates (paths unchanged)
        PAMR-Select  estimates precedence from agent context and picks an order-consistent mode from the pool
      claimed: better coverage, less collapse, fewer bad winners, geometric accuracy preserved.

Toy mapping (my construction; the paper's equations were not readable):
    BasePredictor   histories of 2 agents (N, 2, 21, 4) -> MLP -> K joint modes (N, K, 2, 40, 2) + logits (N, K),
                    trained winner-take-all on joint ADE (the usual geometric objective)
    PrecedenceNet   same histories -> P(A first, B first, neither) (N, 3)
    TimeWarp        per agent and mode: polyline of the predicted path + progress profile s(t). A new profile is
                    s_new(t) = s_base(tau(t)), tau(0) = 0, tau(t+1) = tau(t) + r(t), r >= 0  => monotonic by construction,
                    geometry unchanged. Two rate laws:
                        hold     (the agent that must YIELD): r <= 1, speed capped so it can stop 1.5 m before the zone
                                 (decel <= 4 m/s^2) until the other agent has left the zone + 0.5 s, then ramps at 2 m/s^2
                        advance  (the agent that must GO FIRST): 1 <= r <= 4, removing a predicted stall / slowdown
                                 before the zone (speed back to max(current, 6 m/s), ramping at 2 m/s^2), then
                                 relaxing to the base speed profile at <= 2 m/s^2
                    a candidate is kept only if its order really is the target and its peak braking <= 8 m/s^2
    PAMR            pool = K base modes + up to 2K warped candidates;
                    Warp : if an order with P_prec >= p_min is missing from the K-set, the best warped candidate of
                           that order replaces the least likely base mode whose order is held by >= 2 modes
                    Select: top-1 = argmax_k  log p_mode(k) + lam * log P_prec(order(k)),
                           warped candidates inherit their parent's p_mode times exp(-w)

Shapes: N scenes, K modes, A = 2 agents, T = 40 future steps (4 s at 10 Hz), T_EXT = 60 internal warp steps.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import BOX, DT, FEAT, H_OBS, H_PRED

A_DEC, A_ACC, A_MAX, R_MAX, STOP_MARGIN, RELEASE = 4.0, 2.0, 8.0, 4.0, 1.5, 0.5
T_EXT = 60
N_EXT, EXT_STEP = 200, 1.0


# ============================================================================================= learned models
class BasePredictor(nn.Module):
    """Joint K-mode forecaster: (N, 2, 21, 4) -> modes (N, K, 2, 40, 2) displacements, logits (N, K)."""

    def __init__(self, k: int = 6, d: int = 256):
        super().__init__()
        self.k = k
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(2 * (H_OBS + 1) * FEAT, d), nn.GELU(),
                                 nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.traj = nn.Linear(d, k * 2 * H_PRED * 2)
        self.logit = nn.Linear(d, k)

    def forward(self, x):
        h = self.enc(x)                                                             # (N, d)
        step = self.traj(h).view(-1, self.k, 2, H_PRED, 2)                          # per-step displacement (m / 0.1 s)
        return step.cumsum(3), self.logit(h)                                        # (N, K, 2, T, 2), (N, K)

    @staticmethod
    def wta_loss(modes, logits, y):
        """Winner-take-all: regress only the mode with the lowest joint ADE; classify that mode."""
        ade = (modes - y[:, None]).norm(dim=-1).mean((2, 3))                       # (N, K)
        best = ade.argmin(1)
        reg = F.smooth_l1_loss(modes[torch.arange(len(y)), best], y)
        return reg + 0.5 * F.cross_entropy(logits, best), ade.min(1).values.mean()


class MarginalPredictor(nn.Module):
    """Marginal family: K modes PER AGENT (each agent's own WTA), joint modes = the K most likely pairs of the
    K x K product (independence assumption). This is how most single-agent benchmark models are combined."""

    def __init__(self, k: int = 6, d: int = 256):
        super().__init__()
        self.k = k
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(2 * (H_OBS + 1) * FEAT, d), nn.GELU(),
                                 nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.agent = nn.Embedding(2, d)
        self.traj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, k * H_PRED * 2))
        self.logit = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, k))

    def marginal(self, x):
        h = self.enc(x)[:, None] + self.agent.weight[None]                         # (N, 2, d)
        step = self.traj(h).view(-1, 2, self.k, H_PRED, 2)
        return step.cumsum(3), self.logit(h)                                        # (N, 2, K, T, 2), (N, 2, K)

    def forward(self, x):
        modes, logits = self.marginal(x)
        lp = logits.log_softmax(-1)
        joint = lp[:, 0, :, None] + lp[:, 1, None, :]                               # (N, K, K)
        top = joint.flatten(1).topk(self.k, 1)
        ia, ib = top.indices // self.k, top.indices % self.k
        r = torch.arange(len(x))[:, None]
        pair = torch.stack([modes[r, 0, ia], modes[r, 1, ib]], 2)                  # (N, K, 2, T, 2)
        return pair, top.values

    @staticmethod
    def wta_loss(m, y):
        modes, logits = m
        ade = (modes - y[:, :, None]).norm(dim=-1).mean(-1)                        # (N, 2, K)
        best = ade.argmin(-1)
        r = torch.arange(len(y))[:, None]
        reg = F.smooth_l1_loss(modes[r, torch.arange(2)[None], best], y)
        return reg + 0.5 * F.cross_entropy(logits.flatten(0, 1), best.flatten())


class PrecedenceNet(nn.Module):
    """P(order | agent context): 0 = A enters the zone first, 1 = B first, 2 = neither within 4 s."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(2 * (H_OBS + 1) * FEAT, d), nn.GELU(), nn.Linear(d, d),
                                 nn.GELU(), nn.Linear(d, 3))

    def forward(self, x):
        return self.net(x)


# ============================================================================================= precedence (torch)
def box_dist(xy):
    """Chebyshev distance to the zone boundary: < 0 inside the conflict box."""
    return xy.abs().amax(-1) - BOX


def entry_steps(fut):
    """fut (..., T, 2) -> 1-based first step inside the zone, inf if never. (...)"""
    inside = box_dist(fut) < 0
    first = inside.float().argmax(-1).float() + 1
    return torch.where(inside.any(-1), first, torch.full_like(first, math.inf))


def orders(fut):
    """fut (..., 2, T, 2) joint future -> precedence class (...): 0 A first, 1 B first, 2 neither."""
    e = entry_steps(fut)
    ea, eb = e[..., 0], e[..., 1]
    both_inf = torch.isinf(ea) & torch.isinf(eb)
    return torch.where(both_inf, torch.full_like(ea, 2), (ea > eb).float()).long()


def peak_braking(vel):
    """vel (M, T) per-step speeds -> peak deceleration (M,) in m/s^2 on 0.5 s moving averages (per-step speeds of a
    predicted trajectory carry centimetre jitter that would read as several m/s^2)."""
    sm = F.avg_pool1d(vel[:, None], 5, 1).squeeze(1)
    return ((sm[:, :-5] - sm[:, 5:]) / (5 * DT)).amax(1).clamp_min(0)


def traj_peak_braking(cur, traj):
    """cur (M, 2), traj (M, T, 2) -> peak braking (M,) of a trajectory, same estimator as for warped modes."""
    q = torch.cat([cur[:, None], traj], 1)
    return peak_braking((q[:, 1:] - q[:, :-1]).norm(dim=-1) / DT)


# ============================================================================================= monotonic time warp
class TimeWarp(nn.Module):
    """Re-times one agent's predicted path without changing its geometry (no learnable parameters)."""

    @staticmethod
    def profile(cur, traj, heading, speed):
        """Arc-length profile of a predicted path.

        cur (M, 2) current position, traj (M, T, 2) predicted positions, heading (M, 2) unit vector, speed (M,).
        Returns a dict with the extended polyline pts (M, T+1+N_EXT, 2), cumulative arc length L (same, no last dim),
        per-step base speeds vb (M, T), the extension speed v_ext (M,) and zone entry / exit arc lengths (M,).
        """
        Q = torch.cat([cur[:, None], traj], 1)                                      # (M, T+1, 2)
        seg = Q[:, 1:] - Q[:, :-1]
        ln = seg.norm(dim=-1)                                                       # (M, T)
        T = ln.shape[1]
        # direction to continue in: net displacement over the last 1 s, else over the whole path, else the heading
        # (a stalled prediction jitters by centimetres, so single segments can point backwards)
        d_end, d_all = Q[:, -1] - Q[:, -11], Q[:, -1] - Q[:, 0]
        dirv = torch.where((d_end.norm(dim=-1) > 0.3)[:, None], d_end,
                           torch.where((d_all.norm(dim=-1) > 0.3)[:, None], d_all, heading))
        dirv = dirv / dirv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # geometry beyond the horizon: straight continuation, needed when the advance warp runs time faster
        ext = Q[:, -1:] + dirv[:, None] * EXT_STEP * torch.arange(1, N_EXT + 1)[None, :, None]
        pts = torch.cat([Q, ext], 1)
        L = torch.cat([torch.zeros(len(Q), 1), (pts[:, 1:] - pts[:, :-1]).norm(dim=-1).cumsum(1)], 1)
        v_ext = torch.maximum(ln[:, -1] / DT, torch.maximum(0.5 * speed, torch.ones_like(speed)))
        # zone entry / exit along the polyline, linearly refined on the crossing segment
        f = box_dist(pts)                                                           # (M, P)
        ins = f < 0
        has_in = ins.any(1)
        i_in = ins.float().argmax(1).clamp_min(1)
        s_in = TimeWarp._cross(L, f, i_in)
        after = (~ins) & (torch.arange(pts.shape[1])[None] > i_in[:, None])
        has_out = after.any(1) & has_in
        i_out = after.float().argmax(1).clamp_min(1)
        s_out = TimeWarp._cross(L, f, i_out)
        inf = torch.full_like(s_in, math.inf)
        return dict(pts=pts, L=L, s_grid=L[:, : T + 1], vb=ln / DT, v_ext=v_ext,
                    s_in=torch.where(has_in, s_in, inf), s_out=torch.where(has_out, s_out, inf))

    @staticmethod
    def _cross(L, f, i):
        r = torch.arange(len(L))
        f0, f1 = f[r, i - 1], f[r, i]
        frac = (f0 / (f0 - f1).where((f0 - f1).abs() > 1e-9, torch.ones_like(f0))).clamp(0, 1)
        return L[r, i - 1] + frac * (L[r, i] - L[r, i - 1])

    @staticmethod
    def s_base(p, tau):
        """Base progress at fractional time tau (M,) in steps; constant-speed extrapolation past the horizon."""
        T = p["vb"].shape[1]
        tc = tau.clamp(max=T)
        i0 = tc.floor().long().clamp(max=T - 1)
        fr = tc - i0
        r = torch.arange(len(tau))
        s_in = p["s_grid"][r, i0] + fr * (p["s_grid"][r, i0 + 1] - p["s_grid"][r, i0])
        return s_in + (tau - tc).clamp_min(0) * p["v_ext"] * DT

    @staticmethod
    def v_base(p, tau):
        T = p["vb"].shape[1]
        i0 = tau.floor().long().clamp(max=T - 1)
        v = p["vb"][torch.arange(len(tau)), i0]
        return torch.where(tau >= T, p["v_ext"], v)

    @staticmethod
    def positions(p, s):
        """Progress s (M, S) -> positions (M, S, 2) on the polyline."""
        L, pts = p["L"], p["pts"]
        i = torch.searchsorted(L.contiguous(), s.contiguous()).clamp(1, L.shape[1] - 1)
        l0, l1 = L.gather(1, i - 1), L.gather(1, i)
        fr = ((s - l0) / (l1 - l0).clamp_min(1e-9)).clamp(0, 1)[..., None]
        p0 = pts.gather(1, (i - 1)[..., None].expand(-1, -1, 2))
        p1 = pts.gather(1, i[..., None].expand(-1, -1, 2))
        return p0 + fr * (p1 - p0)

    def warp(self, p, speed, mode, t_release=None):
        """Run the rate law for T_EXT steps. mode: 'hold' (needs t_release (M,) in seconds) or 'advance'.

        Returns positions (M, T_EXT, 2), tau (M, T_EXT) and the peak braking (M,) in m/s^2.
        """
        M = len(speed)
        tau = torch.zeros(M)
        s = torch.zeros(M)
        v_prev = speed.clone()
        S, TAU, VEL = [], [], []
        s_stop = p["s_in"] - STOP_MARGIN
        v_ref = speed.clamp_min(6.0)
        for t in range(T_EXT):
            vb = self.v_base(p, tau)
            if mode == "hold":
                held = (t * DT) < t_release
                v_hold = (2 * A_DEC * (s_stop - s).clamp_min(0)).sqrt()
                v_cap = torch.where(held, v_hold, v_prev + A_ACC * DT)
                v_des = torch.minimum(vb, v_cap)
                r = torch.where(vb > 1e-3, (v_des / vb.clamp_min(1e-3)).clamp(0, 1), torch.ones_like(vb))
            else:
                before = s < p["s_in"]
                # before the zone: back to max(current speed, 6 m/s), ramping at A_ACC; inside / after it: relax
                # towards the base speed at <= 2 m/s^2 instead of snapping back (a snap reads as hard braking)
                v_go = torch.maximum(vb, torch.minimum(v_prev + A_ACC * DT, v_ref))
                v_relax = torch.maximum(vb, v_prev - 2.0 * DT)
                v_des = torch.where(before, v_go, v_relax)
                r = torch.where(vb > 1e-3, (v_des / vb.clamp_min(1e-3)).clamp(1, R_MAX),
                                torch.where(v_des > 0.05, torch.full_like(vb, R_MAX), torch.ones_like(vb)))
            tau = tau + r
            s_new = self.s_base(p, tau)
            v_new = (s_new - s) / DT
            s, v_prev = s_new, v_new
            S.append(s)
            TAU.append(tau)
            VEL.append(v_new)
        S = torch.stack(S, 1)
        return self.positions(p, S), torch.stack(TAU, 1), peak_braking(torch.stack(VEL, 1))


# ============================================================================================= PAMR
class PAMR(nn.Module):
    """Post-hoc precedence-aware mode repair on a frozen K-mode predictor."""

    def __init__(self, lam: float = 1.0, w: float = 1.0, p_min: float = 0.2):
        super().__init__()
        self.lam, self.w, self.p_min = lam, w, p_min
        self.tw = TimeWarp()

    @torch.no_grad()
    def candidates(self, cur, modes, heading, speed):
        """Warped candidates for both target orders.

        cur (N, 2, 2) current positions, modes (N, K, 2, T, 2) ABSOLUTE positions, heading (N, 2, 2), speed (N, 2).
        Returns cand (2, N, K, 2, T, 2), valid (2, N, K), peak braking (2, N, K).
        """
        N, K, _, T, _ = modes.shape
        rep = lambda z: z[:, None].expand(N, K, *z.shape[1:]).reshape(N * K, *z.shape[1:])
        c, h, v = rep(cur), rep(heading), rep(speed)
        m = modes.reshape(N * K, 2, T, 2)
        prof = [self.tw.profile(c[:, a], m[:, a], h[:, a], v[:, a]) for a in range(2)]
        out, valid, peaks = [], [], []
        for target in (0, 1):
            x, y = target, 1 - target                                               # x goes first, y yields
            px, _, pk_x = self.tw.warp(prof[x], v[:, x], "advance")
            ex = entry_steps(px)
            ins = box_dist(px) < 0
            after = (~ins) & (torch.arange(T_EXT)[None] + 1 > ex[:, None])
            t_exit = torch.where(after.any(1), after.float().argmax(1).float() + 1, torch.full_like(ex, math.inf))
            t_rel = t_exit * DT + RELEASE
            py, _, pk_y = self.tw.warp(prof[y], v[:, y], "hold", t_rel)
            pair = torch.zeros(N * K, 2, T, 2)
            pair[:, x], pair[:, y] = px[:, :T], py[:, :T]
            ok = (orders(pair) == target) & (torch.maximum(pk_x, pk_y) <= A_MAX)
            out.append(pair.view(N, K, 2, T, 2))
            valid.append(ok.view(N, K))
            peaks.append(torch.maximum(pk_x, pk_y).view(N, K))
        return torch.stack(out), torch.stack(valid), torch.stack(peaks)

    @torch.no_grad()
    def forward(self, cur, modes, logits, prec_logits, heading, speed, use_warp=True, use_select=True):
        """Returns the repaired K-set (N, K, 2, T, 2), its log-probs (N, K), top-1 index (N,), warped mask (N, K)
        and the peak braking of each kept mode (N, K; 0 for unwarped base modes)."""
        N, K = logits.shape
        logp = logits.log_softmax(1)
        lpp = prec_logits.log_softmax(1)                                            # (N, 3)
        o_base = orders(modes)                                                      # (N, K)
        S, LP, O = modes.clone(), logp.clone(), o_base.clone()
        warped = torch.zeros(N, K, dtype=torch.bool)
        brake = torch.zeros(N, K)
        r = torch.arange(N)
        if use_warp:
            cand, valid, peak = self.candidates(cur, modes, heading, speed)
            for target in (0, 1):
                v_ok = valid[target] & (o_base != target)
                c_lp = torch.where(v_ok, logp - self.w, torch.full_like(logp, -math.inf))
                best = c_lp.argmax(1)
                need = (lpp[:, target].exp() >= self.p_min) & ~(O == target).any(1) & v_ok.any(1)
                cnt = F.one_hot(O, 3).sum(1)                                        # (N, 3) modes per order
                elig = cnt.gather(1, O) >= 2                                        # slot's order survives removal
                slot = torch.where(elig, LP, torch.full_like(LP, math.inf)).argmin(1)
                do = need & elig.any(1)
                idx = r[do]
                S[idx, slot[do]] = cand[target, idx, best[do]]
                LP[idx, slot[do]] = c_lp[idx, best[do]]
                O[idx, slot[do]] = target
                warped[idx, slot[do]] = True
                brake[idx, slot[do]] = peak[target, idx, best[do]]
        score = LP + (self.lam * lpp.gather(1, O) if use_select else 0.0)
        return S, LP, score.argmax(1), warped, brake
