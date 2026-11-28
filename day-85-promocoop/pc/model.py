"""PyTorch core of a ProMo-CoOp-style trajectory predictor. Re-implementation from the ABSTRACT of arXiv 2611.28720
(Danyang Li, Ana Theodora Balaci, Matthew Cleaveland, Roberto Tron, "Data-Driven Trajectory Prediction via
Probabilistic Modes and Constrained Optimization").

What the abstract states, and where it lives in this file:
  (1) trajectories are clustered into BEHAVIOURAL MODES with a GAUSSIAN MIXTURE MODEL      -> class ConditionalGMM
  (2) at prediction time, ONE CANDIDATE TRAJECTORY PER MODE is obtained from a CONVEX OPTIMISATION
                                                                                          -> class ModeQP
  (3) optional SIGNAL TEMPORAL LOGIC constraints can be added to that optimisation         -> stl_* functions
  (4) the PREDICATE SATISFACTION PROBABILITIES are estimated with CONDITIONAL FLOW MATCHING
                                                                                          -> class CFMNet, satisfaction_prob
  (5) it outperforms state-of-the-art baselines                 -> evaluate.py (DeepMTP and CFMNet as the baselines)
Everything below the level of those sentences is my construction: fitting the GMM on the JOINT (history features,
future) vector so each mode can be conditioned on the observed history; the Mahalanobis-to-mode-mean +
acceleration objective; the batched ADMM solver; the single STL spec (red-light stop); and gating the constraint on
P(phi) >= tau.

Shapes (B batch, K modes, H = 24 history features, T = 15 future steps, F = 2T = 30 future coordinates):
    h        (B, H)        [x0, y0, 9 relative history points, is_red, ttc/10, gap/50, lead_v/15]
    future f (B, T, 2)     displacements p_t - p_0 in metres (canonical south-approach frame)
    GMM      h -> probs (B, K), means (B, K, T, 2), precision W (K, F, F)
    QP       means + W + history velocity (+ STL bounds) -> trajectories (B, K, T, 2)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sim import DT, T_FUT

H_DIM = 24
F_DIM = 2 * T_FUT


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ===================================================================================== (1) probabilistic modes
class ConditionalGMM(nn.Module):
    """A full-covariance GMM over z = [h_std (H), f_std (F)] (standardised), fitted offline by EM (sklearn), then
    used as a CONDITIONAL model. For component k with mean (mu_h, mu_f) and covariance [[S_hh, S_hf], [S_fh, S_ff]]:
        p(k | h)      ∝ pi_k N(h; mu_h, S_hh)                       (behaviour-mode probability)
        E[f | h, k]   = mu_f + A_k (h - mu_h),  A_k = S_fh S_hh^-1   (the mode's trajectory, adapted to this history)
        Cov[f | h, k] = S_ff - A_k S_hf                              (does not depend on h)
    The conditional covariance, converted to metres, becomes the Mahalanobis weight W_k of that mode's QP."""

    def __init__(self, weights, means, covs, mu, sd, eps_m=0.05):
        super().__init__()
        w, m, c = (torch.as_tensor(x, dtype=torch.float64) for x in (weights, means, covs))
        K, D = m.shape
        H = D - F_DIM
        S_hh, S_hf, S_fh, S_ff = c[:, :H, :H], c[:, :H, H:], c[:, H:, :H], c[:, H:, H:]
        L = torch.linalg.cholesky(S_hh)                                   # (K, H, H)
        A = torch.linalg.solve(S_hh, S_hf).transpose(1, 2)                # (K, F, H) = S_fh S_hh^-1
        S_c = S_ff - A @ S_hf                                             # (K, F, F)
        sd_f = torch.as_tensor(sd[H:], dtype=torch.float64)
        S_m = S_c * sd_f[None, :, None] * sd_f[None, None, :]             # metres^2
        W = torch.linalg.inv(S_m + eps_m ** 2 * torch.eye(F_DIM, dtype=torch.float64))
        logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
        for name, val in dict(log_pi=torch.log(w), mu_h=m[:, :H], mu_f=m[:, H:], L=L, A=A, W=W, logdet=logdet,
                              mu=torch.as_tensor(mu, dtype=torch.float64),
                              sd=torch.as_tensor(sd, dtype=torch.float64)).items():
            self.register_buffer(name, val.float())
        self.K = K

    def forward(self, h):
        """h (B, H) raw features -> probs (B, K), means (B, K, T, 2) in metres."""
        hs = (h - self.mu[:H_DIM]) / self.sd[:H_DIM]                      # (B, H) standardised
        d = hs[:, None, :] - self.mu_h[None]                              # (B, K, H)
        sol = torch.linalg.solve_triangular(self.L[None].expand(len(h), -1, -1, -1), d[..., None], upper=False)
        maha = sol.squeeze(-1).pow(2).sum(-1)                             # (B, K)
        logp = self.log_pi[None] - 0.5 * (maha + self.logdet[None] + H_DIM * math.log(2 * math.pi))
        probs = logp.softmax(-1)
        f_std = self.mu_f[None] + torch.einsum("kfh,bkh->bkf", self.A, d)   # (B, K, F)
        f = f_std * self.sd[H_DIM:] + self.mu[H_DIM:]
        return probs, f.view(len(h), self.K, T_FUT, 2)


# ===================================================================================== (2) convex optimisation per mode
def second_diff(T=T_FUT):
    """D (2T, 2T): accelerations a_t = f_t - 2 f_{t-1} + f_{t-2} for t = 1..T, per axis, with f_0 = 0 (the
    current position) and f_{-1} = -v0*DT supplied through the offset vector b: a = D f - b."""
    Dm = torch.zeros(T, T)
    for t in range(T):
        Dm[t, t] = 1.0
        if t >= 1:
            Dm[t, t - 1] = -2.0
        if t >= 2:
            Dm[t, t - 2] = 1.0
    return torch.kron(Dm, torch.eye(2))                                  # interleaved (x1, y1, x2, y2, ...)


class ModeQP(nn.Module):
    """For every (sample b, mode k), solve the convex QP

        min_f  1/2 (f - m_bk)^T W_k (f - m_bk)  +  lam/2 * || (D f - b_b) / DT^2 ||^2
        s.t.   f_y,t <= u_bt          (STL bounds; u = +inf where the spec does not constrain step t)

    m_bk = the GMM mode mean conditioned on the history, W_k = its conditional precision (metres), the second term
    = squared accelerations including the hand-over from the observed velocity v0. Without bounds this is the
    closed form f = Q^-1 c; with bounds it is solved by batched ADMM (bounds are on single coordinates, so the
    z-update is a clamp). Everything is differentiable torch, runs on any device, no external solver."""

    def __init__(self, W, lam=1.0, iters=300):
        super().__init__()
        K = W.shape[0]
        D = second_diff()
        self.lam = lam / DT ** 4
        Q = W + self.lam * (D.T @ D)[None]                               # (K, F, F)
        sel = torch.zeros(T_FUT, F_DIM)
        sel[torch.arange(T_FUT), 2 * torch.arange(T_FUT) + 1] = 1.0      # picks y_1 .. y_T
        rho = torch.diagonal(Q, dim1=1, dim2=2).mean(1)                  # (K,) ADMM penalty ~ curvature scale
        self.register_buffer("W", W)
        self.register_buffer("D", D)
        self.register_buffer("Qinv", torch.linalg.inv(Q))
        self.register_buffer("S", sel)
        self.register_buffer("rho", rho)
        self.register_buffer("Minv", torch.linalg.inv(Q + rho[:, None, None] * (sel.T @ sel)[None]))
        self.iters, self.K = iters, K

    def forward(self, m, v0, u=None):
        """m (B, K, T, 2) mode means, v0 (B, 2) observed velocity, u (B, T) bounds on f_y or None.
        -> f (B, K, T, 2)."""
        B = m.shape[0]
        b = torch.zeros(B, F_DIM, device=m.device)
        b[:, :2] = v0 * DT                                               # a_1 = f_1 - 2*0 + f_{-1} = f_1 - v0*DT
        c = torch.einsum("kfg,bkg->bkf", self.W, m.reshape(B, self.K, F_DIM)) + \
            self.lam * (b @ self.D)[:, None, :]                          # (B, K, F)
        f = torch.einsum("kfg,bkg->bkf", self.Qinv, c)                   # unconstrained optimum
        if u is None or not torch.isfinite(u).any():
            return f.view(B, self.K, T_FUT, 2)
        act = torch.isfinite(u).any(1)                                   # samples that carry a constraint
        ca, ua = c[act], u[act][:, None, :].expand(-1, self.K, -1)       # (Ba, K, F), (Ba, K, T)
        z = torch.einsum("tf,bkf->bkt", self.S, f[act]).clamp(max=ua)
        w = torch.zeros_like(z)
        rho = self.rho[None, :, None]
        for _ in range(self.iters):
            fa = torch.einsum("kfg,bkg->bkf", self.Minv, ca + rho * torch.einsum("tf,bkt->bkf", self.S, z - w))
            sf = torch.einsum("tf,bkf->bkt", self.S, fa)
            z = (sf + w).clamp(max=ua)
            w = w + sf - z
        # final projection of the y coordinates so the returned trajectory satisfies the bound exactly
        fa = fa.view(-1, self.K, T_FUT, 2).clone()
        fa[..., 1] = torch.minimum(fa[..., 1], ua)
        f = f.view(B, self.K, T_FUT, 2).clone()
        f[act] = fa
        return f


def velocity(hist_rel_last, n=5):
    """Least-squares velocity from the last n history points. hist (B, T_HIST, 2) -> (B, 2) m/s."""
    p = hist_rel_last[:, -n:]
    t = torch.arange(n, dtype=p.dtype, device=p.device) * DT
    t = t - t.mean()
    return ((p - p.mean(1, keepdim=True)) * t[None, :, None]).sum(1) / (t * t).sum()


# ===================================================================================== (3) STL
def stl_robustness(f, u):
    """phi = G_[t in window] ( f_y,t <= u_t ).  Robustness rho = min over the window of (u_t - f_y,t);
    phi holds iff rho >= 0.  f (..., T, 2), u (..., T) with +inf outside the window -> (...)."""
    r = u - f[..., 1]
    r = torch.where(torch.isfinite(u), r, torch.full_like(r, 1e6))
    return r.min(-1).values


# ===================================================================================== (4) conditional flow matching
class CFMNet(nn.Module):
    """Velocity field v_theta(x_s, s, h) of a conditional flow from N(0, I) to the standardised future f_std.
    Training: x_s = (1 - s) x0 + s x1, target x1 - x0 (rectified-flow / CFM). Sampling: Euler, n steps.
    Used twice: as a generative baseline predictor, and to estimate P(phi | h) for the STL gate."""

    def __init__(self, w=256, depth=4):
        super().__init__()
        self.inp = nn.Linear(F_DIM + H_DIM + 16, w)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
                                     for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, F_DIM))

    @staticmethod
    def temb(s):
        fr = torch.exp(torch.linspace(0, math.log(100.0), 8, device=s.device))
        a = s[:, None] * fr[None] * math.pi
        return torch.cat([a.sin(), a.cos()], 1)

    def forward(self, x, s, hs):
        z = self.inp(torch.cat([x, hs, self.temb(s)], 1))
        for blk in self.blocks:
            z = z + blk(z)
        return self.out(z)

    def loss(self, x1, hs):
        x0 = torch.randn_like(x1)
        s = torch.rand(len(x1), device=x1.device)
        xs = (1 - s[:, None]) * x0 + s[:, None] * x1
        return F.mse_loss(self(xs, s, hs), x1 - x0)

    @torch.no_grad()
    def sample(self, hs, n, steps=16, gen=None):
        """hs (B, H) standardised -> (B, n, F) standardised samples."""
        B = len(hs)
        h = hs.repeat_interleave(n, 0)
        x = torch.randn(B * n, F_DIM, device=hs.device, generator=gen)
        for i in range(steps):
            s = torch.full((B * n,), i / steps, device=hs.device)
            x = x + self(x, s, h) / steps
        return x.view(B, n, F_DIM)


def satisfaction_prob(samples_m, u):
    """P(phi | h) estimated from CFM samples. samples_m (B, n, T, 2) metres, u (B, T) -> (B,)."""
    return (stl_robustness(samples_m, u[:, None, :]) >= 0).float().mean(1)


# ===================================================================================== baseline: deep multimodal regressor
class DeepMTP(nn.Module):
    """The 'old way': a neural multi-modal trajectory regressor (MultiPath / MTP-style). An MLP maps h to K
    trajectories + K logits; trained winner-takes-all (ADE of the best mode) + cross-entropy on that mode."""

    def __init__(self, K=6, w=384, depth=4):
        super().__init__()
        self.K = K
        layers = [nn.Linear(H_DIM, w), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(w, w), nn.SiLU()]
        self.body = nn.Sequential(*layers)
        self.traj = nn.Linear(w, K * F_DIM)
        self.logit = nn.Linear(w, K)

    def forward(self, hs):
        z = self.body(hs)
        return self.traj(z).view(len(hs), self.K, F_DIM), self.logit(z)


# ===================================================================================== the full predictor
class ProMoCoOp(nn.Module):
    """h -> top-k behaviour modes (GMM) -> one QP trajectory per mode, with the STL spec added when
    gate = 'none' (never), 'always' (whenever the rule applies) or 'cfm' (when P_cfm(phi | h) >= tau)."""

    def __init__(self, gmm: ConditionalGMM, lam=1.0, top=6, cfm: CFMNet | None = None, tau=0.5, n_mc=64):
        super().__init__()
        self.gmm, self.qp = gmm, ModeQP(gmm.W, lam)
        self.top, self.cfm, self.tau, self.n_mc = top, cfm, tau, n_mc

    @torch.no_grad()
    def forward(self, h, hist_rel, u=None, gate="none", gen=None):
        """h (B, H), hist_rel (B, T_HIST, 2) history relative to the current point, u (B, T) STL bounds.
        -> trajectories (B, top, T, 2), probabilities (B, top), p_sat (B,) or None, enforced (B,) bool."""
        probs, means = self.gmm(h)
        v0 = velocity(hist_rel)
        p_sat, enf = None, torch.zeros(len(h), dtype=torch.bool)
        uu = None
        if u is not None and gate != "none":
            has = torch.isfinite(u).any(1)
            if gate == "always":
                enf = has
            else:
                hs = (h - self.gmm.mu[:H_DIM]) / self.gmm.sd[:H_DIM]
                smp = self.cfm.sample(hs, self.n_mc, gen=gen) * self.gmm.sd[H_DIM:] + self.gmm.mu[H_DIM:]
                p_sat = satisfaction_prob(smp.view(len(h), self.n_mc, T_FUT, 2), u)
                enf = has & (p_sat >= self.tau)
            uu = torch.where(enf[:, None], u, torch.full_like(u, float("inf")))
        traj = self.qp(means, v0, uu)
        p, idx = probs.topk(self.top, -1)
        traj = torch.gather(traj, 1, idx[:, :, None, None].expand(-1, -1, T_FUT, 2))
        return traj, p / p.sum(-1, keepdim=True), p_sat, enf


def fit_gmm(h, f, K, seed=0, reg=1e-3, max_iter=300):
    """EM on standardised z = [h, f] with sklearn, then wrap as ConditionalGMM. h (N, H), f (N, T, 2) numpy."""
    from sklearn.mixture import GaussianMixture
    z = np.concatenate([h, f.reshape(len(f), -1)], 1).astype(np.float64)
    mu, sd = z.mean(0), z.std(0) + 1e-6
    g = GaussianMixture(K, covariance_type="full", reg_covar=reg, random_state=seed, max_iter=max_iter,
                        n_init=1, init_params="k-means++")
    g.fit((z - mu) / sd)
    return ConditionalGMM(g.weights_, g.means_, g.covariances_, mu, sd), g


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    h = rng.normal(size=(500, H_DIM)).astype(np.float32)
    f = rng.normal(size=(500, T_FUT, 2)).astype(np.float32)
    gmm, _ = fit_gmm(h, f, 4)
    pm = ProMoCoOp(gmm, top=3)
    hist = torch.randn(7, 10, 2)
    u = torch.full((7, T_FUT), float("inf"))
    u[:3, :8] = 0.0
    tr, p, _, enf = pm(torch.from_numpy(h[:7]), hist, u, gate="always")
    print(tuple(tr.shape), tuple(p.shape), enf.tolist(), float(tr[:3, :, :8, 1].max()))
    print("CFMNet", f"{n_params(CFMNet()):,}", "DeepMTP", f"{n_params(DeepMTP()):,}")
