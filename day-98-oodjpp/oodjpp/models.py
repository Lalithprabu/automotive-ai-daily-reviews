"""PyTorch core of a toy "OOD-aware joint prediction and planning with contrastive learning and reconstruction-based
filtering" (Zhang, Shi, Lou, Lv; arXiv 2612.15629, abstract only).

Paper (abstract): a joint prediction-and-planning (JPP) model; Stackelberg-inspired sequential optimisation plus
diffusion models generate COUNTERFACTUAL critical samples; the ENCODER is trained on real + counterfactual samples,
the DECODER learns to RECONSTRUCT ANCHORS from the real dataset; at inference the JPP candidates are FILTERED by
CONTRASTIVE SIMILARITY scores and RECONSTRUCTION ERRORS, and a CONTINGENCY plan takes over when no candidate passes.
Trained on Argoverse 2, closed-loop tests on AV2 / HighD / RounD / NGSIM / nuScenes; best variant 85.3 % overall
successful-accomplishment; the contingency can be over-conservative (unnecessary stops).

Toy mapping (my construction; module sizes, losses, thresholds and the contingency are mine):
    JointPredictor   history features (B, 141) -> MLP trunk -> K = 6 JOINT modes. Each mode = an ego PLAN (30 accels)
                     + predictions of the lead (x) and the neighbour (x, y) over 3 s, plus a mode logit. Agent
                     positions are residuals on constant velocity. Trained winner-takes-all on the joint error.
    joint_repr       mode -> normalised joint trajectory J (4, 30): ego x (integrated plan), lead x, neighbour x, y.
    residual_repr    what both filters see: J minus each agent's constant-velocity extrapolation (x10).
    ContrastScorer   scene encoder f(history) and candidate encoder g(residual J) -> unit vectors; symmetric InfoNCE on
                     (scene, true joint future) pairs. Score s_c = cos(f, g(candidate)): "does this candidate look
                     like a future this scene produces?"
    AnchorAE         residual candidate (120) -> 16-d bottleneck -> residual, trained ONLY on real joint futures ("anchors from the
                     real dataset"). Score s_r = reconstruction MSE: "does this candidate look like real driving?"
    GatedPlanner     candidates sorted by mode probability; the first with s_c >= tau_c AND s_r <= tau_r is executed;
                     if none passes -> contingency plan (constant -6 m/s^2 until the next replan). Thresholds are quantiles on REAL
                     validation windows (2 % rejection each).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from .world import DT, F, FEAT, LANE

K = 6
TIME = torch.arange(1, F + 1, dtype=torch.float32) * DT                    # (F,) seconds after the current step
SCALE = torch.tensor([50.0, 50.0, 50.0, LANE]).view(1, 4, 1)               # normalisation of joint trajectories


def mlp(i, h, o, depth=2):
    layers, c = [], i
    for _ in range(depth):
        layers += [nn.Linear(c, h), nn.LayerNorm(h), nn.GELU()]
        c = h
    return nn.Sequential(*layers, nn.Linear(c, o))


def ego_x(acc, ve):
    """Integrate an acceleration plan (..., F) from speed ve (...) -> ego displacement (..., F) (speed >= 0)."""
    v = F_.relu(ve.unsqueeze(-1) + torch.cumsum(acc, -1) * DT)
    return torch.cumsum(v, -1) * DT


def joint_repr(acc, lead_x, nb_x, nb_y, ve):
    """-> normalised joint trajectory (..., 4, F)."""
    j = torch.stack([ego_x(acc, ve), lead_x, nb_x, nb_y], -2)
    return j / SCALE


def cv_repr(ctx, k=None):
    """Constant-velocity joint trajectory from the current state ctx (B, 7) -> (B, 4, F) or (B, k, 4, F)."""
    t = TIME.view(1, F)
    j = torch.stack([ctx[:, 1:2] * t, (ctx[:, 2:3] - ctx[:, 0:1]) + ctx[:, 3:4] * t,
                     (ctx[:, 4:5] - ctx[:, 0:1]) + ctx[:, 5:6] * t, ctx[:, 6:7].expand(-1, F)], 1) / SCALE
    return j if k is None else j.unsqueeze(1).expand(-1, k, -1, -1)


def residual_repr(J, ctx):
    """What the filters look at: joint trajectory MINUS constant velocity (removes the trivial speed dependence),
    rescaled so that a 1 m (lateral 0.35 m) deviation is ~0.2."""
    cv = cv_repr(ctx, J.shape[1]) if J.dim() == 4 else cv_repr(ctx)
    return (J - cv) * 10.0


def target_repr(y, ve):
    """targets (B, 4, F) = [ego accel, lead x, nb x, nb y] -> normalised joint trajectory (B, 4, F)."""
    return joint_repr(y[:, 0], y[:, 1], y[:, 2], y[:, 3], ve)


# ===================================================================================================== predictor
class JointPredictor(nn.Module):
    """History -> K joint (ego plan, lead, neighbour) futures + mode logits."""

    def __init__(self, width: int = 256, k: int = K):
        super().__init__()
        self.k = k
        self.trunk = mlp(FEAT, width, width, depth=3)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(width, k * 4 * F))
        self.logit = nn.Sequential(nn.GELU(), nn.Linear(width, k))

    def forward(self, feat, ctx):
        """feat (B, 141); ctx (B, 7) = current [xe, ve, xl, vl, xn, vn, yn] (metres, m/s).

        Returns acc (B, K, F) m/s^2, lead_x / nb_x (B, K, F) metres relative to the ego now, nb_y (B, K, F), logits (B, K).
        """
        b = feat.shape[0]
        z = self.trunk(feat)                                               # (B, W)
        r = self.head(z).view(b, self.k, 4, F)
        acc = 5.5 * torch.tanh(r[:, :, 0]) - 2.5                           # in [-8, 3]
        t = TIME.view(1, 1, F)
        lead_cv = (ctx[:, 2] - ctx[:, 0]).view(b, 1, 1) + ctx[:, 3].view(b, 1, 1) * t
        nb_cv = (ctx[:, 4] - ctx[:, 0]).view(b, 1, 1) + ctx[:, 5].view(b, 1, 1) * t
        lead_x = lead_cv + 10.0 * r[:, :, 1]                               # residual on constant velocity
        nb_x = nb_cv + 10.0 * r[:, :, 2]
        nb_y = (ctx[:, 6].view(b, 1, 1) + LANE * r[:, :, 3]).clamp(-0.5, LANE + 0.5)
        return acc, lead_x, nb_x, nb_y, self.logit(z)

    def candidates(self, feat, ctx):
        acc, lx, nx, ny, lg = self(feat, ctx)
        J = joint_repr(acc, lx, nx, ny, ctx[:, 1:2].expand(-1, self.k))    # (B, K, 4, F)
        return acc, J, lg


def predictor_loss(model, feat, ctx, y):
    """Winner-takes-all on the joint error + cross-entropy on the winning mode + ego-accel term."""
    acc, J, lg = model.candidates(feat, ctx)
    Jt = target_repr(y, ctx[:, 1]).unsqueeze(1)                            # (B, 1, 4, F)
    w = torch.tensor([2.0, 1.0, 1.0, 1.0]).view(1, 1, 4, 1)
    err = (F_.smooth_l1_loss(J, Jt.expand_as(J), reduction="none", beta=0.02) * w).mean((-1, -2))   # (B, K)
    best = err.argmin(1)
    i = torch.arange(len(best))
    l_reg = err[i, best].mean()
    l_acc = ((acc[i, best] - y[:, 0]) ** 2).mean() / 25.0
    l_cls = F_.cross_entropy(lg, best)
    return l_reg + l_acc + 0.1 * l_cls, dict(reg=l_reg.item(), acc=l_acc.item(), cls=l_cls.item())


# ===================================================================================================== filters
class ContrastScorer(nn.Module):
    """Scene / joint-candidate embeddings trained with symmetric InfoNCE."""

    def __init__(self, width: int = 256, dim: int = 64, temp: float = 0.1):
        super().__init__()
        self.f = mlp(FEAT, width, dim)
        self.g = mlp(4 * F, width, dim)
        self.temp = temp

    def scene(self, feat):
        return F_.normalize(self.f(feat), dim=-1)

    def cand(self, J):
        return F_.normalize(self.g(J.flatten(-2)), dim=-1)

    def loss(self, feat, R):
        """R: residual joint futures (B, 4, F) of the true futures."""
        zs, zc = self.scene(feat), self.cand(R)                            # (B, D) each
        logits = zs @ zc.T / self.temp                                     # (B, B): positives on the diagonal
        lab = torch.arange(len(zs))
        return 0.5 * (F_.cross_entropy(logits, lab) + F_.cross_entropy(logits.T, lab))

    def score(self, feat, R):
        """feat (B, 141), R residual candidates (B, K, 4, F) -> cosine similarity (B, K)."""
        return (self.scene(feat).unsqueeze(1) * self.cand(R)).sum(-1)


class AnchorAE(nn.Module):
    """Bottleneck auto-encoder of joint futures, fitted on REAL futures only."""

    def __init__(self, width: int = 128, code: int = 16):
        super().__init__()
        self.enc = mlp(4 * F, width, code, depth=1)
        self.dec = mlp(code, width, 4 * F, depth=1)

    def forward(self, J):
        x = J.flatten(-2)
        return self.dec(self.enc(x)).view_as(J)

    def score(self, J):
        """(..., 4, F) -> reconstruction MSE (...)."""
        return ((self(J) - J) ** 2).mean((-1, -2))


# ===================================================================================================== planner
CONTINGENCY_ACC = -6.0


class GatedPlanner(nn.Module):
    """Joint predictor + candidate filter + contingency.

    mode: 'none' (top-1 mode), 'contrast', 'recon' or 'both' (filter by the named scores).
    """

    def __init__(self, pred: JointPredictor, contrast: ContrastScorer | None = None, ae: AnchorAE | None = None,
                 tau_c: float = -1.0, tau_r: float = 1e9, mode: str = "none"):
        super().__init__()
        self.pred, self.contrast, self.ae, self.mode = pred.eval(), contrast, ae, mode
        self.tau_c, self.tau_r = tau_c, tau_r

    @torch.no_grad()
    def forward(self, feat, ctx):
        acc, J, lg = self.pred.candidates(feat, ctx)                       # (B, K, F), (B, K, 4, F), (B, K)
        b, k = lg.shape
        R = residual_repr(J, ctx)
        sc = self.contrast.score(feat, R) if self.contrast is not None else torch.ones(b, k)
        sr = self.ae.score(R) if self.ae is not None else torch.zeros(b, k)
        ok = torch.ones(b, k, dtype=torch.bool)
        if self.mode in ("contrast", "both"):
            ok &= sc >= self.tau_c
        if self.mode in ("recon", "both"):
            ok &= sr <= self.tau_r
        order = lg.argsort(1, descending=True)                             # most likely first
        ok_sorted = ok.gather(1, order)
        first = ok_sorted.float().argmax(1)                                # first passing candidate in that order
        any_ok = ok_sorted.any(1)
        pick = order[torch.arange(b), first]
        plan = acc[torch.arange(b), pick].clone()
        plan[~any_ok] = CONTINGENCY_ACC
        return plan, dict(pick=pick, contingency=~any_ok, sc=sc, sr=sr, ok=ok, acc=acc, J=J, prob=lg.softmax(1))
