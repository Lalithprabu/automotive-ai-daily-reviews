"""PyTorch core of a toy BATPriors: behaviour-aware, scene-conditioned trajectory priors for end-to-end planning
(Gui, Yang, Lian, Wang, Deng, Cai, Zhang, Tang, Li, Li; arXiv 2612.13257, rebuilt from the abstract only).

Paper (abstract): one expert trajectory per scene makes multimodal planning ill-posed (regression averages modes,
winner-takes-all needs reliable mode assignment, fixed anchors do not adapt to the scene). BATPriors uses learnable
BEHAVIOUR QUERIES (lateral x longitudinal manoeuvre combinations) that attend to hidden states from MULTIPLE LAYERS
of a vision-language model; a decoder turns them into scene-conditioned trajectory PRIORS per behaviour; several
candidates per behaviour are REFINED with local BEV features sampled in VEHICLE-GEOMETRY-AWARE regions at the
future poses. NAVSIM v1 PDMS 92.7, NAVSIM v2 EPDMS 89.3.

Toy mapping (sizes, the stand-in for the VLM, the losses and the selection rule are mine):

    raster (B, 4, 36, 128)  BEV: drivable, lane lines, agents now, agents 0.5 s ago (0.5 m / px)
    ego    (B, 1)           speed / 10
    SceneEncoder            conv stem -> F1 (B, 32, 18, 64) local map at 1 m / cell (used by the refiner)
                            -> tokens (B, 72, 64) + ego token -> 4 transformer layers. Returns ALL layer outputs.
                            (A 4-layer scene transformer stands in for the paper's VLM: no language here.)
    BehaviourDecoder        9 learnable queries (left/keep/right x accel/cruise/decel), 2 decoder layers:
                            self-attention among behaviours + cross-attention to the concatenated hidden states of
                            all 4 encoder layers (+ layer embeddings)                     -> (B, 9, 64)
    PriorHead               per behaviour: logit p(behaviour) and K = 4 candidate trajectories + scores
                            traj = constant-speed base (v0 * t, 0) + [15, 3] * MLP(...)   -> (B, 9, 4, 6, 2)
    GeometryRefiner         per candidate pose (x, y, heading) sample F1 at P = 6 points of the ego footprint
                            (centre, front bumper, 4 corners) with grid_sample -> MLP with the behaviour feature
                            -> residual (6, 2) + refined candidate score
    selection               argmax over (b, k) of log p(b) + log softmax_36(score)[b, k]

Training (one demonstration per scene, behaviour label b* read off the demonstration):
    CE(behaviour logits, b*) + min_k L1(prior[b*, k], demo) + min_k L1(refined[b*, k], demo)
    + CE over ALL 36 candidate scores with target (b*, k*)
Only the demonstrated behaviour's candidates are regressed; the other 8 queries learn from scenes where THEY were
demonstrated. That is how one-trajectory-per-scene data still trains 9 scene-conditioned priors.

Baselines in the same file: Regressor (single trajectory, L1), WTA (36 free queries, winner-takes-all) and
AnchorPlanner (36 fixed k-means anchors + offsets, nearest-anchor classification).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .scenes import EGO_L, EGO_W, T, T_WP, XMAX, XMIN, YMAX, YMIN

NB, K = 9, 4                                          # behaviours, candidates per behaviour
SCALE = torch.tensor([15.0, 3.0])                     # output scaling (m) for x, y residuals


def kin_base(ego: torch.Tensor) -> torch.Tensor:
    """Constant-speed straight prior (B, T, 2): x = v0 * t. Shared by every variant except the anchor planner."""
    t = torch.as_tensor(T_WP, dtype=ego.dtype, device=ego.device)
    x = (ego[:, :1] * 10.0) * t[None]                 # (B, T)
    return torch.stack([x, torch.zeros_like(x)], -1)


# ================================================================================================== encoder
class SceneEncoder(nn.Module):
    def __init__(self, d: int = 64, n_layers: int = 4):
        super().__init__()
        self.stem1 = nn.Sequential(nn.Conv2d(4, 16, 3, stride=2, padding=1), nn.GELU(),
                                   nn.Conv2d(16, 32, 3, padding=1), nn.GELU())                   # (B, 32, 18, 64)
        self.stem2 = nn.Sequential(nn.Conv2d(32, d, 3, stride=2, padding=1), nn.GELU(),
                                   nn.AvgPool2d((1, 4)), nn.Conv2d(d, d, 1))                    # (B, d, 9, 8)
        self.pos = nn.Parameter(torch.randn(1, 9 * 8 + 1, d) * 0.02)
        self.ego = nn.Linear(1, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, raster, ego):
        f1 = self.stem1(raster)                                          # (B, 32, 18, 64) local map, 1 m / cell
        tok = self.stem2(f1).flatten(2).transpose(1, 2)                  # (B, 72, d), 2 m x 8 m per token
        h = torch.cat([self.ego(ego)[:, None], tok], 1) + self.pos       # (B, 73, d), token 0 = ego
        hs = []
        for lyr in self.layers:
            h = lyr(h)
            hs.append(self.norm(h))                                      # hidden states of EVERY layer
        return f1, hs


class QueryDecoder(nn.Module):
    """n learnable queries -> 2 decoder layers over the memory built from the chosen encoder layers."""

    def __init__(self, n_queries: int, d: int = 64, layers=(0, 1, 2, 3), n_dec: int = 2):
        super().__init__()
        self.use = tuple(layers)
        self.q = nn.Parameter(torch.randn(1, n_queries, d) * 0.1)
        self.layer_emb = nn.Parameter(torch.zeros(len(self.use), 1, d))
        self.dec = nn.ModuleList([nn.TransformerDecoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True)
                                  for _ in range(n_dec)])

    def forward(self, hs, q_extra=None):
        mem = torch.cat([hs[l] + self.layer_emb[i] for i, l in enumerate(self.use)], 1)   # (B, n_layers*73, d)
        q = self.q.expand(mem.shape[0], -1, -1)
        if q_extra is not None:
            q = q + q_extra
        for lyr in self.dec:
            q = lyr(q, mem)                                              # self-attn + cross-attn + FFN
        return q                                                         # (B, n_queries, d)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


# ================================================================================================== refiner
def footprint_points(traj: torch.Tensor, geometry: bool = True) -> torch.Tensor:
    """traj (..., T, 2) -> sample points (..., T, P, 2) of the ego footprint at every future pose.

    Heading from finite differences of the plan (origin prepended). geometry=True: centre, front bumper and the 4
    corners of the 4.6 x 1.9 m box (P = 6). geometry=False: centre only (P = 1), the ablation.
    """
    prev = torch.cat([torch.zeros_like(traj[..., :1, :]), traj[..., :-1, :]], -2)
    d = traj - prev
    n = d.norm(dim=-1, keepdim=True)
    h = torch.where(n > 0.05, d / n.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=traj.device))  # (..., T, 2)
    p = torch.stack([-h[..., 1], h[..., 0]], -1)                         # left normal
    if not geometry:
        return traj.unsqueeze(-2)
    lon = torch.tensor([0.0, EGO_L / 2, EGO_L / 2, EGO_L / 2, -EGO_L / 2, -EGO_L / 2], device=traj.device)
    lat = torch.tensor([0.0, 0.0, EGO_W / 2, -EGO_W / 2, EGO_W / 2, -EGO_W / 2], device=traj.device)
    return traj.unsqueeze(-2) + lon[:, None] * h.unsqueeze(-2) + lat[:, None] * p.unsqueeze(-2)


class GeometryRefiner(nn.Module):
    def __init__(self, d: int = 64, c_map: int = 32, geometry: bool = True):
        super().__init__()
        self.geometry = geometry
        P = 6 if geometry else 1
        self.feat = nn.Linear(P * c_map, d)
        self.pose = nn.Linear(4, d)
        self.out = mlp(T * d + d, 128, T * 2 + 1)

    def forward(self, f1, traj, bfeat):
        """f1 (B, C, 18, 64); traj (B, N, T, 2) candidates (detached); bfeat (B, N, d) query feature per candidate.
        -> residual (B, N, T, 2), score logit (B, N)."""
        B, N = traj.shape[:2]
        pts = footprint_points(traj, self.geometry)                     # (B, N, T, P, 2)
        P = pts.shape[-2]
        u = 2 * (pts[..., 0] - XMIN) / (XMAX - XMIN) - 1                 # grid x <-> raster column <-> world x
        v = 2 * (pts[..., 1] - YMIN) / (YMAX - YMIN) - 1                 # grid y <-> raster row    <-> world y
        grid = torch.stack([u, v], -1).reshape(B, N, T * P, 2)
        s = F.grid_sample(f1, grid, align_corners=False)                 # (B, C, N, T*P), zeros off the map
        s = s.permute(0, 2, 3, 1).reshape(B, N, T, P * f1.shape[1])      # (B, N, T, P*C)
        tt = torch.as_tensor(T_WP, dtype=traj.dtype, device=traj.device).expand(B, N, T)[..., None] / 3.0
        hd = traj - torch.cat([torch.zeros_like(traj[..., :1, :]), traj[..., :-1, :]], -2)
        pose = torch.cat([traj / 30.0, torch.atan2(hd[..., 1:], hd[..., :1].clamp(min=1e-3))], -1)  # x, y, heading
        g = F.gelu(self.feat(s) + self.pose(torch.cat([pose, tt], -1)))  # (B, N, T, d)
        h = torch.cat([g.flatten(2), bfeat], -1)                         # (B, N, T*d + d) per-candidate feature
        o = self.out(h)                                                  # (B, N, T*2 + 1)
        self.last_hidden = h
        return o[..., :-1].reshape(B, N, T, 2) * SCALE.to(traj) * 0.2, o[..., -1]


# ================================================================================================== models
class BATPriors(nn.Module):
    def __init__(self, d: int = 64, refine: bool = True, geometry: bool = True, layers=(0, 1, 2, 3)):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(NB, d, layers)
        self.prior = mlp(d, 128, K * T * 2 + K + 1)                      # K trajectories, K scores, 1 behaviour logit
        self.refiner = GeometryRefiner(d, 32, geometry) if refine else None

    def forward(self, raster, ego):
        B = raster.shape[0]
        f1, hs = self.enc(raster, ego)
        q = self.dec(hs)                                                 # (B, 9, d) behaviour features
        o = self.prior(q)
        beh_logit = o[..., -1]                                           # (B, 9)
        cand_logit = o[..., K * T * 2:K * T * 2 + K]                     # (B, 9, K)
        prior = kin_base(ego)[:, None, None] + o[..., :K * T * 2].reshape(B, NB, K, T, 2) * SCALE.to(o)
        out = dict(beh_logit=beh_logit, prior=prior, prior_logit=cand_logit)
        if self.refiner is not None:
            res, s = self.refiner(f1, prior.reshape(B, NB * K, T, 2).detach(), q.repeat_interleave(K, 1))
            out["refined"] = prior + res.reshape(B, NB, K, T, 2)
            out["cand_hidden"] = self.refiner.last_hidden                # (B, 36, T*d + d), for the extension
            out["ref_logit"] = s.reshape(B, NB, K)
        final = out.get("refined", prior)
        logit = out.get("ref_logit", cand_logit)
        # candidate scores compete across ALL 36 candidates (so the refiner can veto a whole behaviour),
        # plus the behaviour prior
        joint = beh_logit.log_softmax(-1)[..., None] + logit.flatten(1).log_softmax(-1).reshape(B, NB, K)
        joint = joint - joint.flatten(1).logsumexp(-1)[:, None, None]  # renormalise over the 36 candidates
        out["cands"] = final.reshape(B, NB * K, T, 2)
        out["cand_logp"] = joint.reshape(B, NB * K)
        out["select"] = out["cands"][torch.arange(B), out["cand_logp"].argmax(-1)]
        return out


class Regressor(nn.Module):
    """Old way 1: one trajectory per scene, L1 to the demonstration (averages the modes)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(1, d)
        self.head = mlp(d, 128, T * 2)

    def forward(self, raster, ego):
        _, hs = self.enc(raster, ego)
        tr = kin_base(ego) + self.head(self.dec(hs)[:, 0]).reshape(-1, T, 2) * SCALE.to(raster)
        return dict(cands=tr[:, None], cand_logp=torch.zeros(tr.shape[0], 1), select=tr)


class WTA(nn.Module):
    """Old way 2: 36 free queries, winner-takes-all regression + classification of the winner."""

    def __init__(self, d: int = 64, n: int = NB * K):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(n, d)
        self.head = mlp(d, 128, T * 2 + 1)

    def forward(self, raster, ego):
        _, hs = self.enc(raster, ego)
        o = self.head(self.dec(hs))
        tr = kin_base(ego)[:, None] + o[..., :-1].reshape(o.shape[0], -1, T, 2) * SCALE.to(o)
        lp = o[..., -1].log_softmax(-1)
        return dict(cands=tr, cand_logp=lp, select=tr[torch.arange(tr.shape[0]), lp.argmax(-1)])


class AnchorPlanner(nn.Module):
    """Old way 3: 36 FIXED anchors (k-means of training demonstrations) + scene-conditioned offsets; the class
    target is the anchor nearest to the demonstration (VADv2 / DiffusionDrive-style vocabulary, much smaller)."""

    def __init__(self, anchors: np.ndarray, d: int = 64):
        super().__init__()
        self.register_buffer("anchors", torch.as_tensor(anchors, dtype=torch.float32))          # (36, T, 2)
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(len(anchors), d)
        self.anchor_emb = nn.Linear(T * 2, d)
        self.head = mlp(d, 128, T * 2 + 1)

    def forward(self, raster, ego):
        _, hs = self.enc(raster, ego)
        qa = self.anchor_emb(self.anchors.flatten(1) / 30.0)[None]                                 # (1, 36, d)
        o = self.head(self.dec(hs, qa))
        tr = self.anchors[None] + o[..., :-1].reshape(o.shape[0], -1, T, 2) * SCALE.to(o) * 0.3
        lp = o[..., -1].log_softmax(-1)
        return dict(cands=tr, cand_logp=lp, select=tr[torch.arange(tr.shape[0]), lp.argmax(-1)])


class PDMSScorer(nn.Module):
    """EXTENSION, not in the paper's abstract: predicts the toy PDM sub-scores (NC, DAC, TTC, comfort, EP) of
    each of the 36 refined candidates from the refiner's per-candidate feature (Hydra-MDP-style distillation of
    the rule-based score). Trained after BATPriors with the backbone frozen. Selection = argmax of
    sigmoid(nc) * sigmoid(dac) * (5 sigmoid(ttc) + 2 sigmoid(c) + 5 ep) / 12."""

    def __init__(self, d_in: int = T * 64 + 64):
        super().__init__()
        self.net = mlp(d_in, 128, 5)

    def forward(self, h):                                                # (B, 36, d_in) -> (B, 36, 5) logits
        return self.net(h)

    @staticmethod
    def expected_pdms(logits):
        p = torch.sigmoid(logits)
        return p[..., 0] * p[..., 1] * (5 * p[..., 2] + 2 * p[..., 3] + 5 * p[..., 4]) / 12


VARIANTS = {
    "regress": "Single-trajectory regression (L1)",
    "wta": "Winner-takes-all, 36 free modes",
    "anchors": "Fixed anchors (36 k-means) + offsets",
    "bat_noref": "BATPriors, priors only (no refinement)",
    "bat_centre": "BATPriors, refinement at pose centre only",
    "bat_last": "BATPriors, queries see last encoder layer only",
    "bat_full": "BATPriors (multi-layer queries + geometry-aware refinement)",
}


def build_model(variant: str, anchors: np.ndarray | None = None) -> nn.Module:
    return {"regress": lambda: Regressor(),
            "wta": lambda: WTA(),
            "anchors": lambda: AnchorPlanner(anchors),
            "bat_noref": lambda: BATPriors(refine=False),
            "bat_centre": lambda: BATPriors(geometry=False),
            "bat_last": lambda: BATPriors(layers=(3,)),
            "bat_full": lambda: BATPriors()}[variant]()


# ================================================================================================== losses
def l1(a, b):
    return (a - b).abs().sum(-1).mean(-1)                                # mean over T of |dx| + |dy|, (...)


def loss_fn(variant: str, out: dict, demo: torch.Tensor, label: torch.Tensor, anchor_idx=None):
    """demo (B, T, 2) metres; label (B,) behaviour index of the demonstration."""
    B = demo.shape[0]
    ar = torch.arange(B)
    if variant == "regress":
        return l1(out["select"], demo).mean()
    if variant == "wta":
        d = l1(out["cands"], demo[:, None])                               # (B, 36)
        k = d.argmin(-1)
        return d[ar, k].mean() + F.nll_loss(out["cand_logp"], k)
    if variant == "anchors":
        d = l1(out["cands"], demo[:, None])
        return d[ar, anchor_idx].mean() + F.nll_loss(out["cand_logp"], anchor_idx)
    # BATPriors: only the demonstrated behaviour's K candidates are regressed
    loss = F.cross_entropy(out["beh_logit"], label)
    dp = l1(out["prior"][ar, label], demo[:, None])                       # (B, K)
    kp = dp.argmin(-1)
    loss = loss + dp[ar, kp].mean()
    if "refined" in out:
        dr = l1(out["refined"][ar, label], demo[:, None])
        kr = dr.argmin(-1)
        loss = loss + dr[ar, kr].mean() + F.cross_entropy(out["ref_logit"].flatten(1), label * K + kr)
    else:
        loss = loss + F.cross_entropy(out["prior_logit"].flatten(1), label * K + kp)
    return loss


def kmeans_anchors(demos: np.ndarray, k: int = NB * K, iters: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = demos.reshape(len(demos), -1)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                C[j] = X[a == j].mean(0)
    return C.reshape(k, T, 2).astype(np.float32)


def nearest_anchor(anchors: np.ndarray, demos: np.ndarray) -> np.ndarray:
    return np.abs(demos[:, None] - anchors[None]).sum(-1).mean(-1).argmin(1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
