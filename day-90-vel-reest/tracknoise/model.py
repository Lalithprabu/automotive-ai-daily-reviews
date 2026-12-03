"""PyTorch core: MTR-lite multimodal motion forecaster + Waymo-style metrics.

The paper studies Motion Transformer (MTR, Shi et al. 2022) on the Waymo Open Motion Dataset; it introduces no new
network. Its contribution is the corruption model and the diagnosis that the velocity (and derived acceleration)
INPUT channels, re-estimated from jittered tracked positions, are what breaks a clean-trained forecaster.
"MTR-lite" below keeps MTR's structure at toy scale:

    agent histories (B, N, Th, 25) --PointNet--> agent tokens (B, N, d)
    lane polylines  (B, P, M, 4)   --PointNet--> map tokens   (B, P, d)
    [agents | map] + positional MLP(xy) --Transformer encoder (global attention)--> context (B, N+P, d)
    K intention queries = MLP(k-means endpoint anchor of the target's class) + target token   (B, K, d)
    --Transformer decoder (self-attn over modes, cross-attn to context)--> (B, K, d)
    heads: trajectory (B, K, Tf, 2) in the target frame, mode logits (B, K)
Training as in MTR: the query whose anchor is nearest the GT endpoint is the positive one (smooth-L1 on its
trajectory + cross-entropy on the mode logits).

Shapes: B batch, N agents (14), Th history frames (11), P map polylines (32), M points (5, 2 m apart), K modes (6),
        Tf future steps (80 @ 10 Hz = 8 s), d model width (64).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(*dims, last_act=False, norm=True):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers += ([nn.LayerNorm(dims[i + 1])] if norm else []) + [nn.ReLU()]
    return nn.Sequential(*layers)


class PointNetPolyline(nn.Module):
    """MTR's polyline encoder: per-point MLP, masked max-pool, concat the pooled vector back, MLP, masked max-pool.
    x (B, P, M, C), mask (B, P, M) -> (B, P, d); fully-masked polylines -> zeros."""

    def __init__(self, c_in, d):
        super().__init__()
        self.pre = mlp(c_in, d, d, last_act=True, norm=False)        # no LayerNorm per point: ~2x faster on CPU
        self.mid = mlp(2 * d, d, d, last_act=True, norm=False)
        self.out = mlp(d, d)

    @staticmethod
    def pool(h, mask):
        return h.masked_fill(~mask[..., None], -1e4).max(dim=2).values

    def forward(self, x, mask):
        h = self.pre(x)                                                       # (B, P, M, d)
        g = self.pool(h, mask)                                                # (B, P, d)
        h = self.mid(torch.cat([h, g[:, :, None].expand_as(h)], -1))          # (B, P, M, d)
        out = self.out(self.pool(h, mask))                                    # (B, P, d)
        return out * mask.any(-1, keepdim=True)


class MTRLite(nn.Module):
    def __init__(self, d_agent=25, d_map=4, d=64, heads=4, enc_layers=2, dec_layers=2, K=6, Tf=80, anchors=None):
        super().__init__()
        self.K, self.Tf = K, Tf
        self.agent_enc = PointNetPolyline(d_agent, d)
        self.map_enc = PointNetPolyline(d_map, d)
        self.pos = mlp(2, d, d)
        self.kind = nn.Embedding(2, d)                                        # token kind: agent / map
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        # intention anchors: (2 classes, K, 2) endpoints in metres (k-means on training GT, set by train.py)
        self.register_buffer("anchors", torch.zeros(2, K, 2) if anchors is None else torch.as_tensor(anchors).float())
        self.query = mlp(2, d, d)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(dec, dec_layers)
        self.traj_head = mlp(d, 2 * d, Tf * 2)
        self.score_head = mlp(d, d, 1)

    def forward(self, b):
        B = b["agent"].shape[0]
        a_tok = self.agent_enc(b["agent"], b["agent_mask"])                   # (B, N, d)
        m_tok = self.map_enc(b["map"], b["map_mask"])                         # (B, P, d)
        a_valid = b["agent_mask"].any(-1)                                     # (B, N)
        m_valid = b["map_mask"].any(-1)                                       # (B, P)
        tok = torch.cat([a_tok + self.kind.weight[0], m_tok + self.kind.weight[1]], 1)
        pos = torch.cat([b["agent_pos"], b["map_pos"]], 1) / 30.0            # (B, N+P, 2) metres / 30
        tok = tok + self.pos(pos)
        pad = ~torch.cat([a_valid, m_valid], 1)                               # True = ignore
        ctx = self.encoder(tok, src_key_padding_mask=pad)                     # (B, N+P, d)
        tgt_tok = ctx[torch.arange(B), b["target"]]                           # (B, d) the target's own token
        anc = self.anchors[b["target_type"]]                                  # (B, K, 2)
        q = self.query(anc / 30.0) + tgt_tok[:, None]                         # (B, K, d)
        h = self.decoder(q, ctx, memory_key_padding_mask=pad)                 # (B, K, d)
        traj = self.traj_head(h).view(B, self.K, self.Tf, 2) * 10.0           # (B, K, Tf, 2) metres, target frame
        traj = traj + anc[:, :, None] * torch.linspace(0, 1, self.Tf, device=traj.device)[None, None, :, None]
        return traj, self.score_head(h).squeeze(-1)                           # (B, K, Tf, 2), (B, K)

    def loss(self, traj, logits, b):
        B = traj.shape[0]
        anc = self.anchors[b["target_type"]]                                  # (B, K, 2)
        pos_k = (anc - b["gt"][:, None, -1]).norm(dim=-1).argmin(-1)          # positive query (nearest anchor)
        reg = F.smooth_l1_loss(traj[torch.arange(B), pos_k], b["gt"], reduction="none").sum(-1).mean()
        cls = F.cross_entropy(logits, pos_k)
        return reg + cls, dict(reg=reg.item(), cls=cls.item())


# ------------------------------------------------------------------------------------------- metrics
# Waymo motion thresholds (lateral, longitudinal) in metres at 3 / 5 / 8 s, scaled by initial speed:
# scale = 0.5 below 1.4 m/s, 1.0 above 11 m/s, linear in between.
WAYMO_T = {30: (1.0, 2.0), 50: (1.8, 3.6), 80: (3.0, 6.0)}


def speed_scale(v):
    return np.clip(0.5 + 0.5 * (v - 1.4) / (11 - 1.4), 0.5, 1.0)


def match_matrix(traj, gt, gt_heading, speed0, step):
    """(B, K) bool: mode k within the lateral/longitudinal threshold of the GT at step `step` (frames)."""
    lat_t, lon_t = WAYMO_T[step]
    sc = speed_scale(speed0)[:, None]
    d = traj[:, :, step - 1] - gt[:, None, step - 1]                          # (B, K, 2)
    h = gt_heading[:, step - 1][:, None]
    lon = d[..., 0] * np.cos(h) + d[..., 1] * np.sin(h)
    lat = -d[..., 0] * np.sin(h) + d[..., 1] * np.cos(h)
    return (np.abs(lat) < lat_t * sc) & (np.abs(lon) < lon_t * sc)


def average_precision(conf, tp, n_pos):
    order = np.argsort(-conf, kind="stable")
    tp = tp[order].astype(np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    prec, rec = ctp / np.maximum(ctp + cfp, 1e-9), ctp / max(n_pos, 1)
    # interpolated AP (precision envelope), like the Waymo evaluator
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    rec = np.r_[0, rec]
    return float(np.sum((rec[1:] - rec[:-1]) * prec))


def motion_metrics(traj, scores, gt, gt_heading, speed0, types):
    """traj (B, K, Tf, 2), scores (B, K) softmax, gt (B, Tf, 2), all NumPy. Returns minADE, minFDE, MissRate (8 s)
    and 'mAP-lite': Waymo-style AP at 3/5/8 s, averaged over steps and classes, where per agent only the
    highest-confidence matching mode counts as a true positive (others are false positives). Simplification:
    no trajectory-type buckets (Waymo averages over 8 motion-shape buckets)."""
    err = np.linalg.norm(traj - gt[:, None], axis=-1)                         # (B, K, Tf)
    ade, fde = err.mean(-1).min(-1), err[..., -1].min(-1)
    out = dict(minADE=float(ade.mean()), minFDE=float(fde.mean()))
    miss8 = ~match_matrix(traj, gt, gt_heading, speed0, 80).any(-1)
    out["MissRate"] = float(miss8.mean())
    aps = []
    for c in np.unique(types):
        sel = types == c
        for step in WAYMO_T:
            m = match_matrix(traj[sel], gt[sel], gt_heading[sel], speed0[sel], step)
            sc = scores[sel]
            masked = np.where(m, sc, -1)
            best = masked.argmax(-1)
            tp = np.zeros_like(m)
            hit = m.any(-1)
            tp[np.arange(len(m))[hit], best[hit]] = True
            aps.append(average_precision(sc.ravel(), tp.ravel(), n_pos=int(sel.sum())))
    out["mAP"] = float(np.mean(aps))
    out["per_agent_ade"] = ade
    return out


def kmeans_anchors(endpoints, types, K=6, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros((2, K, 2), np.float32)
    for c in (0, 1):
        X = endpoints[types == c]
        Cc = X[rng.choice(len(X), K, replace=False)]
        for _ in range(iters):
            lab = ((X[:, None] - Cc[None]) ** 2).sum(-1).argmin(1)
            Cc = np.stack([X[lab == k].mean(0) if (lab == k).any() else Cc[k] for k in range(K)])
        out[c] = Cc
    return out
