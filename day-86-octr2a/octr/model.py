"""PyTorch core of an OCTR2A-style pipeline. Re-implementation from the ABSTRACT of arXiv 2611.24352
(Iacobelli, Teglia, Pro, Melis Tonti, Amerini, "OCTR2A: Real-Time RGB-to-BEV Trajectory Projection and Forecasting
at Urban Intersections").

What the abstract states, and where it lives here:
  (1) BEV trajectories are reconstructed and predicted ONLY from PAIRED OPPOSITE-CORNER RGB cameras
                                                         -> two view tokens per agent (sim.py: cameras at SW / NE)
  (2) per-view detection + cross-camera matching         -> sim.py: detect(), match()
  (3) a TRANSFORMER BEV PROJECTION                       -> class BEVProjector
  (4) a GRU FORECASTER                                   -> class GRUForecaster
  (5) cascade training, mainly with a SOFT MULTI-SCALE SPATIAL-OVERLAP loss
                                                         -> soft_overlap_loss(); train.py trains stage 1 then stage 2
Everything below the level of those sentences is my construction: the token layout (box + geometric IPM point per
view), the 3-token encoder with a learned BEV query, the Gaussian-overlap form of the loss and its scales, the GRU
encoder-decoder layout and the absolute-position input.

Shapes (B agents/windows, V = 2 views, TOK = 10 features per view, T_OBS = T_FUT = 12):
    tokens  (B, V, TOK)  [u1, v1, u2, v2, log w, log h, ipm_x, ipm_y, present, occ]
    present (B, V) bool  (a missing view is masked out of attention)
    projector  -> BEV centre (B, 2) in metres
    forecaster (B, T_OBS, 2) BEV history + class -> (B, T_FUT, 2) future positions in metres
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from .sim import HALF_DEPTH, ROI, T_FUT, T_OBS, TOK, make_cameras

N_CLS = 4


# ===================================================================================== (5) soft multi-scale overlap
def soft_overlap_loss(pred, target, scales=(0.25, 0.5, 1.0, 2.0, 4.0)):
    """Soft multi-scale spatial-overlap loss between predicted and true BEV positions.

    Render both points as isotropic Gaussians of width s. The normalised overlap (Bhattacharyya coefficient) of two
    equal-width Gaussians whose centres are d apart is
        BC_s(d) = exp(-d^2 / (8 s^2))
    which is 1 for a perfect hit and decays smoothly to 0. Averaging over scales s gives:
        coarse scales (4 m)   -> non-zero gradient even when the projection is metres off
        fine scales (0.25 m)  -> a sharp optimum, i.e. sub-decimetre precision
        loss = 1 - mean_s BC_s(d)
    Unlike L2, the loss saturates for gross errors (a wrong cross-camera match, an occluded box), so one outlier
    cannot dominate the gradient. pred, target (..., 2) metres -> scalar."""
    d2 = (pred - target).pow(2).sum(-1, keepdim=True)                    # (..., 1)
    s = torch.as_tensor(scales, dtype=pred.dtype, device=pred.device)    # (S,)
    bc = torch.exp(-d2 / (8 * s * s))                                    # (..., S)
    return (1 - bc.mean(-1)).mean()


def point_loss(pred, target, kind):
    if kind == "overlap":
        return soft_overlap_loss(pred, target)
    if kind == "l2":
        return (pred - target).pow(2).sum(-1).mean()
    if kind == "l1":
        return (pred - target).abs().sum(-1).mean()
    raise ValueError(kind)


# ===================================================================================== (3) transformer BEV projection
class BEVProjector(nn.Module):
    """Maps the (up to) two matched 2-D detections of one agent to its BEV centre.

    sequence = [BEV query, view-A token, view-B token]            (B, 3, d)
      view token = Linear(TOK features) + camera embedding + detected-class embedding
      BEV query  = a learned vector that attends to whichever views are present
    a pre-norm Transformer encoder mixes the three tokens; key_padding_mask removes missing views, so the same
    network handles "both cameras", "camera A only" and "camera B only". The head regresses a residual on top of the
    mean of the available IPM ground points (geometry prior), in metres:
        p = mean_v(ipm_v) + head(query_out)
    The residual learns what IPM gets wrong: the bottom of a 2-D box is the object's nearest ground point, not its
    centre, and the two opposite-corner cameras err in opposite directions."""

    def __init__(self, d=128, heads=4, layers=3, views=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(TOK, d), nn.GELU(), nn.Linear(d, d))
        self.cam = nn.Embedding(views, d)
        self.cls = nn.Embedding(N_CLS, d)
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, tok, cls, views=None):
        """tok (B, V, TOK), cls (B,) detected class, views: optional (B, V) bool to drop views (ablation).
        -> (B, 2) metres."""
        B, V, _ = tok.shape
        present = tok[..., 8] > 0.5                                          # (B, V)
        if views is not None:
            present = present & views
        x = self.inp(tok) + self.cam.weight[None, :V] + self.cls(cls)[:, None]   # (B, V, d)
        x = torch.cat([self.query.expand(B, -1, -1), x], 1)                 # (B, 1 + V, d)
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tok.device), ~present], 1)
        z = self.enc(x, src_key_padding_mask=mask)[:, 0]                    # (B, d) the BEV query
        pw = present.float()
        prior = (tok[..., 6:8] * pw[..., None]).sum(1) / pw.sum(1, keepdim=True).clamp(min=1) * ROI   # (B, 2) m
        return prior + self.head(z) * 2.0                                   # residual, O(metres)


def ipm_fusion(tok, cls=None):
    """Geometric baseline ('old way'): average of the available per-view IPM ground points. (B, V, TOK) -> (B, 2).
    With cls (B,) given, each view's point is first pushed away from its camera by the class's typical half-depth
    (size-compensated IPM, the stronger baseline; see sim.ground_point)."""
    pw = (tok[..., 8] > 0.5).float()
    g = tok[..., 6:8] * ROI                                                  # (B, V, 2)
    if cls is not None:
        cam = torch.tensor(np.stack([c.pos[:2] for c in make_cameras()]), dtype=g.dtype)   # (V, 2)
        r = g - cam[None]
        hd = torch.as_tensor(HALF_DEPTH, dtype=g.dtype)[cls][:, None, None]
        g = g + hd * r / r.norm(dim=-1, keepdim=True).clamp(min=1e-3)
    return (g * pw[..., None]).sum(1) / pw.sum(1, keepdim=True).clamp(min=1)


# ===================================================================================== (4) GRU forecaster
class GRUForecaster(nn.Module):
    """BEV history (B, T_OBS, 2) + class -> future (B, T_FUT, 2).

    Per step input: [position / ROI, displacement / (1 m), class embedding]. Absolute position is a legitimate cue
    for a ROADSIDE unit: the camera never moves, so position encodes lane, turn pocket and crosswalk (the map is
    implicit). A 2-layer GRU encodes the history; an MLP decodes all future offsets at once relative to the last
    observed point:   y_hat_t = p_T + sum_{k<=t} delta_k."""

    def __init__(self, hidden=128, layers=2, emb=16):
        super().__init__()
        self.cls = nn.Embedding(N_CLS, emb)
        self.gru = nn.GRU(4 + emb, hidden, layers, batch_first=True)
        self.dec = nn.Sequential(nn.Linear(hidden + 4, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(),
                                 nn.Linear(256, 2 * T_FUT))

    def forward(self, hist, cls):
        B, T, _ = hist.shape
        d = torch.diff(hist, dim=1, prepend=hist[:, :1])                    # (B, T, 2) per-frame displacement
        x = torch.cat([hist / ROI, d, self.cls(cls)[:, None].expand(-1, T, -1)], -1)   # (B, T, 4 + emb)
        h, _ = self.gru(x)                                                   # (B, T, H)
        v = (hist[:, -1] - hist[:, -4]) / 3                                  # recent mean displacement
        out = self.dec(torch.cat([h[:, -1], hist[:, -1] / ROI, v], -1))      # (B, 2 T_FUT)
        return hist[:, -1:] + torch.cumsum(out.view(B, T_FUT, 2), 1)


def constant_velocity(hist, n=4):
    """Kinematic baseline: least-squares velocity over the last n points, extrapolated. (B, T, 2) -> (B, T_FUT, 2)."""
    p = hist[:, -n:]
    t = torch.arange(n, dtype=hist.dtype, device=hist.device)
    t = t - t.mean()
    v = ((p - p.mean(1, keepdim=True)) * t[None, :, None]).sum(1) / (t * t).sum()   # per frame
    k = torch.arange(1, T_FUT + 1, dtype=hist.dtype, device=hist.device)
    return hist[:, -1:] + v[:, None] * k[None, :, None]


# ===================================================================================== full pipeline
class OCTR2A(nn.Module):
    """tokens of every agent over the observed window -> projected BEV track -> forecast.
    tok (B, T_OBS, V, TOK), cls (B, T_OBS) -> track (B, T_OBS, 2), future (B, T_FUT, 2)."""

    def __init__(self, projector: BEVProjector, forecaster: GRUForecaster):
        super().__init__()
        self.projector, self.forecaster = projector, forecaster

    def forward(self, tok, cls):
        B, T, V, D = tok.shape
        track = self.projector(tok.reshape(B * T, V, D), cls.reshape(B * T)).view(B, T, 2)
        agent_cls = torch.mode(cls, 1).values                                # majority vote over the window
        return track, self.forecaster(track, agent_cls)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    P, G = BEVProjector(), GRUForecaster()
    tok = torch.randn(5, T_OBS, 2, TOK)
    tok[..., 8] = 1.0
    tok[0, :, 1, 8] = 0.0                                                    # agent 0 seen by camera A only
    tr, fu = OCTR2A(P, G)(tok, torch.zeros(5, T_OBS, dtype=torch.long))
    print(tuple(tr.shape), tuple(fu.shape), "projector", f"{n_params(P):,}", "forecaster", f"{n_params(G):,}")
    print("overlap loss d=0, 1, 10 m:", [round(float(soft_overlap_loss(torch.tensor([[d, 0.0]]), torch.zeros(1, 2))), 3)
                                         for d in (0.0, 1.0, 10.0)])
