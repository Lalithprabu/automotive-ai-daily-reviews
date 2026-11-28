"""PyTorch core of an ObsBridge-style forecaster: observation-grounded historical bridging for ego-view pedestrian
trajectory prediction.  Re-implementation from the ABSTRACT of arXiv 2611.32447 (Wang, Liang, Wu, Chen, Shi, Li, Chen,
Tian, Guan, Yue, "ObsBridge: Observation-Grounded Conditioning for Ego Trajectory Prediction").

What the abstract states, and where it lives in this file:
  (1) a FROZEN ESTIMATOR recovers historical motion from agent-relative and ego-relative positions, image-plane
      locations and visibility states                                                   -> class HistoryEstimator
  (2) an AGENT-WISE CURRICULUM gradually replaces clean teacher histories with complete estimated histories before
      context encoding                                                                   -> curriculum_mix()
  (3) a RESIDUAL GEOMETRY ADAPTER fuses the encoded motion with the original observation evidence
                                                                                         -> class GeometryAdapter
  (4) SOCIAL ATTENTION aggregates the representations, which condition a FLOW-BASED trajectory generator
                                                                                         -> ObsBridgeNet, FlowHead
Everything below the level of those sentences (sizes, MLP motion encoder, rectified-flow path, 10 Euler steps,
gating form, curriculum schedule) is my construction.

Shapes (B scenes, N = 10 agent slots, T = 8 observed steps, H = 12 future steps, F = 7 observation features,
D = 64 model width, K = 20 samples):

    feats  (B, N, T, F)  raw detections in the t0 ego frame + per-step ego frame + image plane + visibility
    hist   (B, N, T, 2)  history the predictor is conditioned on (clean teacher OR estimated)
    anchor (B, N, 2)     = hist[:, :, -1]: everything is predicted relative to it
    motion encoder       MLP over [hist - anchor, diff(hist)]                        -> m   (B, N, D)
    geometry adapter     MLP over observation evidence (relative to anchor), gated   -> m + g * W o
    social attention     2 Transformer layers over agents (padding mask), + anchor embedding -> s (B, N, D)
    flow head            v_theta(x_t, t, [m, s]) on x = (future - anchor) / 3 m, flattened (H*2 = 24)
                         train: x_t = (1 - t) x0 + t x1, x0 ~ N(0, I), loss || v_theta - (x1 - x0) ||^2
                         sample: Euler-integrate dx/dt = v_theta from fresh noise, K draws -> K futures
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scene import N_FEAT, T_FUT, T_OBS

SCALE = 3.0                                     # metres per unit for the flow target


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def norm_feats(feats):
    """(.., T, 7) -> scaled features: positions / 10 m, u and 1/r as is, visibility flag."""
    s = feats.new_tensor([0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])
    return feats * s


# ============================================================================================= (1) estimator
class HistoryEstimator(nn.Module):
    """Bidirectional GRU over one agent's T detection steps -> recovered positions for ALL T steps.

    Invisible steps enter as zeros with vis = 0, so the GRU must interpolate gaps, extrapolate a lost tail and
    down-weight identity-switch outliers. Trained once with L1 against clean history, then FROZEN.
    Output = mean of visible detections (a crude anchor) + learned correction, which keeps it well conditioned.
    """

    def __init__(self, h=96):
        super().__init__()
        self.gru = nn.GRU(N_FEAT, h, num_layers=2, batch_first=True, bidirectional=True)
        self.out = mlp(2 * h, h, 2)

    def forward(self, feats):                    # (B, N, T, F) -> (B, N, T, 2)
        B, N, T, _ = feats.shape
        x = norm_feats(feats).reshape(B * N, T, -1)
        vis = feats[..., 6:7].reshape(B * N, T, 1)
        base = (feats[..., :2].reshape(B * N, T, 2) * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp(min=1)
        h, _ = self.gru(x)
        return (base + self.out(h) * 3.0).reshape(B, N, T, 2)


# ============================================================================================= (2) curriculum
def curriculum_p(step, total, start=0.1, end=0.6):
    """Probability that an agent gets its ESTIMATED history (instead of the clean teacher) at this step."""
    return float(min(max((step / total - start) / (end - start), 0.0), 1.0))


def curriculum_mix(clean, est, p):
    """Agent-wise replacement: each agent independently takes est with prob p.  (B, N, T, 2) x2 -> (B, N, T, 2)"""
    pick = (torch.rand(clean.shape[:2], device=clean.device) < p).float()[..., None, None]
    return pick * est + (1 - pick) * clean


# ============================================================================================= (3) adapter
class GeometryAdapter(nn.Module):
    """Residual geometry adapter: m <- m + sigmoid(W_g [m, o]) * W_o o,  o = MLP(observation evidence).

    The evidence is the RAW detection sequence (not the estimate) re-centred on the anchor, plus the per-step ego-frame
    position, image-plane bearing, inverse depth and visibility. W_o is zero-initialised, so training starts from the
    plain motion encoding and the adapter only adds what the raw evidence explains beyond the recovered history
    (e.g. "this tail was never seen", "this step jumped = probably an ID switch").
    """

    def __init__(self, d):
        super().__init__()
        self.enc = mlp(T_OBS * N_FEAT, 2 * d, d)
        self.gate = nn.Linear(2 * d, d)
        self.proj = nn.Linear(d, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, m, feats, anchor):         # m (B, N, D), feats (B, N, T, F), anchor (B, N, 2)
        vis = feats[..., 6:7]
        f = feats.clone()
        f[..., :2] = (feats[..., :2] - anchor[:, :, None]) * vis                   # evidence relative to the anchor
        o = self.enc(norm_feats(f).flatten(2))                                     # (B, N, D)
        g = torch.sigmoid(self.gate(torch.cat([m, o], -1)))
        return m + g * self.proj(o)


# ============================================================================================= (4) social + flow
class FlowHead(nn.Module):
    """Velocity field v_theta(x_t, t | c) for rectified flow matching over the flattened future (H*2)."""

    def __init__(self, c, w=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(T_FUT * 2 + 32 + c, w), nn.GELU(), nn.Linear(w, w), nn.GELU(),
                                 nn.Linear(w, w), nn.GELU(), nn.Linear(w, T_FUT * 2))

    @staticmethod
    def t_emb(t):                                # (M,) -> (M, 32) sinusoidal
        f = torch.exp(torch.arange(16, device=t.device) * (-math.log(1000.0) / 15))
        a = t[:, None] * 1000.0 * f[None]
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, x, t, c):                  # x (M, 24), t (M,), c (M, C) -> (M, 24)
        return self.net(torch.cat([x, self.t_emb(t), c], -1))


class ObsBridgeNet(nn.Module):
    """adapter=False gives the plain flow forecaster (motion encoder + social attention + flow head)."""

    def __init__(self, d=64, adapter=True):
        super().__init__()
        self.motion = mlp(T_OBS * 4, 128, d)
        self.adapter = GeometryAdapter(d) if adapter else None
        self.pos = mlp(2, 32, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True, norm_first=True)
        self.social = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.flow = FlowHead(2 * d)

    def context(self, hist, feats, mask):
        anchor = hist[:, :, -1]                                                    # (B, N, 2)
        rel = hist - anchor[:, :, None]                                            # (B, N, T, 2)
        vel = torch.diff(hist, dim=2, prepend=hist[:, :, :1])                      # (B, N, T, 2)
        m = self.motion(torch.cat([rel / SCALE, vel], -1).flatten(2))              # (B, N, D)
        if self.adapter is not None:
            m = self.adapter(m, feats, anchor)
        tok = m + self.pos(anchor / 10.0)
        pad = ~mask
        pad = pad & ~(pad.all(1, keepdim=True))                                    # never mask a whole scene
        s = self.social(tok, src_key_padding_mask=pad)                             # (B, N, D)
        return torch.cat([m, s], -1), anchor                                       # (B, N, 2D)

    def loss(self, hist, feats, fut, mask):
        c, anchor = self.context(hist, feats, mask)
        x1 = ((fut - anchor[:, :, None]) / SCALE).flatten(2)[mask]                 # (M, 24)
        c = c[mask]
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), device=x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        return F.mse_loss(self.flow(xt, t, c), x1 - x0)

    @torch.no_grad()
    def sample(self, hist, feats, mask, k=20, steps=10, gen=None):
        """-> (B, N, K, H, 2) futures in the t0 ego frame."""
        c, anchor = self.context(hist, feats, mask)
        B, N, C = c.shape
        cc = c[:, :, None].expand(B, N, k, C).reshape(-1, C)
        x = torch.randn(len(cc), T_FUT * 2, generator=gen, device=c.device)
        for i in range(steps):
            t = torch.full((len(cc),), i / steps, device=c.device)
            x = x + self.flow(x, t, cc) / steps
        return x.reshape(B, N, k, T_FUT, 2) * SCALE + anchor[:, :, None, None]


def min_ade_fde(pred, fut, mask):
    """pred (B, N, K, H, 2), fut (B, N, H, 2), mask (B, N) -> per-agent minADE, minFDE (M,) each."""
    d = torch.linalg.norm(pred - fut[:, :, None], dim=-1)                          # (B, N, K, H)
    ade, fde = d.mean(-1).min(-1).values, d[..., -1].min(-1).values
    return ade[mask], fde[mask]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    B, N = 2, 10
    feats, hist = torch.randn(B, N, T_OBS, N_FEAT), torch.randn(B, N, T_OBS, 2)
    fut, mask = torch.randn(B, N, T_FUT, 2), torch.rand(B, N) > 0.3
    est = HistoryEstimator()
    print("estimator", n_params(est), tuple(est(feats).shape))
    for a in (False, True):
        m = ObsBridgeNet(adapter=a)
        print("adapter", a, f"{n_params(m):,}", m.loss(hist, feats, fut, mask).item(), tuple(m.sample(hist, feats, mask).shape))
