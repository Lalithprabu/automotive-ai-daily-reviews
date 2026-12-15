"""PyTorch core of a toy "scene-level conformal guarantees for BEV object detection with per-axis uncertainty scales".

Paper (Saleem, Hyeon; arXiv 2612.12332, abstract only):
    * planners use predicted BEV boxes; an UNDER-estimated box can cause an unsafe manoeuvre, so we want statistical
      bounds on box error.
    * standard conformal prediction (CP) inflates boxes so the true box is contained with a chosen probability, but
      only ON AVERAGE OVER OBJECTS. Objects in a scene share weather, traffic and sensor state, so misses CLUSTER in
      hard scenes.
    * the guarantee is lifted from the object to the SCENE: in a new scene, a prescribed FRACTION of the objects lies
      entirely inside its expanded box (with a stated probability over scenes). Post hoc, any detector.
    * PER-AXIS ADAPTIVE UNCERTAINTY SCALING: separate longitudinal and lateral margins per object, to avoid
      over-conservative boxes. Claimed: +15.6 to +34.8 pts of scenes meeting the target vs object-level and
      hierarchical CP; median area ratio -18.8 to -44 % vs unscaled calibration (4 detectors, nuScenes + Waymo).

Toy mapping (my construction; the paper's score, quantile rule and scale estimator were not readable):
    BoxRefiner      second-stage detector head. Points of one object in its proposal frame (N, 64, 2) + mask
                    (N, 64) + global features (N, 10) -> PointNet (shared MLP, masked max+mean pool) -> MLP ->
                    box residual (dx, dy, dlog l, dlog w, dyaw) and TWO SCALES (sigma_long, sigma_lat) > 0.
                    sigma_a is trained as the 90 % quantile (pinball loss) of the axis excess e_a below, i.e. "how
                    far past my predicted edge can the true box stick out along this axis".
    axis_excess     true box corners expressed in the PREDICTED box frame (u along the predicted heading, v across):
                        e_long = max_c |u_c| - l_hat / 2,   e_lat = max_c |v_c| - w_hat / 2          (N, 2)
                    the true box is inside a box grown by margins (m_long, m_lat) iff e_long <= m_long and
                    e_lat <= m_lat.
    score           s_i = max(e_long / sigma_long, e_lat / sigma_lat)           (per-axis scaled)
                          max(e_long, e_lat) / sigma_iso, sigma_iso = max(sigma) (isotropic adaptive, ablation)
                          max(e_long, e_lat)                                   (unscaled: one margin in metres)
                    expanding with margins m_a = q * sigma_a contains the truth iff s_i <= q.
    calibrators     object-level CP: q = ceil((n+1)(1-a))-th smallest object score (pooled over objects)
                    hierarchical CP: same quantile, objects weighted 1 / n_j so every scene counts once
                    SCENE-LEVEL CP:  per calibration scene j, S_j = ceil(beta * n_j)-th smallest object score
                                     ( = the smallest q that covers a beta fraction of that scene's objects),
                                     q = ceil((J+1)(1-alpha))-th smallest S_j.
                                     For a new exchangeable scene: P( covered fraction >= beta ) >= 1 - alpha.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import FEAT_G

TAU = 0.9                               # quantile the scale head is trained for
SIG_MIN = 0.03                          # metres


# ============================================================================================= detector head
class BoxRefiner(nn.Module):
    """PointNet second stage: proposal-frame points -> refined BEV box + per-axis uncertainty scales."""

    def __init__(self, width: int = 64, depth: int = 2):
        super().__init__()
        layers, c = [], 2
        for _ in range(depth):
            layers += [nn.Linear(c, width), nn.GELU()]
            c = width
        layers += [nn.Linear(c, 2 * width), nn.GELU()]
        self.point = nn.Sequential(*layers)                         # shared per-point MLP: (N, P, 2) -> (N, P, 2w)
        self.head = nn.Sequential(nn.Linear(4 * width + FEAT_G, 2 * width), nn.GELU(),
                                  nn.Linear(2 * width, 2 * width), nn.GELU())
        self.box = nn.Linear(2 * width, 5)                          # dx, dy, dlog l, dlog w, dyaw
        self.scale = nn.Sequential(nn.Linear(2 * width + 5, width), nn.GELU(), nn.Linear(width, 2))

    def forward(self, pts, mask, glob):
        """pts (N, P, 2) metres in the proposal frame, mask (N, P) bool, glob (N, 10).

        Returns box residual (N, 5) and sigma (N, 2) = (sigma_long, sigma_lat) in metres.
        """
        h = self.point(pts / 5.0)                                   # (N, P, 2w)
        m = mask[..., None].float()
        hmax = (h - 1e4 * (1 - m)).amax(1)                          # masked max pool  (N, 2w)
        hmean = (h * m).sum(1) / m.sum(1).clamp_min(1)              # masked mean pool (N, 2w)
        z = self.head(torch.cat([hmax, hmean, glob], 1))            # (N, 2w)
        res = self.box(z)
        # the scale head sees the features and the (detached) residual; it never pushes on the box regressor
        sig = F.softplus(self.scale(torch.cat([z.detach(), res.detach()], 1))) + SIG_MIN
        return res, sig


def decode(prop, res):
    """Proposal (N, 5) [x, y, l, w, yaw] + residual (N, 5) -> predicted box (N, 5) in the ego frame."""
    x, y, l, w, yaw = prop.unbind(1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx, dy = res[:, 0], res[:, 1]
    return torch.stack([x + c * dx - s * dy, y + s * dx + c * dy, l * res[:, 2].exp(), w * res[:, 3].exp(),
                        yaw + 0.5 * torch.tanh(res[:, 4])], 1)


def wrap_half_pi(a):
    """Box yaw is symmetric under +pi: wrap differences to [-pi/2, pi/2)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def box_targets(prop, gt):
    """Residual targets in the proposal frame (N, 5); yaw target is the wrapped angle difference."""
    c, s = torch.cos(prop[:, 4]), torch.sin(prop[:, 4])
    qx, qy = gt[:, 0] - prop[:, 0], gt[:, 1] - prop[:, 1]
    return torch.stack([c * qx + s * qy, -s * qx + c * qy, (gt[:, 2] / prop[:, 2]).log(), (gt[:, 3] / prop[:, 3]).log(),
                        wrap_half_pi(gt[:, 4] - prop[:, 4])], 1)


def corners(b):
    """(N, 5) boxes -> (N, 4, 2) corners."""
    x, y, l, w, yaw = b.unbind(1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx = torch.stack([l / 2, -l / 2, -l / 2, l / 2], 1)
    dy = torch.stack([w / 2, w / 2, -w / 2, -w / 2], 1)
    return torch.stack([x[:, None] + c[:, None] * dx - s[:, None] * dy, y[:, None] + s[:, None] * dx + c[:, None] * dy], -1)


def axis_excess(pred, gt):
    """True-box corners in the predicted-box frame -> per-axis excess (N, 2) in metres (<= 0 means inside)."""
    cg = corners(gt)                                                # (N, 4, 2)
    c, s = torch.cos(pred[:, 4])[:, None], torch.sin(pred[:, 4])[:, None]
    qx, qy = cg[..., 0] - pred[:, 0:1], cg[..., 1] - pred[:, 1:2]
    u, v = c * qx + s * qy, -s * qx + c * qy                        # (N, 4)
    return torch.stack([u.abs().amax(1) - pred[:, 2] / 2, v.abs().amax(1) - pred[:, 3] / 2], 1)


def losses(model, batch):
    """Box regression (smooth L1) + pinball loss of the scales on the axis excess (stop-gradient on the box)."""
    res, sig = model(batch["pts"], batch["mask"], batch["glob"])
    tgt = box_targets(batch["prop"], batch["gt"])
    l_box = F.smooth_l1_loss(res[:, :4], tgt[:, :4], beta=0.2) + F.smooth_l1_loss(0.5 * torch.tanh(res[:, 4]), tgt[:, 4], beta=0.05)
    with torch.no_grad():
        e = axis_excess(decode(batch["prop"], res), batch["gt"])
    d = e - sig
    l_sig = torch.maximum(TAU * d, (TAU - 1) * d).mean()
    return l_box, l_sig


# ============================================================================================= scores
def scores(e, sig, mode):
    """Nonconformity score per object. e, sig: (N, 2) numpy. mode: 'axis' | 'iso' | 'unscaled'."""
    if mode == "axis":
        return np.max(e / sig, 1)
    if mode == "iso":
        return np.max(e, 1) / np.max(sig, 1)
    return np.max(e, 1)


def scales(sig, mode):
    """Per-object per-axis scale that multiplies q to give the margins (N, 2)."""
    if mode == "axis":
        return sig
    if mode == "iso":
        return np.repeat(np.max(sig, 1, keepdims=True), 2, 1)
    return np.ones_like(sig)


# ============================================================================================= calibrators
def conformal_rank(n, level):
    """Index (1-based) of the split-conformal quantile among n scores."""
    return min(n, int(math.ceil((n + 1) * level)))


def object_cp(s, level):
    """Object-level split CP: P(s_new <= q) >= level marginally over objects."""
    return np.sort(s)[conformal_rank(len(s), level) - 1]


def hierarchical_cp(s, scene, level):
    """Hierarchical (two-level) CP: weighted quantile with w_i = 1 / n_j(i), so each scene has total weight 1.
    Targets marginal coverage of 'a random object of a random new scene' (scene-weighted object coverage)."""
    _, inv, cnt = np.unique(scene, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    J = len(cnt)
    o = np.argsort(s)
    cw = np.cumsum(w[o])
    k = np.searchsorted(cw, min(J, level * (J + 1)) - 1e-9)
    return s[o][min(k, len(s) - 1)]


def scene_scores(s, scene, beta):
    """S_j = ceil(beta * n_j)-th smallest score of scene j: the smallest q covering a beta fraction of its objects."""
    out = []
    for j in np.unique(scene):
        sj = np.sort(s[scene == j])
        out.append(sj[int(math.ceil(beta * len(sj) - 1e-9)) - 1])
    return np.asarray(out)


def scene_cp(s, scene, beta, alpha):
    """Scene-level CP: P_new scene( fraction of objects with s <= q  >=  beta ) >= 1 - alpha."""
    S = scene_scores(s, scene, beta)
    return np.sort(S)[conformal_rank(len(S), 1 - alpha) - 1]


def expand(pred, scale, q, min_dim=0.1):
    """Grow (or shrink, if q < 0) each predicted box by margins q * scale (N, 2) on each side. numpy (N, 5)."""
    out = pred.copy()
    out[:, 2] = np.maximum(pred[:, 2] + 2 * q * scale[:, 0], min_dim)
    out[:, 3] = np.maximum(pred[:, 3] + 2 * q * scale[:, 1], min_dim)
    return out


class SceneConformalDetector(nn.Module):
    """Deployment wrapper: frozen refiner + calibrated scene-level q -> predicted and guaranteed (expanded) boxes."""

    def __init__(self, refiner: BoxRefiner, q: float, mode: str = "axis"):
        super().__init__()
        self.refiner, self.mode = refiner.eval(), mode
        self.register_buffer("q", torch.tensor(float(q)))

    @torch.no_grad()
    def forward(self, pts, mask, glob, prop):
        res, sig = self.refiner(pts, mask, glob)
        pred = decode(prop, res)
        sc = torch.from_numpy(scales(sig.numpy(), self.mode)).float()
        grown = pred.clone()
        grown[:, 2] = (pred[:, 2] + 2 * self.q * sc[:, 0]).clamp_min(0.1)
        grown[:, 3] = (pred[:, 3] + 2 * self.q * sc[:, 1]).clamp_min(0.1)
        return pred, grown, sig
