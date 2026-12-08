"""PyTorch core of a toy EvoGauss: a structured Gaussian-evolution world model for occupancy forecasting.

EvoGauss (Ning, Wang, Li, Dong, Gong, Fan; arXiv 2612.00716, abstract):
    * reuses the SEMANTIC GAUSSIANS and encoder features of a camera-LiDAR perception model as the initial scene
      (fixes "incomplete scene initialisation" of camera-only world models)
    * RECURRENTLY EVOLVES scene geometry and semantics, jointly with ego-trajectory prediction
    * LOCAL CONSISTENCY objective: penalise changes of relative distances inside reliable source neighbourhoods,
      while allowing common translation and rotation (fixes "structural drift" during prediction)
    * Occ3D-nuScenes: 33.54 % mean mIoU / 57.38 % mean IoU over 1/2/3 s (camera mask), 9.21 FPS on an RTX 4090

Toy mapping (my construction; 2D BEV, sizes chosen to train on 2 CPUs):
    RasterEncoder      history rasters of perceived Gaussians (3 frames x 3 classes, 48 x 48) -> feature map
                       (B, 24, 48, 48) = the "encoder features from perception" that each Gaussian samples
    EdgeConv           kNN message passing between Gaussians (k = 8, recomputed on current positions)
    EvoGaussLite       Gaussian tokens -> 2 EdgeConv layers -> 6 recurrent steps of 0.5 s:
                           m_i  = EdgeConv(h, mu)                          neighbourhood message
                           h_i  = GRU([m_i ; f(mu_i) ; e], h_i)            f = encoder features at the CURRENT mean
                           mu_i += Delta(h_i),  alpha_i = sigmoid(o_i + dO(h_i))   geometry + opacity evolve
                           e    = GRU(pool_i h_i, e),  ego += Delta_e(e)   joint ego-trajectory prediction
    render             occupancy_c(x) = 1 - prod_{i in class c} (1 - alpha_i exp(-|x - mu_i|^2 / 2 sigma^2))
    local_consistency  L_lc = mean_{(i,j) in N0} | |mu_i(t) - mu_j(t)| - |mu_i(0) - mu_j(0)| |
                       N0 = pairs closer than r = 1.8 m at the SOURCE frame, same class, both reliable
                       (opacity > 0.5). Distances are invariant to a common rotation + translation.
    ConvGRUWorld       the "old way": dense BEV latent transition (conv encoder -> ConvGRU rolled 6 steps -> decoder)

Shapes: B batch, N = 224 Gaussians (padded, mask), S = 6 future steps, G = 48 grid, C = 3 classes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sim import G, HALF, NC, SIGMA, T_FUT

S = len(T_FUT)
_c = torch.arange(G, dtype=torch.float32) + 0.5
CELL_X = (-HALF + _c).view(1, G).expand(G, G).reshape(-1)          # (G*G,) x of each cell centre
CELL_Y = (HALF - _c).view(G, 1).expand(G, G).reshape(-1)           # (G*G,) y (row 0 = north)


# ------------------------------------------------------------------------------------------------ renderer
R_WIN = 2                                                           # 5 x 5 cell window = +-3.6 sigma
_dr, _dc = torch.meshgrid(torch.arange(-R_WIN, R_WIN + 1), torch.arange(-R_WIN, R_WIN + 1), indexing="ij")
DR, DC = _dr.reshape(-1), _dc.reshape(-1)                           # (25,)


def render(mu, alpha, cls, mask):
    """Differentiable, truncated splatting. Each Gaussian touches only the 5 x 5 cells around its mean.
    Returns log(1 - O) (B, C, G*G), with O_c(x) = 1 - prod_{i in c} (1 - alpha_i exp(-|x - mu_i|^2 / 2 sigma^2))."""
    B, N, _ = mu.shape
    col0 = torch.floor(mu[..., 0] + HALF).long().unsqueeze(-1)                     # (B, N, 1)
    row0 = torch.floor(HALF - mu[..., 1]).long().unsqueeze(-1)
    cols, rows = col0 + DC.to(mu.device), row0 + DR.to(mu.device)                   # (B, N, 25)
    cx, cy = -HALF + cols.float() + 0.5, HALF - rows.float() - 0.5
    d2 = (mu[..., 0:1] - cx) ** 2 + (mu[..., 1:2] - cy) ** 2
    g = (alpha * mask).unsqueeze(-1) * torch.exp(-d2 / (2 * SIGMA ** 2))
    ok = (cols >= 0) & (cols < G) & (rows >= 0) & (rows < G)
    l1m = torch.log1p(-g.clamp(max=0.999)) * ok
    idx = (cls.unsqueeze(-1) * (G * G) + rows.clamp(0, G - 1) * G + cols.clamp(0, G - 1)) * ok
    out = torch.zeros(B, NC * G * G, device=mu.device, dtype=mu.dtype)
    out = out.scatter_add(1, idx.reshape(B, -1), l1m.reshape(B, -1))
    return out.view(B, NC, G * G)


def occ_from_log1m(l1m):
    return -torch.expm1(l1m)                                                       # O = 1 - exp(log(1-O))


def bce_from_log1m(l1m, tgt, pos_w):
    """Binary cross-entropy with log O = log(1 - exp(l1m)) computed stably."""
    log_o = torch.log(-torch.expm1(l1m.clamp(max=-1e-6)))
    w = pos_w.view(1, -1, 1)
    return -(w * tgt * log_o + (1 - tgt) * l1m).mean()


def chamfer(mu, cls, mask, occ, clip=5.0, kmax=((0, 384), (1, 48))):
    """Two-sided Chamfer between Gaussian means and occupied GT cells, per DYNAMIC class (vehicle, pedestrian).
    It gives the long-range gradient that a sigma = 0.55 m splat cannot give when objects move metres per step.
    Up to kmax occupied cells per class are sampled (random subset if more). occ (B, C, G*G) -> scalar."""
    big = 1e4
    lp, lg, n_p, n_g = 0.0, 0.0, 0.0, 0.0
    cxy = torch.stack([CELL_X, CELL_Y], -1).to(mu.device)                          # (K, 2)
    for c, kc in kmax:
        o = occ[:, c]
        idx = (o + 0.01 * torch.rand_like(o)).topk(kc, dim=1).indices                # (B, kc)
        valid = o.gather(1, idx) > 0.5
        d = torch.cdist(mu, cxy[idx])                                               # (B, N, kc)
        mc = mask & (cls == c)
        has = valid.any(1, keepdim=True)
        dp = (d + big * (~valid).unsqueeze(1)).min(2).values.clamp(max=clip)        # Gaussian -> nearest cell
        w = (mc & has).float()
        lp, n_p = lp + (dp * w).sum(), n_p + w.sum()
        dg = (d + big * (~mc).unsqueeze(-1)).min(1).values.clamp(max=clip)          # cell -> nearest Gaussian
        lg, n_g = lg + (dg * valid).sum(), n_g + valid.sum()
    return lp / n_p.clamp(min=1) + lg / n_g.clamp(min=1)


def lc_pairs(mu0, cls, alpha0, mask, r=1.8):
    """Reliable source neighbourhoods: (B, N, N) bool and their source distances."""
    d0 = torch.cdist(mu0, mu0)
    ok = (mask & (alpha0 > 0.5)).unsqueeze(-1)
    A = (d0 < r) & (cls.unsqueeze(-1) == cls.unsqueeze(1)) & ok & ok.transpose(1, 2)
    A = A & ~torch.eye(mu0.shape[1], dtype=torch.bool, device=mu0.device)
    return A, d0


def local_consistency(mu_seq, A, d0):
    """mu_seq (B, S, N, 2): mean |d_ij(t) - d_ij(0)| over reliable pairs and steps."""
    tot = 0.0
    for s in range(mu_seq.shape[1]):
        d = torch.cdist(mu_seq[:, s], mu_seq[:, s])
        tot = tot + ((d - d0).abs() * A).sum()
    return tot / (A.sum().clamp(min=1) * mu_seq.shape[1])


# ------------------------------------------------------------------------------------------------ modules
class RasterEncoder(nn.Module):
    """(B, 3*C, G, G) history rasters -> (B, F, G, G), receptive field ~ 31 cells (cars move up to 13 m in 1 s)."""

    def __init__(self, cin=3 * NC, f=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, f, 3, 1, 1), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 2, dilation=2), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 4, dilation=4), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 8, dilation=8), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 1))

    def forward(self, x):
        return self.net(x)


def sample_feats(fmap, mu):
    """Bilinear sample of fmap (B, F, G, G) at metric positions mu (B, N, 2) -> (B, N, F); zero outside the grid."""
    grid = torch.stack([mu[..., 0] / HALF, -mu[..., 1] / HALF], -1).unsqueeze(2)    # (B, N, 1, 2)
    return F.grid_sample(fmap, grid, align_corners=False, padding_mode="zeros").squeeze(-1).transpose(1, 2)


class EdgeConv(nn.Module):
    """h_i' = h_i + max_{j in kNN(i)} MLP([h_i ; h_j - h_i ; mu_j - mu_i])."""

    def __init__(self, d, k=12):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, mu, mask):
        B, N, d = h.shape
        dist = torch.cdist(mu, mu) + (~mask).unsqueeze(1) * 1e6                       # pads never neighbours
        idx = dist.topk(min(self.k, N), largest=False).indices                        # (B, N, k) (includes self)
        bi = torch.arange(B, device=h.device).view(B, 1, 1)
        hj, pj = h[bi, idx], mu[bi, idx]                                              # (B, N, k, d), (B, N, k, 2)
        hi = h.unsqueeze(2).expand_as(hj)
        rel = (pj - mu.unsqueeze(2)) / 4.0
        m = self.mlp(torch.cat([hi, hj - hi, rel], -1)).max(2).values
        return self.norm(h + m)


class EvoGaussLite(nn.Module):
    def __init__(self, d=48, f=24, k=8):
        super().__init__()
        self.enc = RasterEncoder(f=f)
        self.tok = nn.Sequential(nn.Linear(2 + NC + 1 + f, d), nn.GELU(), nn.Linear(d, d))
        self.e1, self.e2 = EdgeConv(d, k), EdgeConv(d, k)
        self.step_conv = EdgeConv(d, k)
        self.gru = nn.GRUCell(d + f + d, d)
        self.delta = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.dopa = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.ego_in = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.ego_gru = nn.GRUCell(2 * d, d)
        self.ego_out = nn.Linear(d, 2)
        for lin in (self.delta[-1], self.dopa[-1]):
            nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
        self.d = d

    def forward(self, raster, mu0, cls, alpha0, mask, ego_hist):
        """raster (B, 3, C, G, G) in [0, 1]; mu0 (B, N, 2); cls (B, N); alpha0 (B, N); mask (B, N) bool;
        ego_hist (B, 2, 2) ego positions at -1.0 / -0.5 s in the current frame.
        Returns mu (B, S, N, 2), alpha (B, S, N), ego (B, S, 2)."""
        B, N, _ = mu0.shape
        fmap = self.enc(raster.flatten(1, 2))                                          # (B, F, G, G)
        oh = F.one_hot(cls, NC).float()
        x = torch.cat([mu0 / HALF, oh, alpha0.unsqueeze(-1), sample_feats(fmap, mu0)], -1)
        h = self.tok(x)
        h = self.e2(self.e1(h, mu0, mask), mu0, mask)
        mf = mask.float().unsqueeze(-1)
        v_ego = (-ego_hist[:, 1]) / 0.5                                                 # ego velocity (B, 2)
        e = self.ego_in(torch.cat([ego_hist.flatten(1) / 10.0, v_ego[:, 1:2] / 10.0], -1))
        mu, ologit = mu0, torch.logit(alpha0.clamp(0.02, 0.98))
        ego = torch.zeros(B, 2, device=mu0.device)
        MU, AL, EG = [], [], []
        for _ in range(S):
            m = self.step_conv(h, mu, mask)
            fcur = sample_feats(fmap, mu)
            inp = torch.cat([m, fcur, e.unsqueeze(1).expand(-1, N, -1)], -1)
            h = self.gru(inp.reshape(B * N, -1), h.reshape(B * N, -1)).view(B, N, -1)
            mu = mu + self.delta(h) * 2.0 * mf                                           # metres per 0.5 s
            ologit = ologit + self.dopa(h).squeeze(-1)
            pooled = torch.cat([(h * mf).sum(1) / mf.sum(1).clamp(min=1), (h - 1e4 * (1 - mf)).max(1).values], -1)
            e = self.ego_gru(pooled, e)
            ego = ego + self.ego_out(e) * 2.0 + torch.stack([torch.zeros_like(v_ego[:, 0]), v_ego[:, 1] * 0.5], -1)
            MU.append(mu), AL.append(torch.sigmoid(ologit)), EG.append(ego)
        return torch.stack(MU, 1), torch.stack(AL, 1), torch.stack(EG, 1)


class ConvGRUCell(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.zr = nn.Conv2d(2 * c, 2 * c, 3, 1, 1)
        self.hh = nn.Conv2d(2 * c, c, 3, 1, 1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.zr(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.hh(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class ConvGRUWorld(nn.Module):
    """Old way: dense BEV latent transition. History rasters -> latent (48, 24, 24) -> ConvGRU x 6 -> occupancy.
    The decoder also sees the current perceived raster (skip connection), so it starts from 'the scene now' like the
    Gaussian model does."""

    def __init__(self, c=48, f=24):
        super().__init__()
        self.enc = nn.Sequential(RasterEncoder(f=f), nn.GELU(), nn.Conv2d(f, c, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(c, c, 3, 1, 2, dilation=2))
        self.cell = ConvGRUCell(c)
        self.up = nn.Sequential(nn.ConvTranspose2d(c, 24, 2, 2), nn.GELU())
        self.dec = nn.Sequential(nn.Conv2d(24 + NC, 24, 3, 1, 1), nn.GELU(), nn.Conv2d(24, NC, 3, 1, 1))
        self.ego_in = nn.Linear(5, c)
        self.ego_out = nn.Linear(2 * c, 2)

    def forward(self, raster, ego_hist):
        B = raster.shape[0]
        v_ego = (-ego_hist[:, 1]) / 0.5
        now = raster[:, -1]                                                            # (B, C, G, G) at t = 0
        z = self.enc(raster.flatten(1, 2))
        z = z + self.ego_in(torch.cat([ego_hist.flatten(1) / 10.0, v_ego[:, 1:2] / 10.0], -1))[:, :, None, None]
        h, x = z, z
        logits, ego, EG = [], torch.zeros(B, 2, device=raster.device), []
        for _ in range(S):
            h = self.cell(x, h)
            x = h
            logits.append(self.dec(torch.cat([self.up(h), now], 1)))          # skip: current perceived raster
            ego = ego + self.ego_out(torch.cat([h.mean((2, 3)), h.amax((2, 3))], -1)) * 2.0 \
                + torch.stack([torch.zeros_like(v_ego[:, 0]), v_ego[:, 1] * 0.5], -1)
            EG.append(ego)
        return torch.stack(logits, 1), torch.stack(EG, 1)                              # (B, S, C, G, G), (B, S, 2)
