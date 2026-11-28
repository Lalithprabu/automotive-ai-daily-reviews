"""PyTorch core of a GeoTex-style 4D occupancy forecaster.  Re-implementation from the ABSTRACT of arXiv 2611.33693
(Guo, Yang, Xu, Zhao, Guan, Xu, Peng, "GeoTex: Geometry-as-Texture Encoding and History-Grounded 4D Occupancy
Forecasting").

What the abstract states, and where it lives in this file:
  (1) existing methods compress occupancy like images, by HEIGHT CHANNELIZATION or plane factorisation, and do not
      model within-column height patterns and cross-column relations JOINTLY before compression
                                                                 -> class ChannelAE (the baseline representation)
  (2) GeoTex Representation jointly encodes within-column height patterns and cross-column relations into compact
      continuous latents, and restores 3D structure through CONTENT-DEPENDENT HEIGHT UNFOLDING and GEOMETRIC
      INTERACTION                                                -> class GeoTexAE (HeightUnfold, 3D refinement)
  (3) GeoTex Prediction preserves the initial evidence throughout the rollout in a FIXED CROSS-OBSERVATION
      RELATIONAL MEMORY                                          -> class RelationalMemory
  (4) and incorporates recent history through TARGET-REFERENCED RESIDUAL UPDATES
                                                                 -> target_referenced_residuals()
  (5) after prediction training, DECODER-ONLY ADAPTATION improves semantic decoding of predicted states
                                                                 -> train.py --run adapt (fine-tunes AE.decode only)
Everything below the level of those sentences (sizes, kernels, the slot form of the height unfolding, global
attention with ego-shifted positions, ego-alignment by grid_sample as the meaning of "target-referenced", latent MSE
rollout loss) is my construction.

Shapes (B batch, C = 10 classes, Z = 8 heights, X = Y = 32 cells, D = latent channels = 16, h = w = 16 latent cells,
T_OBS = 3 observed frames, T_FUT = 6 future frames):

    occ     (B, Z, X, Y)        int64 class labels
    encode  -> lat (B, D, h, w)  continuous latent, 2x downsampled in x and y, Z folded away
    decode  lat -> logits (B, C, Z, X, Y)
    forecaster: lats (B, T_OBS, D, h, w) + ego displacements (B, T_OBS + T_FUT) -> (B, T_FUT, D, h, w)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scene import N_CLS, T_FUT, T_OBS, X, Y, Z

D_LAT = 16
DOWN = 2                       # latent cell = 2 x 2 grid cells


def n_params(m):
    return sum(p.numel() for p in m.parameters())


class Res2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1),
                               nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(x)


class Res3d(nn.Module):
    def __init__(self, c, k=(3, 3, 3)):
        super().__init__()
        p = tuple(i // 2 for i in k)
        self.b = nn.Sequential(nn.GroupNorm(4, c), nn.SiLU(), nn.Conv3d(c, c, k, padding=p))

    def forward(self, x):
        return x + self.b(x)


# ===================================================================================== (1) baseline representation
class ChannelAE(nn.Module):
    """Height channelization (OccWorld / image-style): per-voxel class embedding e (E dims), the Z axis folded into
    channels -> (B, Z*E, X, Y), then a 2D CNN.  Height structure only ever exists as channel order."""

    def __init__(self, e=8, w=96):
        super().__init__()
        self.emb = nn.Embedding(N_CLS, e)
        self.enc = nn.Sequential(nn.Conv2d(Z * e, w, 3, padding=1), Res2d(w),
                                 nn.Conv2d(w, w, 3, stride=DOWN, padding=1), Res2d(w), nn.Conv2d(w, D_LAT, 1))
        self.dec = nn.Sequential(nn.Conv2d(D_LAT, w, 3, padding=1), Res2d(w),
                                 nn.ConvTranspose2d(w, w, DOWN, stride=DOWN), Res2d(w),
                                 nn.Conv2d(w, Z * N_CLS, 1))

    def encode(self, occ):                                     # (B, Z, X, Y) -> (B, D, h, w)
        e = self.emb(occ)                                      # (B, Z, X, Y, E)
        e = e.permute(0, 1, 4, 2, 3).flatten(1, 2)             # (B, Z*E, X, Y)
        return torch.tanh(self.enc(e))

    def decode(self, lat):                                     # (B, D, h, w) -> (B, C, Z, X, Y)
        o = self.dec(lat)                                      # (B, Z*C, X, Y)
        return o.view(-1, Z, N_CLS, X, Y).transpose(1, 2)


# ===================================================================================== (2) GeoTex representation
class HeightUnfold(nn.Module):
    """Content-dependent height unfolding: each column's 2D feature c (B, W, X, Y) emits K 'height slots' s_k and,
    for every height z, softmax weights a_{z,k}(c) over the slots.  f_z = sum_k a_{z,k} s_k + e_z.
    So WHICH content goes to which height is decided by the column itself (a tree puts canopy features up high and
    nothing in the middle; a gantry puts its beam at z 6-7) instead of a fixed channel -> height mapping."""

    def __init__(self, w, d3, k=4):
        super().__init__()
        self.k, self.d3 = k, d3
        self.slots = nn.Conv2d(w, k * d3, 1)
        self.alloc = nn.Conv2d(w, Z * k, 1)
        self.hemb = nn.Parameter(torch.randn(1, d3, Z, 1, 1) * 0.1)

    def forward(self, c):                                      # (B, W, X, Y) -> (B, d3, Z, X, Y)
        B, _, Xs, Ys = c.shape
        s = self.slots(c).view(B, self.k, self.d3, Xs, Ys)     # (B, K, d3, X, Y)
        a = self.alloc(c).view(B, Z, self.k, Xs, Ys).softmax(2)    # (B, Z, K, X, Y)
        f = torch.einsum("bzkxy,bkdxy->bdzxy", a, s)           # (B, d3, Z, X, Y)
        return f + self.hemb


class GeoTexAE(nn.Module):
    """Encoder: class embedding in 3D, then 3D convolutions mix WITHIN-column (z) and ACROSS-column (x, y) context
    jointly, BEFORE the column is compressed: (B, d3, Z, X, Y) -> fold z -> 1x1 -> strided 2D -> latent.
    Decoder: 2D upsampling -> HeightUnfold (content-dependent) -> 3D 'geometric interaction' convs -> logits."""

    def __init__(self, e=8, d3=12, w=64):
        super().__init__()
        self.emb = nn.Embedding(N_CLS, e)
        self.inp = nn.Conv3d(e, d3, 3, padding=1)
        self.joint = nn.Sequential(Res3d(d3), Res3d(d3, (5, 1, 1)))        # x-y-z mixing, then a long z kernel
        self.fold = nn.Conv2d(Z * d3, w, 1)                                 # column -> feature (after joint mixing)
        self.enc = nn.Sequential(Res2d(w), nn.Conv2d(w, w, 3, stride=DOWN, padding=1), Res2d(w),
                                 nn.Conv2d(w, D_LAT, 1))
        self.up = nn.Sequential(nn.Conv2d(D_LAT, w, 3, padding=1), Res2d(w),
                                nn.ConvTranspose2d(w, w, DOWN, stride=DOWN), Res2d(w))
        self.unfold = HeightUnfold(w, d3)
        self.geo = nn.Sequential(Res3d(d3), Res3d(d3, (5, 1, 1)), nn.GroupNorm(4, d3), nn.SiLU(),
                                 nn.Conv3d(d3, N_CLS, 1))

    def encode(self, occ):                                     # (B, Z, X, Y) -> (B, D, h, w)
        e = self.emb(occ).permute(0, 4, 1, 2, 3)               # (B, E, Z, X, Y)
        f = self.joint(self.inp(e))                            # (B, d3, Z, X, Y)
        f = self.fold(f.flatten(1, 2))                         # (B, W, X, Y)
        return torch.tanh(self.enc(f))

    def decode(self, lat):                                     # (B, D, h, w) -> (B, C, Z, X, Y)
        return self.geo(self.unfold(self.up(lat)))


# ===================================================================================== ego alignment
def shift_latent(lat, dx_cells):
    """Translate latents along x by -dx grid cells (the scene moves backwards when the ego drives forward).
    lat (B, D, h, w), dx_cells (B,) in GRID cells.  Bilinear grid_sample, zeros where nothing is known."""
    B = lat.shape[0]
    h = lat.shape[2]
    dl = dx_cells / DOWN                                       # latent cells
    theta = torch.zeros(B, 2, 3, device=lat.device, dtype=lat.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 1, 2] = dl * 2.0 / h                              # sample from x + dl  (x is the H axis = dim 2)
    grid = F.affine_grid(theta, lat.shape, align_corners=False)
    return F.grid_sample(lat, grid, padding_mode="zeros", align_corners=False)


def target_referenced_residuals(hist, dxs):
    """(4) Recent history as residuals in the TARGET's reference frame.
    hist (B, k, D, h, w): latents of the last k states, the last one is the target (current) state.
    dxs  (B, k): ego displacement INTO each of those states (dxs[:, j] moved state j-1 -> j).
    Each older state is ego-shifted into the current frame, then r_j = z_t - shift(z_{t-j}).
    In that frame the static scene cancels and the residuals carry motion of dynamic objects.  -> (B, (k-1)*D, h, w)"""
    k = hist.shape[1]
    cur = hist[:, -1]
    out = []
    for j in range(1, k):
        disp = dxs[:, k - j:].sum(1)                           # ego travel from state t-j to state t
        out.append(cur - shift_latent(hist[:, -1 - j], disp))
    return torch.cat(out, 1)


# ===================================================================================== (3) relational memory
def coords(h, w, device):
    gx, gy = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([gx, gy], -1).float().view(-1, 2)      # (h*w, 2)


class RelationalMemory(nn.Module):
    """Fixed cross-observation memory: built ONCE from all T_OBS observed latents (jointly, so it encodes relations
    across observations), never rewritten during the rollout.  At rollout step k the current state queries it with
    cross-attention.  Positions: memory tokens live in the frame of the last observation; query tokens are placed at
    x + (ego travel since then) / DOWN, so a query attends to where its content was when observed."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.build = nn.Sequential(nn.Conv2d(T_OBS * D_LAT + 1, c, 3, padding=1), Res2d(c), Res2d(c))
        self.pos = nn.Sequential(nn.Linear(16, c), nn.SiLU(), nn.Linear(c, c))
        self.q = nn.Linear(c, c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.norm_q, self.norm_m = nn.LayerNorm(c), nn.LayerNorm(c)
        self.out = nn.Linear(c, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def fourier(p, h):                                         # (.., 2) -> (.., 16)
        f = torch.tensor([1.0, 2.0, 4.0, 8.0], device=p.device) * math.pi / h
        a = p[..., None] * f                                   # (.., 2, 4)
        return torch.cat([a.sin(), a.cos()], -1).flatten(-2)

    def make(self, obs, dx_obs):                               # obs (B, T_OBS, D, h, w), dx_obs (B, T_OBS)
        B, _, _, h, w = obs.shape
        sp = dx_obs[:, 1:].sum(1).view(B, 1, 1, 1).expand(B, 1, h, w) / 2.0     # observed speed as a map
        m = self.build(torch.cat([obs.flatten(1, 2), sp], 1))  # (B, c, h, w)
        tok = m.flatten(2).transpose(1, 2)                     # (B, h*w, c)
        p = coords(h, w, obs.device)
        return self.norm_m(tok + self.pos(self.fourier(p, h))[None])

    def forward(self, feat, mem, travel):                      # feat (B, c, h, w), mem (B, h*w, c), travel (B,)
        B, c, h, w = feat.shape
        q = feat.flatten(2).transpose(1, 2)                    # (B, h*w, c)
        p = coords(h, w, feat.device)[None].repeat(B, 1, 1)
        p[..., 0] = p[..., 0] + travel[:, None] / DOWN         # query position in the memory's frame
        qq = self.norm_q(self.q(q) + self.pos(self.fourier(p, h)))
        a, _ = self.attn(qq, mem, mem, need_weights=False)
        return feat + self.out(a).transpose(1, 2).view(B, c, h, w)


# ===================================================================================== forecaster
class Forecaster(nn.Module):
    """Autoregressive latent forecaster.  z_{t+1} = shift(z_t, dx_{t+1}) + net(...).
        memory=False, residual=False : 'plain AR' baseline - raw concat of the last T_OBS latents (unaligned)
        residual=True                : current latent + target-referenced residuals instead of the raw concat
        memory=True                  : + cross-attention into the fixed relational memory of the observations
    Every variant gets the ego's next displacement (its plan) as a constant map and starts from the ego-shifted
    current latent, so ego-motion compensation itself is not what is being compared."""

    def __init__(self, c=96, memory=True, residual=True, n_blocks=4):
        super().__init__()
        self.memory, self.residual = memory, residual
        cin = T_OBS * D_LAT + 2                                # (current + 2 residuals) or 3 raw latents, + 2 maps
        self.inp = nn.Conv2d(cin, c, 3, padding=1)
        self.pre = nn.Sequential(*[Res2d(c) for _ in range(n_blocks // 2)])
        self.mem = RelationalMemory(c) if memory else None
        self.post = nn.Sequential(*[Res2d(c) for _ in range(n_blocks - n_blocks // 2)])
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, D_LAT, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def step(self, hist, dxh, dx_next, mem, travel):
        """hist (B, T_OBS, D, h, w) last states, dxh (B, T_OBS) displacements into them, dx_next (B,), travel (B,)."""
        B, _, _, h, w = hist.shape
        if self.residual:
            x = torch.cat([hist[:, -1], target_referenced_residuals(hist, dxh)], 1)
        else:
            x = hist.flatten(1, 2)
        maps = torch.stack([dx_next, dxh[:, -1]], 1).view(B, 2, 1, 1).expand(B, 2, h, w) / 2.0
        f = self.pre(self.inp(torch.cat([x, maps], 1)))
        if self.mem is not None:
            f = self.mem(f, mem, travel)
        delta = self.out(self.post(f))
        base = shift_latent(hist[:, -1], dx_next)              # ego-compensated persistence in latent space
        return base + delta

    def forward(self, obs, dx):
        """obs (B, T_OBS, D, h, w); dx (B, T_OBS + T_FUT): ego displacement into every frame -> (B, T_FUT, D, h, w)."""
        mem = self.mem.make(obs, dx[:, :T_OBS]) if self.mem is not None else None
        hist, dxh = obs, dx[:, :T_OBS]
        travel = torch.zeros(obs.shape[0], device=obs.device)
        outs = []
        for k in range(T_FUT):
            dn = dx[:, T_OBS + k]
            travel = travel + dn
            z = self.step(hist, dxh, dn, mem, travel)          # (B, D, h, w)
            outs.append(z)
            hist = torch.cat([hist[:, 1:], z[:, None]], 1)
            dxh = torch.cat([dxh[:, 1:], dn[:, None]], 1)
        return torch.stack(outs, 1)


# ===================================================================================== metrics
def iou_counts(pred, gt):
    """pred, gt (B, Z, X, Y) int. -> per-class (tp, fp, fn) over classes 1..C-1 and geometry (occupied vs empty).
    Returns tensor (C, 3): row 0 = geometry IoU counts, rows 1.. = semantic classes."""
    out = torch.zeros(N_CLS, 3, dtype=torch.float64)
    po, go = pred > 0, gt > 0
    out[0] = torch.tensor([(po & go).sum(), (po & ~go).sum(), (~po & go).sum()], dtype=torch.float64)
    for c in range(1, N_CLS):
        p, g = pred == c, gt == c
        out[c] = torch.tensor([(p & g).sum(), (p & ~g).sum(), (~p & g).sum()], dtype=torch.float64)
    return out


def iou_from_counts(cnt):
    """-> geometry IoU, semantic mIoU (mean over classes 1..C-1), per-class IoU."""
    iou = cnt[:, 0] / (cnt.sum(1)).clamp(min=1)
    return float(iou[0]), float(iou[1:].mean()), iou[1:].tolist()


if __name__ == "__main__":
    occ = torch.randint(0, N_CLS, (2, Z, X, Y))
    for M in (ChannelAE, GeoTexAE):
        m = M()
        z = m.encode(occ)
        print(M.__name__, f"{n_params(m):,}", tuple(z.shape), tuple(m.decode(z).shape))
    obs, dx = torch.randn(2, T_OBS, D_LAT, 16, 16), torch.rand(2, T_OBS + T_FUT) * 2
    for mem, res in ((False, False), (True, False), (False, True), (True, True)):
        f = Forecaster(memory=mem, residual=res)
        print("mem", mem, "res", res, f"{n_params(f):,}", tuple(f(obs, dx).shape))
