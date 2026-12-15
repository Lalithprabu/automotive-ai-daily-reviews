"""PyTorch core of a toy PaDO: bridging sparse detection and dense occupancy for camera-based 3D panoptic
occupancy (An, Park, Lee, Seong; arXiv 2612.16394, AAAI 2027; rebuilt from the abstract only).

Paper (abstract): existing panoptic-occupancy methods either derive object cues from the occupancy side or merge
detection and occupancy outputs after decoding them separately. PaDO updates DETECTION QUERIES and OCCUPANCY
QUERIES JOINTLY through query-level interaction, feeds their shared context BACK TO THE IMAGE FEATURES through
learnable INTERACTION TOKENS, and adds an OCCUPANCY-DETECTION ALIGNMENT LOSS for the mismatch between object-level
(box) and voxel-level supervision. Occ3D-nuScenes: 21.8 RayPQ at 24 epochs (+24.6 % over the previous best),
23.5 at 48 epochs.

Toy mapping (all sizes, the lift, the query initialisation, the mask head and the exact alignment loss are mine):

    imgs   (B, 4, 3, 40, 96)  four RGB cameras (front, left, back, right)
    ImageEncoder              per view -> feat (B*4, 32, 20, 48) + depth logits (B*4, 24, 20, 48) (1 m bins)
    lift()                    fixed camera geometry: each voxel centre (64 x 64 x 8 at 0.5 m) is projected into the
                              one camera that sees it; feat * p(depth bin of that voxel)  (LSS-style, no depth labels)
                              -> voxel volume (B, 32, 64, 64, 8) -> BEV (B, 256, 64, 64) (height folded in channels)
    BEVEncoder                64x64 (32 ch) -> 32x32 -> 16x16 (64 ch). OCCUPANCY QUERIES = 256 tokens at 16 x 16.
                              FPN map (B, 32, 64, 64) -> centre heatmap (car, ped) -> top-20 peaks
    DETECTION QUERIES         20 queries initialised at the heatmap peaks: BEV feature at the peak + position code
    InteractionLayer (x2)     D <- D + SelfAttn(D);  D <- D + CrossAttn(D, O);  O <- O + CrossAttn(O, D);  FFNs
                              (query-level interaction: both query sets are updated in the same layer)
    InteractionTokens         8 learnable tokens gather [D; O] by cross-attention; every image-feature pixel then
                              attends to the 8 tokens of its sample -> refreshed image features -> lifted AGAIN ->
                              second BEV pass fused into O -> one more InteractionLayer
    heads                     occupancy: per voxel 7-class logits + 16-d mask embedding e_v
                              detection: class (car, ped, none), box (x, y, z, log l, log w, log h, sin, cos) and a
                              16-d mask embedding m_q per query
    panoptic                  thing voxel v (semantic car / ped) -> argmax over kept queries of the same class of
                              <e_v, m_q>; no kept query of that class -> voxel dropped from things

Losses: occupancy CE, CenterNet focal heatmap loss, Hungarian-matched detection loss (CE + L1 box), per-voxel CE over
queries for GT thing voxels (target = the query matched to its instance) and the ALIGNMENT loss
    L_align = mean_{matched q} mean_{v in R_q} | a_q(v) * s_c(v) - b_q(v) |
with a_q(v) = softmax over queries of <e_v, m_q> (the voxel's soft instance assignment), s_c(v) = semantic
probability of the query's class, b_q(v) = soft inside-ness of the PREDICTED box, R_q = voxels within 1 m of the GT
box. It ties what the voxels say about the object (class + instance) to what the box says, in both directions.

Variants (same encoder everywhere):
    occ_center    bottom-up (Panoptic-FlashOcc style): semantic occupancy + centre heatmap + per-cell offset to the
                  instance centre; thing voxels go to the nearest peak of their class. No queries.
    separate      detection queries read O but O never reads D, no tokens, no alignment; instances by late fusion
                  (thing voxel -> best box of its class that contains it, else the nearest box centre within 1.5 m)
    pado_nointer  PaDO heads (mask embeddings + alignment) but no O <- D update and no tokens
    pado_notok    query-level interaction + alignment, no interaction tokens (3 interaction layers, same depth)
    pado_noalign  full PaDO without the alignment loss
    pado          full: interaction + tokens + alignment
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .scenes import (CENT, CX, CY, FX, FY, IMG_H, IMG_W, N_CAM, NC, NX, NY, NZ, ROTS, CAM_POS, THING, VOX, XMIN,
                     YMIN)

C_IMG, D_BINS, C_BEV, D_MODEL, N_Q, E_DIM, N_TOK = 32, 24, 32, 64, 20, 16, 8
FH, FW = IMG_H // 2, IMG_W // 2


# ============================================================================================ geometry
def lift_tables():
    """For every voxel: the camera that sees it, its grid_sample coordinates and depth-bin interpolation.
    Voxels seen by two cameras (the 45-degree seams) go to the camera where they are most central."""
    p = CENT.reshape(-1, 3)                                              # (Nv, 3)
    r = p - CAM_POS
    c = np.einsum("cji,nj->cni", ROTS, r)                                 # (4, Nv, 3) camera frame
    f = c[..., 0]
    fs = np.where(f > 0.1, f, 1.0)
    u = CX - FX * c[..., 1] / fs
    v = CY - FY * c[..., 2] / fs
    ok = (f > 0.1) & (u >= -0.5) & (u <= IMG_W - 0.5) & (v >= -0.5) & (v <= IMG_H - 0.5)
    centrality = np.where(ok, -np.abs(u - CX), -1e9)
    cam = centrality.argmax(0)                                            # (Nv,)
    valid = ok[cam, np.arange(len(p))]
    uu, vv = u[cam, np.arange(len(p))], v[cam, np.arange(len(p))]
    gx = (uu + 0.5) / IMG_W * 2 - 1                                       # align_corners=False convention
    gy = (vv + 0.5) / IMG_H * 2 - 1
    dist = np.linalg.norm(r, axis=-1)
    b = np.clip(dist - 0.5, 0, D_BINS - 1 - 1e-4)                         # bin centres at 0.5, 1.5, ... 23.5 m
    lo = np.floor(b).astype(np.int64)
    w = (b - lo).astype(np.float32)
    return (torch.as_tensor(cam), torch.as_tensor(valid), torch.as_tensor(np.stack([gx, gy], -1), dtype=torch.float32),
            torch.as_tensor(lo), torch.as_tensor(w))


class Lift(nn.Module):
    """Image features + depth distribution -> voxel volume -> BEV with height folded into channels.
    Each voxel reads the feature-map pixel it projects to in the one camera that sees it (nearest pixel, a plain
    gather) and the two depth-bin probabilities around its distance; voxels no camera sees get zeros."""

    def __init__(self):
        super().__init__()
        cam, valid, grid, lo, w = lift_tables()
        px = ((grid[:, 0] + 1) / 2 * FW - 0.5).round().clamp(0, FW - 1).long()
        py = ((grid[:, 1] + 1) / 2 * FH - 0.5).round().clamp(0, FH - 1).long()
        hw = FH * FW
        pix = cam * hw + py * FW + px                                      # index into (4 * h * w)
        pix = torch.where(valid, pix, torch.full_like(pix, N_CAM * hw))    # unseen -> appended zero column
        dlo = torch.where(valid, cam * D_BINS * hw + lo * hw + py * FW + px, torch.full_like(pix, N_CAM * D_BINS * hw))
        self.register_buffer("pix", pix, persistent=False)                 # (Nv,)
        self.register_buffer("dlo", dlo, persistent=False)
        self.register_buffer("dhi", torch.where(valid, dlo + hw, dlo), persistent=False)
        self.register_buffer("w", w, persistent=False)

    def forward(self, feat, depth_logit):
        """feat (B, 4, C, h, w), depth_logit (B, 4, D, h, w) -> BEV (B, C*NZ, NX, NY)."""
        B, _, C = feat.shape[:3]
        f = feat.permute(0, 2, 1, 3, 4).reshape(B, C, -1)                 # (B, C, 4*h*w)
        f = torch.cat([f, f.new_zeros(B, C, 1)], 2)
        p = depth_logit.softmax(2).reshape(B, -1)                         # (B, 4*D*h*w)
        p = torch.cat([p, p.new_zeros(B, 1)], 1)
        pd = p.index_select(1, self.dlo) * (1 - self.w) + p.index_select(1, self.dhi) * self.w      # (B, Nv) p(voxel's depth)
        vol = f.index_select(2, self.pix) * (pd * D_BINS)[:, None]                  # (B, C, Nv) LSS outer product, rescaled
        vol = vol.view(B, C, NX, NY, NZ)
        return vol.permute(0, 1, 4, 2, 3).reshape(B, C * NZ, NX, NY)      # (B, C*NZ, NX, NY)


# ============================================================================================ blocks
def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbr(3, 32, 2), cbr(32, 48), cbr(48, 48))  # (B*4, 48, 20, 48)
        self.feat = nn.Conv2d(48, C_IMG, 1)
        self.depth = nn.Conv2d(48, D_BINS, 1)
        self.pos = nn.Parameter(torch.zeros(1, 48, FH, FW))                # row encodes ground distance cue

    def forward(self, imgs):
        B = imgs.shape[0]
        h = self.net(imgs.flatten(0, 1)) + self.pos
        return self.feat(h), self.depth(h).view(B, N_CAM, D_BINS, FH, FW)


class BEVEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(C_IMG * NZ, C_BEV, 1, bias=False), nn.BatchNorm2d(C_BEV), nn.ReLU(True))
        self.s2 = nn.Sequential(cbr(C_BEV, D_MODEL, 2), cbr(D_MODEL, D_MODEL))   # 32 x 32 (1 m cells)
        self.s3 = nn.Sequential(cbr(D_MODEL, D_MODEL, 2), cbr(D_MODEL, D_MODEL))  # 16 x 16 (2 m cells)
        self.fpn = cbr(D_MODEL, D_MODEL)                                  # 32 x 32
        self.fine = nn.Conv2d(D_MODEL, C_BEV, 1)

    def forward(self, bev):
        s1 = self.inp(bev)                                                # (B, 32, 64, 64) per-column features
        s2 = self.s2(s1)
        s3 = self.s3(s2)
        fp = self.fpn(s2 + F.interpolate(s3, scale_factor=2, mode="bilinear", align_corners=False))  # (B, 64, 32, 32)
        f64 = s1 + F.interpolate(self.fine(fp), scale_factor=2, mode="bilinear", align_corners=False)  # (B, 32, 64, 64)
        return fp, s3, f64


def pos_code(xy: torch.Tensor, d: int = D_MODEL) -> torch.Tensor:
    """xy in metres (..., 2) -> sinusoidal code (..., d)."""
    freqs = torch.exp(torch.linspace(0, math.log(64), d // 4, device=xy.device)) / 16.0
    a = xy[..., None] * freqs * math.pi                                   # (..., 2, d/4)
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


TOK_XY = torch.stack(torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij"), -1).reshape(-1, 2).float()
TOK_XY = TOK_XY * 2.0 + XMIN + 1.0                                        # 16 x 16 tokens of 2 m


class InteractionLayer(nn.Module):
    """Query-level interaction. joint=True: detection and occupancy queries update each other in the same layer.
    joint=False ('separate'): detection reads occupancy, occupancy is untouched."""

    def __init__(self, joint: bool, d: int = D_MODEL):
        super().__init__()
        self.joint = joint
        self.sa = nn.MultiheadAttention(d, 4, batch_first=True)
        self.d_from_o = nn.MultiheadAttention(d, 4, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn_d = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        if joint:
            self.o_from_d = nn.MultiheadAttention(d, 4, batch_first=True)
            self.m1, self.m2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ffn_o = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, D, dpos, O, opos):
        """D (B, Nq, d) detection queries + dpos; O (B, 256, d) occupancy queries + opos."""
        q = self.n1(D) + dpos
        D = D + self.sa(q, q, D)[0]
        D = D + self.d_from_o(self.n2(D) + dpos, O + opos, O)[0]          # detection <- occupancy
        if self.joint:
            O = O + self.o_from_d(self.m1(O) + opos, D + dpos, D)[0]      # occupancy <- detection (same layer)
            O = O + self.ffn_o(self.m2(O))
        D = D + self.ffn_d(self.n3(D))
        return D, O


class InteractionTokens(nn.Module):
    """N_TOK learnable tokens gather the shared detection + occupancy context, then image features attend to them."""

    def __init__(self, d: int = D_MODEL):
        super().__init__()
        self.tok = nn.Parameter(torch.randn(1, N_TOK, d) * 0.1)
        self.gather = nn.MultiheadAttention(d, 4, batch_first=True)
        self.n = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.pix_q = nn.Linear(C_IMG, d)
        self.inject = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Linear(d, C_IMG)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)                                     # starts as identity on image features

    def forward(self, D, dpos, O, opos, feat):
        """feat (B*4, C, h, w) -> refreshed feat, tokens (B, N_TOK, d)."""
        B = D.shape[0]
        kv = torch.cat([D + dpos, O + opos], 1)
        T = self.tok.expand(B, -1, -1)
        T = T + self.gather(T, kv, torch.cat([D, O], 1))[0]
        T = T + self.ffn(self.n(T))                                       # (B, N_TOK, d)
        pix = feat.flatten(2).transpose(1, 2)                             # (B*4, h*w, C)
        Tv = T.repeat_interleave(N_CAM, 0)                                # each view sees its sample's tokens
        upd = self.inject(self.pix_q(pix), Tv, Tv)[0]                     # (B*4, h*w, d)
        feat = feat + self.out(upd).transpose(1, 2).reshape_as(feat)
        return feat, T


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


# ============================================================================================ model
class PanopticOcc(nn.Module):
    def __init__(self, variant: str = "pado"):
        super().__init__()
        self.variant = variant
        self.queries = variant != "occ_center"
        self.joint = variant in ("pado", "pado_notok", "pado_noalign")
        self.tokens = variant in ("pado", "pado_noalign")
        self.masks = variant.startswith("pado")
        self.img = ImageEncoder()
        self.lift = Lift()
        self.bev = BEVEncoder()
        self.heat = nn.Conv2d(C_BEV, 2, 1)
        nn.init.constant_(self.heat.bias, -2.2)
        self.opos = nn.Parameter(torch.zeros(1, 256, D_MODEL))
        self.occ_dec = nn.Sequential(cbr(2 * D_MODEL, D_MODEL), cbr(D_MODEL, D_MODEL))   # 32 x 32
        self.per_vox = NC + (E_DIM if self.masks else 0)
        self.occ_head = nn.Conv2d(D_MODEL, 4 * NZ * self.per_vox, 1)     # pixel-shuffled to 64 x 64
        self.occ_skip = nn.Conv2d(C_BEV, NZ * self.per_vox, 1)           # fine 64 x 64 column features
        if variant == "occ_center":
            self.offset = nn.Conv2d(C_BEV, 2, 1)
            return
        self.q_in = nn.Linear(C_BEV, D_MODEL)
        n_layers = 3
        self.layers = nn.ModuleList([InteractionLayer(self.joint) for _ in range(n_layers)])
        if self.tokens:
            self.tok = InteractionTokens()
            self.bev2 = nn.Sequential(nn.Conv2d(C_IMG * NZ, D_MODEL, 1, bias=False), nn.BatchNorm2d(D_MODEL),
                                      nn.ReLU(True))                    # second lift (64 x 64)
            self.bev2_o = nn.Conv2d(D_MODEL, D_MODEL, 1)                 # -> 16 x 16 refresh of O (avg-pooled)
            self.bev2_fp = nn.Conv2d(D_MODEL, D_MODEL, 1)                # -> 32 x 32 refresh of the decoder input
        self.cls = nn.Linear(D_MODEL, 3)                                  # car, ped, no-object
        self.box = mlp(D_MODEL, 128, 8)
        if self.masks:
            self.qmask = mlp(D_MODEL, 64, E_DIM)

    # ------------------------------------------------------------------------------------ helpers
    @staticmethod
    def peaks(heat, k=N_Q):
        """heat (B, 2, 64, 64) logits -> top-k peak cells (B, k) flat index, class, score."""
        p = heat.sigmoid()
        keep = (p == F.max_pool2d(p, 3, 1, 1)).float() * p
        s, cls = keep.max(1)                                              # (B, 64, 64)
        sc, idx = s.flatten(1).topk(k)
        return idx, cls.flatten(1).gather(1, idx), sc

    @staticmethod
    def cell_xy(idx):
        i, j = idx // NY, idx % NY
        return torch.stack([XMIN + (i.float() + 0.5) * VOX, YMIN + (j.float() + 0.5) * VOX], -1)

    def forward(self, imgs):
        B = imgs.shape[0]
        feat, dlog = self.img(imgs)                                       # (B*4, C, 20, 48), (B, 4, D, 20, 48)
        bev = self.lift(feat.view(B, N_CAM, C_IMG, FH, FW), dlog)         # (B, 256, 64, 64)
        fp, s3, f64 = self.bev(bev)                                       # (B,64,32,32), (B,64,16,16), (B,32,64,64)
        heat = self.heat(f64)                                             # (B, 2, 64, 64)
        out = dict(heat=heat)
        O = s3.flatten(2).transpose(1, 2)                                 # (B, 256, d) occupancy queries
        opos = self.opos + pos_code(TOK_XY.to(imgs))[None]
        if self.queries:
            idx, _, _ = self.peaks(heat.detach())
            ref = self.cell_xy(idx)                                       # (B, Nq, 2) metres
            D = self.q_in(f64.flatten(2).transpose(1, 2).gather(1, idx[..., None].expand(-1, -1, C_BEV)))
            dpos = pos_code(ref)
            n_first = 2 if self.tokens else 3
            for lyr in self.layers[:n_first]:
                D, O = lyr(D, dpos, O, opos)
            if self.tokens:
                feat2, T = self.tok(D, dpos, O, opos, feat)               # shared context -> image features
                bev2 = self.lift(feat2.view(B, N_CAM, C_IMG, FH, FW), dlog)
                r = self.bev2(bev2)                                       # (B, d, 64, 64)
                O = O + self.bev2_o(F.avg_pool2d(r, 4)).flatten(2).transpose(1, 2)   # re-lifted features refresh O
                fp = fp + self.bev2_fp(F.avg_pool2d(r, 2))
                D, O = self.layers[2](D, dpos, O, opos)
            b = self.box(D)                                               # (B, Nq, 8)
            xy = ref + 2.0 * torch.tanh(b[..., :2])
            z = 1.25 + 0.5 * torch.tanh(b[..., 2:3])
            out.update(cls=self.cls(D), box=torch.cat([xy, z, b[..., 3:6], F.normalize(b[..., 6:8], dim=-1)], -1),
                       ref=ref)
            if self.masks:
                out["qemb"] = self.qmask(D)                               # (B, Nq, E)
        Og = O.transpose(1, 2).reshape(B, D_MODEL, 16, 16)
        h = self.occ_dec(torch.cat([fp, F.interpolate(Og, scale_factor=2, mode="bilinear", align_corners=False)], 1))
        o = F.pixel_shuffle(self.occ_head(h), 2) + self.occ_skip(f64)    # (B, NZ*(NC+E), 64, 64)
        if self.masks:
            o = o.view(B, NZ, NC + E_DIM, NX, NY)
            out["occ"] = o[:, :, :NC].permute(0, 2, 3, 4, 1)              # (B, NC, NX, NY, NZ)
            out["vemb"] = o[:, :, NC:].permute(0, 2, 3, 4, 1)             # (B, E, NX, NY, NZ)
        else:
            out["occ"] = o.view(B, NZ, NC, NX, NY).permute(0, 2, 3, 4, 1)
        if self.variant == "occ_center":
            out["offset"] = self.offset(f64) * 2.0                        # (B, 2, 64, 64) metres to the centre
        return out


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ============================================================================================ targets / losses
def heat_target(boxes, n_obj):
    """CenterNet Gaussian targets (B, 2, 64, 64) from GT boxes (B, M, 8)."""
    B = boxes.shape[0]
    t = torch.zeros(B, 2, NX, NY)
    gx = XMIN + (torch.arange(NX) + 0.5) * VOX
    gy = YMIN + (torch.arange(NY) + 0.5) * VOX
    for b in range(B):
        for k in range(int(n_obj[b])):
            x, y, _, l, w, _, _, c = boxes[b, k].tolist()
            sig = max(0.35, 0.18 * min(l, w) + 0.1)
            g = torch.exp(-((gx[:, None] - x) ** 2 + (gy[None] - y) ** 2) / (2 * sig ** 2))
            ci = int(c) - 5
            t[b, ci] = torch.maximum(t[b, ci], g)
    return t


def focal_heat(pred, gt):
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.gt(0.99).float()
    pl = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    nl = -(torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * (1 - pos)).sum()
    return (pl + nl) / pos.sum().clamp(min=1)


OCC_W = torch.tensor([0.4, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0])


@torch.no_grad()
def hungarian(out, boxes, n_obj):
    """-> list of (query idx, gt idx) per sample."""
    res = []
    prob = out["cls"].softmax(-1)
    for b in range(prob.shape[0]):
        n = int(n_obj[b])
        if n == 0:
            res.append((np.zeros(0, int), np.zeros(0, int)))
            continue
        g = boxes[b, :n]
        cc = -prob[b][:, (g[:, 7] - 5).long()]                            # (Nq, n)
        cd = torch.cdist(out["box"][b, :, :2], g[:, :2])
        cost = (2 * cc + cd).cpu().numpy()
        qi, gi = linear_sum_assignment(cost)
        res.append((qi, gi))
    return res


def soft_boxes(box, pts, tau=0.15):
    """box (m, 8) predicted (x, y, z, log l, log w, log h, sin, cos); pts (n, 3) -> soft inside-ness (m, n)."""
    dx, dy, dz = pts[None, :, 0] - box[:, 0:1], pts[None, :, 1] - box[:, 1:2], pts[None, :, 2] - box[:, 2:3]
    s, c = box[:, 6:7], box[:, 7:8]
    a, bb = c * dx + s * dy, -s * dx + c * dy
    l, w, h = box[:, 3:4].exp(), box[:, 4:5].exp(), box[:, 5:6].exp()
    return (torch.sigmoid((l / 2 - a.abs()) / tau) * torch.sigmoid((w / 2 - bb.abs()) / tau)
            * torch.sigmoid((h / 2 - dz.abs()) / tau))


def soft_box(box, pts, tau=0.15):
    """box (8,) predicted (x, y, z, log l, log w, log h, sin, cos); pts (N, 3) -> soft inside-ness (N,)."""
    dx, dy, dz = pts[:, 0] - box[0], pts[:, 1] - box[1], pts[:, 2] - box[2]
    s, c = box[6], box[7]
    a, bb = c * dx + s * dy, -s * dx + c * dy
    l, w, h = box[3].exp(), box[4].exp(), box[5].exp()
    return (torch.sigmoid((l / 2 - a.abs()) / tau) * torch.sigmoid((w / 2 - bb.abs()) / tau)
            * torch.sigmoid((h / 2 - dz.abs()) / tau))


CENT_T = torch.as_tensor(CENT.reshape(-1, 3))


def compute_loss(model, out, batch, align_w: float = 1.0):
    sem, inst, boxes, n_obj = batch["sem"], batch["inst"], batch["boxes"], batch["n_obj"]
    B = sem.shape[0]
    L = {}
    L["occ"] = F.cross_entropy(out["occ"], sem.long(), weight=OCC_W)
    L["heat"] = focal_heat(out["heat"], heat_target(boxes, n_obj))
    if model.variant == "occ_center":
        # per-cell offset to the instance centre, on BEV cells that contain a thing voxel
        th = inst.max(-1).values.long()                                   # (B, 64, 64) instance id of the column
        m = th > 0
        if m.any():
            bi, ii, jj = torch.nonzero(m, as_tuple=True)
            ctr = boxes[bi, th[m] - 1, :2]
            cell = torch.stack([XMIN + (ii.float() + 0.5) * VOX, YMIN + (jj.float() + 0.5) * VOX], -1)
            pred = out["offset"].permute(0, 2, 3, 1)[m]
            L["offset"] = F.l1_loss(pred, ctr - cell)
        return L
    match = hungarian(out, boxes, n_obj)
    tgt_cls = torch.full(out["cls"].shape[:2], 2, dtype=torch.long)
    lb, la = [], []
    for b, (qi, gi) in enumerate(match):
        if len(qi) == 0:
            continue
        g = boxes[b, gi]
        tgt_cls[b, qi] = (g[:, 7] - 5).long()
        pb = out["box"][b, qi]
        tb = torch.cat([g[:, :3], g[:, 3:6].log(), torch.stack([g[:, 6].sin(), g[:, 6].cos()], -1)], -1)
        lb.append(F.l1_loss(pb, tb, reduction="none").sum(-1))
        if model.masks:
            ins = inst[b].flatten().long()                                # (Nv,)
            gb_all = boxes[b, :int(n_obj[b])]
            R = ((CENT_T[None, :, :2] - gb_all[:, None, :2]).norm(dim=-1) < (gb_all[:, 3:4] / 2 + 1.0)) \
                & (CENT_T[None, :, 2] < 2.5)                              # (n_gt, Nv) region around each GT box
            roi = (ins > 0) | R.any(0)
            ridx = torch.nonzero(roi).squeeze(1)                          # only voxels near objects are scored
            logit = out["vemb"][b].flatten(1)[:, ridx].t() @ out["qemb"][b].t() / math.sqrt(E_DIM)   # (n, Nq)
            ir = ins[ridx]
            q_of_inst = torch.full((int(n_obj[b]) + 1,), -1, dtype=torch.long)
            q_of_inst[torch.as_tensor(gi) + 1] = torch.as_tensor(qi)
            tq = q_of_inst[ir]
            ok = (ir > 0) & (tq >= 0)
            if ok.any():
                la.append(F.cross_entropy(logit[ok], tq[ok]))
            if align_w > 0:
                qi_t, gi_t = torch.as_tensor(qi), torch.as_tensor(gi)
                a = logit.softmax(-1)[:, qi_t].t()                        # (m, n) soft instance assignment
                ps = out["occ"][b].flatten(1)[:, ridx].softmax(0)         # (NC, n) semantic probabilities
                s_c = ps[boxes[b, gi_t, 7].long()]                        # (m, n) prob of the query's class
                bq = soft_boxes(out["box"][b, qi_t], CENT_T[ridx])        # (m, n) inside the PREDICTED box
                Rm = R[gi_t][:, ridx].float()
                L.setdefault("_align", []).append((((a * s_c - bq).abs() * Rm).sum(1) / Rm.sum(1).clamp(min=1)).mean())
    L["cls"] = F.cross_entropy(out["cls"].flatten(0, 1), tgt_cls.flatten(), weight=torch.tensor([1.0, 1.5, 0.2]))
    if lb:
        L["box"] = torch.cat(lb).mean() * 0.5
    if la:
        L["mask"] = torch.stack(la).mean()
    if "_align" in L:
        L["align"] = torch.stack(L.pop("_align")).mean() * align_w
    return L


# ============================================================================================ panoptic inference
@torch.no_grad()
def panoptic(model, out, thr: float = 0.3):
    """-> per sample: sem (NX, NY, NZ) int, inst (NX, NY, NZ) int (0 = none) and detections [(x, y, cls, score)]."""
    sem = out["occ"].argmax(1)                                            # (B, NX, NY, NZ)
    B = sem.shape[0]
    res = []
    cent = CENT_T.view(NX, NY, NZ, 3)
    for b in range(B):
        sb = sem[b]
        ins = torch.zeros_like(sb)
        dets, boxes_p = [], None
        thing = (sb == 5) | (sb == 6)
        if model.variant == "occ_center":
            idx, cls, sc = model.peaks(out["heat"][b:b + 1], k=N_Q)
            keep = sc[0] > thr
            ctr = model.cell_xy(idx[0][keep])
            ccls = cls[0][keep] + 5
            dets = [(float(c[0]), float(c[1]), int(k), float(s)) for c, k, s in zip(ctr, ccls, sc[0][keep])]
            if len(ctr) and thing.any():
                v = torch.nonzero(thing, as_tuple=True)
                cell = torch.stack([cent[v][:, 0], cent[v][:, 1]], -1)
                off = out["offset"][b].permute(1, 2, 0)[v[0], v[1]]
                d = torch.cdist(cell + off, ctr)                          # (n_thing, n_ctr)
                d[sb[v][:, None] != ccls[None]] = 1e9
                best = d.argmin(1)
                okv = d.gather(1, best[:, None])[:, 0] < 3.0
                ins[v[0][okv], v[1][okv], v[2][okv]] = best[okv] + 1
        else:
            p = out["cls"][b].softmax(-1)
            sc, cls = p[:, :2].max(-1)
            keep = sc > thr
            qs = torch.nonzero(keep).squeeze(1)
            qcls = cls[qs] + 5
            dets = [(float(out["box"][b, q, 0]), float(out["box"][b, q, 1]), int(k), float(sc[q])) for q, k in zip(qs, qcls)]
            bx = out["box"][b, qs]
            boxes_p = [(float(r[0]), float(r[1]), float(r[2]), float(r[3].exp()), float(r[4].exp()), float(r[5].exp()),
                        float(torch.atan2(r[6], r[7])), int(k)) for r, k in zip(bx, qcls)]
            if len(qs) and thing.any():
                v = torch.nonzero(thing, as_tuple=True)
                vc = sb[v]
                if model.masks:
                    e = out["vemb"][b][:, v[0], v[1], v[2]]               # (E, n)
                    s = torch.einsum("en,qe->nq", e, out["qemb"][b, qs])
                    s[vc[:, None] != qcls[None]] = -1e9
                    best = s.argmax(1)
                    okv = s.gather(1, best[:, None])[:, 0] > -1e8
                else:                                                     # late fusion: inside box, else nearest
                    pts = cent[v]
                    inside = torch.stack([soft_box(out["box"][b, q], pts, tau=1e-3) > 0.5 for q in qs], 1)
                    dist = torch.cdist(pts[:, :2], out["box"][b, qs, :2])
                    s = torch.where(inside, 100 + sc[qs][None], -dist)
                    s[vc[:, None] != qcls[None]] = -1e9
                    best = s.argmax(1)
                    sbest = s.gather(1, best[:, None])[:, 0]
                    okv = (sbest > 50) | ((sbest > -1.5) & (sbest < 50))
                ins[v[0][okv], v[1][okv], v[2][okv]] = best[okv] + 1
        res.append(dict(sem=sb.numpy(), inst=ins.numpy(), dets=dets, boxes=boxes_p))
    return res


VARIANTS = {
    "occ_center": "Bottom-up: occupancy + centre heatmap + offsets (Panoptic-FlashOcc style)",
    "separate": "Separate decoding, late fusion (queries read O, O never reads D)",
    "pado_nointer": "PaDO heads + alignment, no query interaction, no tokens",
    "pado_notok": "PaDO without interaction tokens",
    "pado_noalign": "PaDO without the alignment loss",
    "pado": "PaDO (joint queries + interaction tokens + alignment loss)",
}
