"""PyTorch core of a toy "Look or Wait": dispersion-gated sensor acquisition for stochastic driving planners.

Look or Wait (Kokenoz, Domeke, Salas, Cheng, Pese, Li; arXiv 2612.04672, abstract):
    * a driving VLA commits to a trajectory with no built-in signal that its sensors are insufficient
    * its own SAMPLING DISPERSION, measured before acting, says when to LOOK (turn on more cameras) or WAIT (defer)
    * split-half dispersion predicts plan error (rho = +0.33 on 768 held-out scenes, forward camera only); camera gain
      grows from +0.58 m to +1.49 m across dispersion quartiles; a calibrated threshold turns cameras on for 30 % of
      frames and captures 43 % of the benefit; deferral closes 43 % of the oracle risk-coverage gap; one tele camera
      closes 86 % of the late-horizon gap, two side cameras 34 %; it replicates on a truncated-diffusion planner where
      dispersion beats the planner's own mode-based uncertainty

Toy mapping (my construction; sizes chosen to train on 2 CPUs):
    SceneEncoder     ego/map/sensor-flag token (9) + up to 16 perceived agent tokens (7) -> Transformer -> context
    VLALite          AUTOREGRESSIVE trajectory decoder, the stand-in for a driving VLA: 12 discrete tokens
                     (y_1, x_1, ..., y_6, x_6), y in 181 bins of 0.25 m (0..45 m), x in 19 bins (-4..0.5 m),
                     sampled one token at a time at temperature 1. Its "own" uncertainty = mean token entropy.
    TruncDiffLite    truncated-diffusion planner (DiffusionDrive-style): 20 k-means anchors + a score head; sample an
                     anchor ~ softmax(scores), add truncated noise, denoise in 2 steps. Its own uncertainty =
                     MODE-BASED: 1 - max softmax(scores).
    split_half       draw 2n samples; DISPERSION from half A = mean_i mean_t |s_i(t) - mean_A(t)|; the EXECUTED plan is
                     the medoid of half B. Dispersion never sees the samples it is scored against, so a
                     correlation with plan error cannot be an order-statistics artefact of reusing the same draws.
    gate             look = dispersion > tau, tau calibrated on validation to a target camera-on rate (30 %)

Shapes: B batch, N = 16 agent slots, K = 2n samples, T = 6 waypoints (0.5 ... 3 s), d = 96 model width.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import F_AG, F_EGO, N_AG

Y_BINS, Y_RES = 181, 0.25                     # y = bin * 0.25 m, 0 ... 45 m
X_BINS, X_RES, X_MIN = 19, 0.25, -4.0         # x = -4 + bin * 0.25 m
T_STEPS = 6
SCALE = torch.tensor([2.0, 20.0])             # trajectory normalisation (x / 2 m, y / 20 m) for the diffusion planner


# ============================================================================================= encoder
class SceneEncoder(nn.Module):
    """[ego token ; agent tokens] -> (B, 1 + N, d) context and its key-padding mask (True = pad)."""

    def __init__(self, d=96, layers=2, heads=4):
        super().__init__()
        self.ego = nn.Sequential(nn.Linear(F_EGO, d), nn.GELU(), nn.Linear(d, d))
        self.ag = nn.Sequential(nn.Linear(F_AG, d), nn.GELU(), nn.Linear(d, d))
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)

    def forward(self, tok, msk, ego):
        """tok (B, N, 7), msk (B, N) bool (True = real agent), ego (B, 9)."""
        x = torch.cat([self.ego(ego).unsqueeze(1), self.ag(tok)], 1)               # (B, 1+N, d)
        pad = torch.cat([torch.zeros_like(msk[:, :1]), ~msk], 1)                    # ego token never padded
        return self.tr(x, src_key_padding_mask=pad), pad


def pool(ctx, pad):
    """(B, 1+N, d) -> (B, 2d): ego-token output and a max-pool over real agents (zeros if none)."""
    m = (~pad[:, 1:]).unsqueeze(-1)
    mx = torch.where(m, ctx[:, 1:], torch.full_like(ctx[:, 1:], -1e4)).max(1).values
    mx = torch.where(m.any(1), mx, torch.zeros_like(mx))
    return torch.cat([ctx[:, 0], mx], -1)


# ============================================================================================= (1) VLA-lite
def traj_to_tokens(P):
    """(B, 6, 2) metres -> (B, 12) long: [y1, x1, y2, x2, ...] with y in [0, 180], x in [0, 18]."""
    yb = (P[..., 1] / Y_RES).round().clamp(0, Y_BINS - 1).long()
    xb = ((P[..., 0] - X_MIN) / X_RES).round().clamp(0, X_BINS - 1).long()
    return torch.stack([yb, xb], -1).flatten(1)


def tokens_to_traj(tk):
    tk = tk.view(*tk.shape[:-1], T_STEPS, 2).float()
    return torch.stack([X_MIN + tk[..., 1] * X_RES, tk[..., 0] * Y_RES], -1)


class VLALite(nn.Module):
    """Autoregressive waypoint-token decoder over the scene context (teacher forcing in training)."""

    def __init__(self, d=96, layers=2, heads=4):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.emb_y = nn.Embedding(Y_BINS, d)
        self.emb_x = nn.Embedding(X_BINS, d)
        self.bos = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, 2 * T_STEPS, d) * 0.02)
        lay = nn.TransformerDecoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(lay, layers)
        self.head_y = nn.Linear(d, Y_BINS)
        self.head_x = nn.Linear(d, X_BINS)
        self.register_buffer("causal", torch.triu(torch.full((2 * T_STEPS, 2 * T_STEPS), float("-inf")), 1))

    def embed(self, tk):
        """(B, L) tokens (L <= 11 already generated) -> (B, L, d); even positions are y tokens, odd are x tokens."""
        if tk.shape[1] == 0:
            return self.bos.new_zeros(tk.shape[0], 0, self.bos.shape[-1])
        out = []
        for j in range(tk.shape[1]):
            out.append(self.emb_y(tk[:, j]) if j % 2 == 0 else self.emb_x(tk[:, j]))
        return torch.stack(out, 1)

    def logits_at(self, h, j):
        return self.head_y(h) if j % 2 == 0 else self.head_x(h)

    def corrupt(self, tgt, p=0.5, sy=3.0, sx=1.0):
        """Teacher-forcing inputs with noise: with prob. p per token, shift it by round(N(0, s)) bins.
        Without this the decoder learns to extrapolate its own prefix (teacher-forced error 0.2 m) and drifts when
        it free-runs (exposure bias: 3.1 m at 3 s). Targets stay clean, so the model must use the scene to correct."""
        tk = tgt.clone()
        hit = torch.rand(tk.shape, device=tk.device) < p
        s = torch.tensor([sy, sx] * T_STEPS, device=tk.device)
        tk = tk + (torch.randn(tk.shape, device=tk.device) * s).round().long() * hit
        lim = torch.tensor([Y_BINS - 1, X_BINS - 1] * T_STEPS, device=tk.device)
        return torch.minimum(tk.clamp(min=0), lim)

    def forward(self, tok, msk, ego, tgt):
        """Teacher forcing. tgt (B, 12) tokens -> list of 12 logits tensors (B, V_j)."""
        ctx, pad = self.enc(tok, msk, ego)
        B = tok.shape[0]
        inp_tk = self.corrupt(tgt) if self.training else tgt
        inp = torch.cat([self.bos.expand(B, -1, -1), self.embed(inp_tk[:, :-1])], 1) + self.pos
        h = self.dec(inp, ctx, tgt_mask=self.causal, memory_key_padding_mask=pad)  # (B, 12, d)
        return [self.logits_at(h[:, j], j) for j in range(2 * T_STEPS)]

    def loss(self, tok, msk, ego, P, smooth=0.6):
        """Cross-entropy against a discretised Gaussian around the true continuous value (ordinal bins)."""
        tgt = traj_to_tokens(P)
        lg = self.forward(tok, msk, ego, tgt)
        cont = torch.stack([P[..., 1] / Y_RES, (P[..., 0] - X_MIN) / X_RES], -1).flatten(1)   # (B, 12) in bins
        tot = 0.0
        for j, l in enumerate(lg):
            V = l.shape[-1]
            grid = torch.arange(V, device=l.device).float()
            q = torch.exp(-0.5 * ((grid[None] - cont[:, j:j + 1]) / smooth) ** 2)
            q = q / q.sum(-1, keepdim=True)
            tot = tot - (q * F.log_softmax(l, -1)).sum(-1).mean()
        return tot / len(lg)

    @torch.no_grad()
    def sample(self, tok, msk, ego, k=16, greedy=False):
        """-> trajectories (B, k, 6, 2) and mean token entropy along each decode (B, k)."""
        ctx, pad = self.enc(tok, msk, ego)
        B = tok.shape[0]
        ctx = ctx.repeat_interleave(k, 0)
        pad = pad.repeat_interleave(k, 0)
        seq = torch.zeros(B * k, 0, dtype=torch.long, device=tok.device)
        ent = torch.zeros(B * k, device=tok.device)
        for j in range(2 * T_STEPS):
            inp = torch.cat([self.bos.expand(B * k, -1, -1), self.embed(seq)], 1) + self.pos[:, :j + 1]
            h = self.dec(inp, ctx, tgt_mask=self.causal[:j + 1, :j + 1], memory_key_padding_mask=pad)[:, -1]
            p = F.softmax(self.logits_at(h, j), -1)
            ent += -(p * torch.log(p + 1e-12)).sum(-1)
            nxt = p.argmax(-1) if greedy else torch.multinomial(p, 1).squeeze(-1)
            seq = torch.cat([seq, nxt[:, None]], 1)
        return tokens_to_traj(seq).view(B, k, T_STEPS, 2), (ent / (2 * T_STEPS)).view(B, k)


# ============================================================================================= (2) TruncDiff-lite
class TruncDiffLite(nn.Module):
    """Anchor scoring + truncated 2-step denoising (sigma 1.0 -> 0.35 in normalised units)."""

    SIGMAS = (1.0, 0.35)

    def __init__(self, anchors, d=96):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.register_buffer("anchors", anchors.float())                             # (M, 6, 2) metres
        M = anchors.shape[0]
        self.a_emb = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        self.score = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.den = nn.Sequential(nn.Linear(2 * d + 12 + 1, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU(),
                                 nn.Linear(2 * d, 12))
        self.M = M

    def norm(self, P):
        return (P / SCALE.to(P.device)).flatten(-2)

    def denorm(self, z):
        return z.view(*z.shape[:-1], T_STEPS, 2) * SCALE.to(z.device)

    def scores(self, c):
        """c (B, 2d) -> anchor logits (B, M)."""
        a = self.a_emb(self.norm(self.anchors))                                       # (M, d)
        B = c.shape[0]
        return self.score(torch.cat([c.unsqueeze(1).expand(-1, self.M, -1), a.unsqueeze(0).expand(B, -1, -1)], -1)
                          ).squeeze(-1)

    def denoise(self, c, z, sigma):
        """Predict the clean normalised trajectory from a noisy one (residual)."""
        s = torch.full_like(z[:, :1], sigma)
        return z + self.den(torch.cat([c, z, s], -1))

    def loss(self, tok, msk, ego, P):
        ctx, pad = self.enc(tok, msk, ego)
        c = pool(ctx, pad)
        zt = self.norm(P)                                                             # (B, 12)
        za = self.norm(self.anchors)                                                  # (M, 12)
        near = torch.cdist(zt, za).argmin(-1)                                         # nearest anchor = mode label
        l_cls = F.cross_entropy(self.scores(c), near)
        x1 = za[near] + self.SIGMAS[0] * torch.randn_like(zt)                         # step 1: noisy anchor
        x2 = zt + self.SIGMAS[1] * torch.randn_like(zt)                               # step 2: lightly noised truth
        l_den = (self.denoise(c, x1, self.SIGMAS[0]) - zt).abs().mean() + \
                (self.denoise(c, x2, self.SIGMAS[1]) - zt).abs().mean()
        return l_cls + l_den

    @torch.no_grad()
    def sample(self, tok, msk, ego, k=16, greedy=False):
        """-> trajectories (B, k, 6, 2) and mode-based uncertainty 1 - max softmax (B,)."""
        ctx, pad = self.enc(tok, msk, ego)
        c = pool(ctx, pad)
        pr = F.softmax(self.scores(c), -1)                                            # (B, M)
        B = c.shape[0]
        idx = pr.argmax(-1, keepdim=True).expand(-1, k) if greedy else torch.multinomial(pr, k, replacement=True)
        cc = c.repeat_interleave(k, 0)
        z = self.norm(self.anchors)[idx.reshape(-1)]
        z = z + (0.0 if greedy else self.SIGMAS[0]) * torch.randn_like(z)
        z = self.denoise(cc, z, self.SIGMAS[0])
        z = z + (0.0 if greedy else self.SIGMAS[1]) * torch.randn_like(z)
        z = self.denoise(cc, z, self.SIGMAS[1])
        return self.denorm(z).view(B, k, T_STEPS, 2), 1.0 - pr.max(-1).values


# ============================================================================================= dispersion + gate
def dispersion(S):
    """S (..., n, 6, 2) -> mean over samples and waypoints of the distance to the sample mean (metres)."""
    return (S - S.mean(-3, keepdim=True)).norm(dim=-1).mean((-1, -2))


def medoid(S):
    """S (B, n, 6, 2) -> (B, 6, 2): the sample with the smallest summed ADE to the others (a real, executable draw)."""
    d = (S.unsqueeze(2) - S.unsqueeze(1)).norm(dim=-1).mean(-1)                      # (B, n, n) pairwise ADE
    i = d.sum(-1).argmin(-1)
    return S[torch.arange(S.shape[0]), i]


def split_half(S):
    """S (B, 2n, 6, 2) -> (dispersion of half A (B,), executed plan = medoid of half B (B, 6, 2))."""
    n = S.shape[1] // 2
    return dispersion(S[:, :n]), medoid(S[:, n:])


def plan_error(P, G):
    """ADE and FDE (late horizon, 3 s) in metres. P, G (B, 6, 2)."""
    d = (P - G).norm(dim=-1)
    return d.mean(-1), d[:, -1]


def calibrate_threshold(disp_val, rate=0.30):
    """tau such that a fraction `rate` of validation frames have dispersion > tau (cameras ON)."""
    return float(torch.quantile(torch.as_tensor(disp_val, dtype=torch.float64), 1.0 - rate))


def gate(disp, tau):
    """True = LOOK (activate the extra cameras for this frame)."""
    return disp > tau
