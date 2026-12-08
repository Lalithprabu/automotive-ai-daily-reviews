"""PyTorch core of a toy UniCORN: one model that FORECASTS 4D occupancy + flow and ANSWERS future-oriented
questions, from history-only (camera-lifted) observations.

UniCORN (Yang, Zhong, Xu, Chen, Wang, Chau; arXiv 2612.05416, project page metarobo.github.io/UniCORN):
    multi-view images -> lifted to voxels, aligned to the current ego frame -> temporal fusion -> 3D-aware BEV
    -> SEMANTIC-GUIDED INTERACTION: the text selects query-relevant visual tokens, cross-attention restores
       global context, 625 compact BEV tokens enter a shared 7B LLM
    -> the LLM answers (CoT + answer) AND its features are projected back into voxel space to refine future
       occupancy and flow. Three-stage training aligns perception, interaction and the LLM.

Toy mapping (my construction; sizes chosen to train on 2 CPUs):
    BEVEncoder        per-frame conv stem on (C=5, 48, 48) lifted evidence, temporal fusion over 4 frames,
                      -> fused BEV map F (B, d, 24, 24) and N = 12 x 12 = 144 BEV tokens V (B, N, d)
    OccHead           F (+ projected LLM features) -> occupancy logits for 5 frames x {GMO, GSO} and
                      forward flow for 4 frames, at 48 x 48
    SemanticGuidedInteraction
                      text query q -> relevance s_i = <W_q q, W_k v_i> / sqrt(d); keep the top-k tokens
                      (straight-through gate so the scores learn), then the k selected tokens cross-attend to ALL
                      N tokens ("restores global context") -> k compact tokens (B, k, d)
    SharedLLM         a small Transformer over [k visual tokens ; text tokens ; ANS token] (the shared "LLM");
                      ANS -> answer logits; visual outputs are scattered back to their BEV cells (the
                      "projection back into voxel space") and refine the occupancy forecast
    Prompts           occupancy forecasting uses the single task token OCC; QA uses the question tokens

Shapes: B batch, H = 4 history frames, C = 5 evidence channels, G = 48 grid, d model width, N = 144 BEV tokens,
        k selected tokens (36), L = 5 text tokens, A = 8 answer classes.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .qa import ANSWERS, QLEN, VALID, VOCAB, TOK, TYPES
from .sim import FUT, G, HIST, OBS_CH

N_SIDE = 12                      # BEV token grid (12 x 12 = 144 tokens)


def _valid_mask():
    """(n_types, A) bool: which answers are legal for each question type (multiple-choice style)."""
    m = torch.zeros(len(TYPES), len(ANSWERS), dtype=torch.bool)
    for i, t in enumerate(TYPES):
        m[i, VALID[t]] = True
    return m


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(c, c, 3, 1, 1), nn.Conv2d(c, c, 3, 1, 1)
        self.n1, self.n2 = nn.GroupNorm(8, c), nn.GroupNorm(8, c)

    def forward(self, x):
        return x + self.n2(self.c2(F.gelu(self.n1(self.c1(x)))))


class BEVEncoder(nn.Module):
    """(B, H, C, G, G) lifted evidence -> F (B, d, G/2, G/2) and BEV tokens V (B, N, d)."""

    def __init__(self, d=64, hist=HIST):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(OBS_CH, 16, 4, 2, 1), nn.GELU(),          # per frame, 48 -> 24
                                  nn.Conv2d(16, 24, 3, 1, 1), nn.GELU())
        self.fuse = nn.Sequential(nn.Conv2d(24 * hist, d, 3, 1, 1), nn.GroupNorm(8, d), nn.GELU(),
                                  ResBlock(d))                                       # temporal fusion
        self.tok = nn.Conv2d(d, d, 3, 2, 1)                                          # 24 -> 12
        self.pos = nn.Parameter(torch.randn(1, N_SIDE * N_SIDE, d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, obs):
        B, H = obs.shape[:2]
        x = self.stem(obs.flatten(0, 1))                                             # (B*H, 24, 24, 24)
        x = x.view(B, H * 24, *x.shape[-2:])                                         # frames stacked as channels
        Fm = self.fuse(x)                                                            # (B, d, 24, 24)
        V = self.tok(Fm).flatten(2).transpose(1, 2)                                  # (B, 144, d)
        return Fm, self.norm(V + self.pos)


class OccHead(nn.Module):
    """F (B, d, 24, 24) [+ refinement R (B, d, 12, 12)] -> occ logits (B, 5, 2, G, G), flow (B, 4, 2, G, G)."""

    def __init__(self, d=64, n_occ=FUT + 1, n_flow=FUT):
        super().__init__()
        self.n_occ, self.n_flow = n_occ, n_flow
        self.ref = nn.Sequential(nn.Conv2d(d, d, 3, 1, 1), nn.GELU(), nn.Conv2d(d, d, 1))
        nn.init.zeros_(self.ref[-1].weight)                                          # starts as "no refinement"
        nn.init.zeros_(self.ref[-1].bias)
        self.body = nn.Sequential(ResBlock(d), nn.ConvTranspose2d(d, 32, 2, 2), nn.GELU(),   # 24 -> 48
                                  nn.Conv2d(32, 32, 3, 1, 1), nn.GELU())
        self.occ = nn.Conv2d(32, n_occ * 2, 1)
        self.flow = nn.Conv2d(32, n_flow * 2, 1)

    def forward(self, Fm, R=None):
        if R is not None:
            Fm = Fm + self.ref(F.interpolate(R, size=Fm.shape[-2:], mode="nearest"))
        h = self.body(Fm)
        B = h.shape[0]
        return self.occ(h).view(B, self.n_occ, 2, G, G), self.flow(h).view(B, self.n_flow, 2, G, G)


class SemanticGuidedInteraction(nn.Module):
    """Text-guided token selection + global-context cross-attention.

        q   = mean over non-pad text tokens                            (B, d)
        s_i = (W_q q) . (W_k v_i) / sqrt(d)                            (B, N)   relevance of BEV token i
        idx = top-k(s)                                                 (B, k)
        z   = v_idx * exp(log g - stopgrad(log g)), g = sigmoid(s_idx)  forward = v_idx, backward reaches s
        z   = z + CrossAttn(z, V, V)       (selected tokens read the whole BEV: restores global context)
        z   = z + MLP(z)                                               (B, k, d)
    """

    def __init__(self, d=64, k=36, heads=4):
        super().__init__()
        self.k = k
        self.wq, self.wk = nn.Linear(d, d), nn.Linear(d, d)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, V, T, tmask):
        valid = (~tmask).float().unsqueeze(-1)                                       # (B, L, 1)
        q = (T * valid).sum(1) / valid.sum(1).clamp_min(1)                           # (B, d)
        s = torch.einsum("bd,bnd->bn", self.wq(q), self.wk(V)) / math.sqrt(V.shape[-1])   # (B, N)
        sv, idx = s.topk(self.k, dim=1)                                              # (B, k)
        z = torch.gather(V, 1, idx.unsqueeze(-1).expand(-1, -1, V.shape[-1]))       # (B, k, d)
        lg = F.logsigmoid(sv).unsqueeze(-1)                                          # log g, g = sigmoid(s)
        z = z * torch.exp(lg - lg.detach())                    # straight-through gate: forward x1, d/ds = 1 - g
        h = self.n1(z)
        z = z + self.xattn(h, self.n2(V), self.n2(V), need_weights=False)[0]
        z = z + self.mlp(self.n3(z))
        return z, idx, s


class PooledTokens(nn.Module):
    """Ablation 'w/o interaction': text-agnostic compression, 12 x 12 tokens -> 6 x 6 = 36 by 2 x 2 average."""

    def __init__(self, d=64):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

    def forward(self, V, T, tmask):
        B, N, d = V.shape
        x = V.transpose(1, 2).reshape(B, d, N_SIDE, N_SIDE)
        z = F.avg_pool2d(x, 2).flatten(2).transpose(1, 2)                           # (B, 36, d)
        return z + self.mlp(z), None, None


class SharedLLM(nn.Module):
    """Small pre-norm Transformer over [visual tokens ; text tokens ; ANS] with segment embeddings."""

    def __init__(self, d=64, layers=3, heads=4):
        super().__init__()
        self.seg = nn.Parameter(torch.randn(3, d) * 0.02)                            # visual / text / answer
        self.ans = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, Z, T, tmask):
        B, k, _ = Z.shape
        x = torch.cat([Z + self.seg[0], T + self.seg[1], self.ans.expand(B, -1, -1) + self.seg[2]], 1)
        pad = torch.cat([torch.zeros(B, k, dtype=torch.bool, device=Z.device), tmask,
                         torch.zeros(B, 1, dtype=torch.bool, device=Z.device)], 1)
        y = self.norm(self.tf(x, src_key_padding_mask=pad))
        return y[:, :k], y[:, -1]                                                    # visual outputs, ANS


class UniCORNLite(nn.Module):
    """Unified 4D occupancy forecasting + future-oriented QA.

    interaction: "sgi" (semantic-guided interaction, the paper's module) | "pool" (ablation w/o interaction)
    llm_occ:     True  -> LLM features refine the occupancy forecast (the paper's projection back to voxels)
                 False -> the occupancy head sees only the BEV features (an OCFNet-like forecaster)
    """

    def __init__(self, d=48, k=36, layers=3, interaction="sgi", llm_occ=True):
        super().__init__()
        self.enc = BEVEncoder(d)
        self.occ_head = OccHead(d)
        self.emb = nn.Embedding(len(VOCAB), d)
        self.tpos = nn.Parameter(torch.randn(1, QLEN, d) * 0.02)
        self.inter = SemanticGuidedInteraction(d, k) if interaction == "sgi" else PooledTokens(d)
        self.llm = SharedLLM(d, layers)
        self.back = nn.Linear(d, d)                                                  # LLM -> voxel features
        self.glob = nn.Linear(d, d)
        self.ans_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(ANSWERS)))
        self.register_buffer("valid", _valid_mask(), persistent=False)
        self.interaction, self.llm_occ, self.d = interaction, llm_occ, d

    def _reason(self, V, q_tok):
        """Run interaction + shared LLM for a prompt. Returns visual outputs, ANS vector, token idx, scores."""
        tmask = q_tok == TOK["PAD"]
        T = self.emb(q_tok) + self.tpos
        Z, idx, s = self.inter(V, T, tmask)
        Zo, a = self.llm(Z, T, tmask)
        return Zo, a, idx, s

    def _to_voxels(self, Zo, a, idx):
        """Scatter the LLM's visual outputs back to their BEV token cells -> R (B, d, 12, 12)."""
        B, k, d = Zo.shape
        vals = self.back(Zo)
        if idx is None:                                                              # pooled tokens: 6x6 -> 12x12
            R = vals.transpose(1, 2).reshape(B, d, N_SIDE // 2, N_SIDE // 2)
            R = F.interpolate(R, scale_factor=2, mode="nearest")
        else:
            R = Zo.new_zeros(B, N_SIDE * N_SIDE, d).scatter(1, idx.unsqueeze(-1).expand(-1, -1, d), vals)
            R = R.transpose(1, 2).reshape(B, d, N_SIDE, N_SIDE)
        return R + self.glob(a)[:, :, None, None]

    def forward(self, obs, q_tok=None, q_type=None, occ=True):
        """obs (B, H, C, G, G); q_tok (B, L) question tokens or None; q_type (B,) index into TYPES.
        Returns dict with occ (B, 5, 2, G, G) logits, flow (B, 4, 2, G, G), ans (B, A) masked logits,
        sel (B, k) token indices selected for the question, sel_occ (B, k) for the OCC prompt."""
        Fm, V = self.enc(obs)
        out = {}
        if occ:
            R = None
            if self.llm_occ:
                prompt = torch.full((obs.shape[0], QLEN), TOK["PAD"], dtype=torch.long, device=obs.device)
                prompt[:, 0] = TOK["OCC"]
                Zo, a, idx, _ = self._reason(V, prompt)
                R = self._to_voxels(Zo, a, idx)
                out["sel_occ"] = idx
            out["occ"], out["flow"] = self.occ_head(Fm, R)
        if q_tok is not None:
            Zo, a, idx, s = self._reason(V, q_tok)
            logits = self.ans_head(a)
            out["ans"] = logits.masked_fill(~self.valid[q_type], -1e4)
            out["sel"], out["scores"] = idx, s
        return out


def occ_loss(out, gmo, gso, flow, w_gmo=4.0, w_flow=0.1):
    """BCE over 5 frames x {GMO, GSO} (GMO positives up-weighted; they are ~4 % of cells) + L1 flow on GMO cells."""
    tgt = torch.stack([gmo, gso], 2).float()                                         # (B, 5, 2, G, G)
    pw = torch.tensor([w_gmo, 1.0], device=tgt.device).view(1, 1, 2, 1, 1)
    l_occ = F.binary_cross_entropy_with_logits(out["occ"], tgt, pos_weight=pw)
    m = gmo[:, :FUT].unsqueeze(2).float()                                            # (B, 4, 1, G, G)
    l_flow = ((out["flow"] - flow).abs() * m).sum() / m.sum().clamp_min(1) / 2
    return l_occ + w_flow * l_flow, l_occ.item(), l_flow.item()
