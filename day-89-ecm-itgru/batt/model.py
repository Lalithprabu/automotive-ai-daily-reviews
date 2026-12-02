"""PyTorch core: physics-guided iTransformer + GRU temperature forecaster with LoRA online adaptation.

Toy re-implementation from the ABSTRACT of arXiv 2611.41213 (Khoa Tran, Phone Wai Yan Moe, Tri Le, "An Adaptive
Physics-Guided Framework for Lithium-Ion Battery Temperature Forecasting", 30 Nov 2026). The abstract names the
ingredients: second-order ECM with hysteresis + EKF state estimates, an inverted Transformer (iTransformer) for
inter-variable dependencies, a GRU for temporal dynamics, and LoRA for online adaptation from previously observed
temperature targets. Everything else (sizes, fusion, decoder, future-load inputs, losses) is MY design.
"ECM-iTGRU" is my name for it; the paper's model name may differ.

Shapes (B batch, Vp past variates, L lookback steps @ 1 s, Vf future covariates, H horizon steps @ 1 s,
        K = H / BLOCK forecast points):
    past    (B, Vp, L)   e.g. I, V, Ts - Ts_now, Ts, Ta - Ts_now, z_hat, V1_hat, V2_hat, h_hat, q_hat (normalised)
    future  (B, Vf, H)   known load plan: I, I^2, Ta - Ts_now (normalised)
    output  (B, K)       Ts(t0 + BLOCK*k) - Ts(t0) in degC, k = 1..K
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = 5        # s per decoder step (horizon 300 s -> 60 steps; 10 s, 100 s, 300 s are steps 2, 20, 60)


class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B (A x).  W, b frozen during online adaptation; only A, B train.
    B starts at zero, so a fresh adapter leaves the offline model unchanged (Hu et al., 2021)."""

    def __init__(self, d_in, d_out, r=4, alpha=4.0):
        super().__init__()
        self.base = nn.Linear(d_in, d_out)
        self.A = nn.Parameter(torch.zeros(r, d_in))
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.scale = alpha / r
        self.lora_on = False
        self.reset_lora()

    def reset_lora(self):
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        y = self.base(x)
        if self.lora_on:
            y = y + self.scale * F.linear(F.linear(x, self.A), self.B)
        return y


class InvertedEncoder(nn.Module):
    """iTransformer block: every VARIATE's whole series becomes one token (Linear L -> d), and self-attention runs
    ACROSS variates. Attention weights are therefore inter-variable dependencies (e.g. current^2 -> heat -> Ts),
    not time-step correlations as in a vanilla Transformer."""

    def __init__(self, n_past, n_fut, L, H, d=64, heads=4, layers=2, r=4):
        super().__init__()
        self.emb_past = LoRALinear(L, d, r)                          # (B, Vp, L) -> (B, Vp, d)
        self.emb_fut = LoRALinear(H, d, r)                           # (B, Vf, H) -> (B, Vf, d)
        self.var_id = nn.Parameter(torch.randn(n_past + n_fut, d) * 0.02)   # which variate is which
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.05, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, past, fut):
        tok = torch.cat([self.emb_past(past), self.emb_fut(fut)], 1) + self.var_id   # (B, Vp+Vf, d)
        tok = self.norm(self.enc(tok))                                               # (B, Vp+Vf, d)
        return tok


class ECMiTGRU(nn.Module):
    """Physics-guided fusion forecaster.

        iTransformer over variate tokens  ->  pooled inter-variable summary  s_itr  (B, d)
        GRU over the block-averaged lookback ->  temporal state              s_gru  (B, d)
        h0 = tanh(W_f [s_itr, s_gru])                                                   (B, d)
        decoder GRU over the future load plan (one step per BLOCK s), started from h0  (B, K, d)
        dT_k = head(.) ;  Ts(t0 + BLOCK k) - Ts(t0) = sigma_y * sum_{j<=k} dT_j            (B, K)

    The cumulative sum makes the forecast a continuous path from the last measured temperature (zero at k = 0),
    so the 10 s point cannot jump. variant: 'full' | 'gru' (no iTransformer) | 'itr' (iTransformer + linear head).
    """

    def __init__(self, n_past, n_fut, L=300, H=300, d=64, variant="full", r=4, y_scale=1.0):
        super().__init__()
        self.variant, self.K, self.Lb = variant, H // BLOCK, L // BLOCK
        self.register_buffer("y_scale", torch.tensor(float(y_scale)))
        if variant in ("full", "itr"):
            self.itr = InvertedEncoder(n_past, n_fut, L, H, d, r=r)
        if variant in ("full", "gru"):
            self.gru_enc = nn.GRU(n_past, d, batch_first=True)
            self.gru_dec = nn.GRU(n_fut, d, batch_first=True)
            self.fuse = LoRALinear(2 * d if variant == "full" else d, d, r)
            self.head = LoRALinear(d, 1, r)
        else:                                                         # 'itr': iTransformer-style direct head
            self.head = LoRALinear(2 * d, self.K, r)

    @staticmethod
    def blocks(x, b):                                                 # (B, V, T) -> (B, T/b, V) block means
        B, V, T = x.shape
        return x.reshape(B, V, T // b, b).mean(-1).transpose(1, 2)

    def forward(self, past, fut):
        if self.variant in ("full", "itr"):
            tok = self.itr(past, fut)                                 # (B, Vp+Vf, d)
            # pool: mean over all variate tokens + the temperature token (index 2 = Ts - Ts_now)
            s_itr = torch.cat([tok.mean(1), tok[:, 2]], -1)          # (B, 2d)
        if self.variant == "itr":
            dT = self.head(s_itr)                                     # (B, K)
        else:
            _, hg = self.gru_enc(self.blocks(past, BLOCK))            # hg (1, B, d)
            s_gru = hg[0]
            z = torch.cat([s_itr[:, : s_gru.shape[1]], s_gru], -1) if self.variant == "full" else s_gru
            h0 = torch.tanh(self.fuse(z)).unsqueeze(0)                # (1, B, d)
            out, _ = self.gru_dec(self.blocks(fut, BLOCK), h0)        # (B, K, d)
            dT = self.head(out).squeeze(-1)                           # (B, K)
        return self.y_scale * torch.cumsum(dT, -1)                    # (B, K) degC relative to Ts(t0)

    # ---------------------------------------------------------------- LoRA helpers
    def lora_layers(self):
        return [m for m in self.modules() if isinstance(m, LoRALinear)]

    def enable_lora(self, on=True, reset=True):
        """Freeze every offline weight; switch adapters on (fresh B = 0 if reset). Returns the trainable params."""
        for p in self.parameters():
            p.requires_grad_(False)
        params = []
        for m in self.lora_layers():
            m.lora_on = on
            if reset:
                m.reset_lora()
            m.A.requires_grad_(on)
            m.B.requires_grad_(on)
            params += [m.A, m.B]
        return params


def masked_mse(pred, y, mask=None):
    if mask is None:
        return ((pred - y) ** 2).mean()
    return (((pred - y) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)
