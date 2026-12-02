# Day 89 - ECM-iTGRU: forecasting Li-ion battery temperature 10 / 100 / 300 s ahead

A toy re-implementation of the core idea in **"An Adaptive Physics-Guided Framework for Lithium-Ion Battery
Temperature Forecasting"** (Khoa Tran, Phone Wai Yan Moe, Tri Le), [arXiv 2611.41213](https://arxiv.org/abs/2611.41213),
30 Nov 2026. I rebuilt it from the **abstract only**, on **synthetic** cells. "ECM-iTGRU" is my name for it.
See [SOURCING.md](SOURCING.md).

![simulation](assets/ecm_itgru_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Surface-temperature forecasting has to capture operating history, inter-variable dependencies and cell-to-cell
  variation.
* A **second-order equivalent circuit model (ECM) with hysteresis + an extended Kalman filter (EKF)** estimates
  SOC, polarisation voltages and the hysteresis state.
* An **inverted Transformer (iTransformer)** and a **GRU** model inter-variable dependencies and temporal dynamics.
* **LoRA** gives parameter-efficient **online adaptation** using only previously observed temperature targets.
* Two experimental datasets (LCO and NMC cells), several loading profiles, ambient 5-45 °C. RMSE **0.0491 / 0.1703 /
  0.5867 °C (LCO)** and **0.0065 / 0.1037 / 0.2556 °C (NMC)** at 10 / 100 / 300 s; significantly better than the
  learned baselines at every horizon on LCO, and only at 10 s on NMC.

## Folder structure
```
day-89-ecm-itgru/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / config.yaml / requirements.txt
├── batt/
│   ├── sim.py         # cell simulator (2nd-order ECM + hysteresis, 2-node thermal), loads, aging, EKF, physics baseline
│   └── model.py       # PyTorch core: LoRALinear, InvertedEncoder (iTransformer), ECMiTGRU, masked loss
├── train.py           # --run data | offline training (variants full / gru / itr, features ecm / raw, load plan / none)
├── tune_lora.py       # picks the online-LoRA learning rate on separate AGED validation cells
├── evaluate.py        # aged held-out test cells: offline models, baselines, causal online LoRA, bootstrap CIs
├── eval_indist.py     # same models on fresh HEALTHY cells (does the physics help before aging?)
├── simulate.py        # OpenCV "AI in action": live forecasts while the LoRA adapters learn the cell
├── make_diagram.py    # assets/architecture.png
├── run_all.sh         # everything used here (2 CPUs, ~1 h 15 min)
├── tests/test_ecm_itgru.py   # 9 tests (shapes, LoRA identity + frozen base, masked loss, simulator, EKF ...)
├── results/           # summary.json, RESULTS.md, clips.json, lora_tuning_*.json, logs/, ckpt/ (26 checkpoints)
└── assets/            # ecm_itgru_simulation.gif / .mp4 / still.png / architecture.png
```

## Run
```bash
pip install -r requirements.txt
python train.py --run data                                   # ~10 s: simulate + EKF, both chemistries
python train.py --chem lco --variant full --feats ecm --seed 0   # ~3.5 CPU-min (20 epochs)
python tune_lora.py --chem lco && python tune_lora.py --chem nmc  # ~2 min each
python evaluate.py && python eval_indist.py                  # ~10 min
python simulate.py --out assets/ecm_itgru_simulation.gif --mp4 assets/ecm_itgru_simulation.mp4   # ~35 s (--show to watch)
pytest -q tests
```

## The toy setup (all my construction)
* **Cells:** an LCO-like and an NMC-like chemistry. Truth = second-order ECM with one-state hysteresis and
  Arrhenius resistances, coupled to a two-node (core / surface) lumped thermal model with Bernardi heat
  (irreversible + entropic). Per-cell variation in capacity, resistances, cooling, heat capacities and entropic
  coefficient. Train 24 cells, val 6 (both healthy); **test 10 AGED cells** (resistance +10-45%, capacity −3-12%);
  a separate 6 aged "valaged" cells only to pick the LoRA learning rate. Two one-hour profiles per cell at 1 Hz.
* **Loads:** random drive cycles (OU noise, pulses to 3C, regen), CC charge and discharge, rests; ambient 5-45 °C
  with a slow drift.
* **Sensors:** I (0.01 A), V (2 mV), Ts (0.01 °C), Ta known. The core temperature is never observed.
* **EKF:** on [SOC, V1, V2, h] with the chemistry's **nominal** parameters and a wrong initial SOC. It also outputs
  an estimated heat q. On aged cells its estimates are biased (e.g. SOC 0.16 vs true 0.23 in the clip).
* **Inputs:** 300 s lookback of 10 channels (I, V, Ts − Ts_now, Ts, Ta − Ts_now, SOC, V1, V2, h, q from the EKF),
  plus a **known 300 s load plan** (I, I², Ta − Ts_now). The abstract does not say whether the paper's model sees
  future load; I assume a planned route, and test without it.
* **Output:** Ts(t0 + 5k) − Ts(t0), k = 1..60, as a cumulative sum of per-step increments. Errors are measured
  against the TRUE surface temperature at +10, +100, +300 s, forecast origins every 10 s.
* **Training:** per-horizon standardised MSE, AdamW + one-cycle (2e-3), 20 epochs, best validation epoch kept,
  3 seeds.
* **Online LoRA:** rank 4 on the variate embeddings, the fusion layer and the head (3,940 trainable weights, 2.7%),
  base frozen. Fresh adapters per test cell, carried across its two profiles. Every 60 s: 3 Adam steps (lr 1e-3)
  on 48 recent + 16 older windows, with the loss masked to forecast points already observed. Strictly causal.
* **Baselines:** persistence; the nominal ECM + thermal model rolled forward with the same known load (core
  initialised from the measured surface slope); iTransformer only; GRU only; the same network on raw signals.

## Results: aged held-out cells (10 per chemistry x 2 hours; RMSE °C; mean of 3 seeds)
Full tables with seed sd, per-seed rows and CIs: [results/RESULTS.md](results/RESULTS.md).

| Model | LCO 10 s | LCO 100 s | LCO 300 s | NMC 10 s | NMC 100 s | NMC 300 s |
|---|---|---|---|---|---|---|
| Persistence | 0.074 | 0.641 | 1.571 | 0.058 | 0.508 | 1.239 |
| Physics only (nominal ECM + 2-node thermal) | 0.025 | 0.225 | 0.525 | 0.020 | 0.221 | 0.501 |
| iTransformer only (+ECM/EKF) | 0.020 | 0.201 | 0.565 | 0.018 | 0.183 | 0.503 |
| GRU only (+ECM/EKF), 33k params | 0.020 | 0.114 | 0.316 | 0.023 | 0.140 | 0.350 |
| iTransformer+GRU, raw signals | 0.017 | 0.113 | 0.315 | 0.014 | 0.097 | 0.266 |
| ECM-iTGRU offline | 0.020 | 0.132 | 0.338 | 0.023 | 0.168 | 0.410 |
| iTransformer+GRU, raw signals + LoRA | 0.016 | 0.104 | 0.320 | 0.014 | 0.084 | 0.243 |
| **ECM-iTGRU + online LoRA** | 0.017 | 0.100 | 0.285 | 0.016 | 0.111 | 0.293 |
| ECM-iTGRU offline, no load plan (1 seed) | 0.026 | 0.407 | 1.239 | 0.027 | 0.298 | 0.911 |

Paired 300 s differences (95% bootstrap CI over the 10 test cells): ECM-iTGRU + LoRA minus offline = −0.053
(−0.121..+0.007) LCO, −0.117 (−0.174..−0.047) NMC. Minus physics-only: −0.239 (−0.369..−0.073) LCO. Minus raw +
LoRA on NMC: **+0.050 (+0.003..+0.091)**, i.e. raw + LoRA is better there. ECM offline minus raw offline on NMC:
**+0.143 (+0.034..+0.236)**.

## Results: fresh healthy cells (same distribution as training; offline models)

| Model (healthy cells, offline) | LCO 300 s | NMC 300 s |
|---|---|---|
| Persistence | 1.577 | 0.918 |
| Physics only (nominal ECM + 2-node thermal) | 0.302 | 0.121 |
| iTransformer only (+ECM/EKF) | 0.587 | 0.351 |
| GRU only (+ECM/EKF), 33k params | 0.263 | 0.141 |
| iTransformer+GRU, raw signals | 0.317 | 0.188 |
| ECM-iTGRU offline | 0.244 | 0.145 |

ECM/EKF channels minus raw signals at 300 s: −0.073 (−0.108..−0.038) LCO, −0.043 (−0.069..−0.020) NMC: about −23%
in both chemistries.

| Claim | This toy |
|---|---|
| ECM + EKF physics states improve the forecast | **On healthy cells, yes:** −23% 300 s error in both chemistries. **On aged cells, no:** the EKF runs on nominal parameters, its states drift, and the offline model gets worse than the raw-signal one (NMC 0.41 vs 0.27 °C) |
| iTransformer + GRU capture inter-variable and temporal dynamics | **The GRU does the work here.** A GRU alone (33k params, 4.5x smaller) matches or beats the fusion; the iTransformer alone is far worse at 100-300 s (0.57 °C LCO) |
| LoRA online adaptation from observed temperatures | **Reproduced:** with 2.7% of the weights it cuts aged-cell error (NMC 0.41 → 0.29 °C, LCO 0.34 → 0.29; the LCO 300 s CI touches zero). It helps most after the first 10 minutes on a new cell |
| 0.0491 / 0.1703 / 0.5867 °C (LCO), 0.0065 / 0.1037 / 0.2556 °C (NMC) | **Not comparable:** different, synthetic cells. Mine: 0.017 / 0.100 / 0.285 (LCO), 0.016 / 0.111 / 0.293 (NMC), but with a known load plan. My 10 s floor is set by 0.01 °C sensor noise; the paper's NMC 0.0065 °C is below that |
| Better than learned baselines at every horizon (LCO), only at 10 s (NMC) | **Echoed, loosely:** best at 100 and 300 s on LCO; on NMC a learned baseline (raw + LoRA) wins at every horizon |

### Reading it honestly
* **The physics features are only as good as the physics parameters.** They carry the cell's aging straight into
  the model. Online adaptation fixes most of that, but a per-cell EKF (or adaptive parameters) is the obvious fix.
* **The known load plan is doing a lot of work.** Without it, 300 s error is 1.24 / 0.91 °C, close to persistence.
  Five minutes of future current is available on a planned route or a test bench, not in general.
* **Pure physics is a strong baseline.** On healthy NMC cells it wins at 300 s (0.12 °C), because there the nominal
  parameters are close to the truth.
* **The iTransformer adds little in this toy.** My cells have 10 channels with mostly simple couplings; real packs,
  with many sensors per module, may favour it more.
* **Toy limits:** synthetic single cells (no pack, no cell-to-cell heat transfer), my own aging model, Gaussian sensor
  noise, one EKF tuning, 3 seeds, CPU training, abstract only. The LoRA learning rate was picked on separate aged
  validation cells (best mean 300 s RMSE over both chemistries), never on the test cells.
* **Clip choice:** scene 1 is a random test cell's first hour (adapters start at zero; LoRA 0.39 vs raw 0.57 °C);
  scene 2 is the largest temperature swing in the test set (same cell's second hour); there the raw-signal net
  wins, 0.31 vs 0.34 °C.

## Core module (`batt/model.py`)

```python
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
```

(sim.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo.)
