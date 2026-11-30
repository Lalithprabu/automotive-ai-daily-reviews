# Day 86 - OCTR2A: two roadside cameras -> bird's-eye trajectories -> forecasts

A toy re-implementation of the core ideas in **"OCTR2A: Real-Time RGB-to-BEV Trajectory Projection and Forecasting
at Urban Intersections"** (Emanuele Iacobelli, Simone Teglia, Francesco Pro, Claudia Melis Tonti, Irene Amerini),
[arXiv 2611.24352](https://arxiv.org/abs/2611.24352), listed 19 Nov 2026. I rebuilt it from the **abstract only**,
on a **synthetic** junction with simulated cameras. See [SOURCING.md](SOURCING.md).

![simulation](assets/octr2a_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* BEV trajectories of every agent are reconstructed and predicted **only from paired opposite-corner RGB cameras**.
* The pipeline: **per-view detection → cross-camera matching → transformer BEV projection → GRU forecaster**.
* The stages are **trained in cascade**, mainly with a **soft multi-scale spatial-overlap loss**.
* With 12 observed and 12 predicted frames at 10 Hz, projection-plus-forecasting **ADE/FDE is 0.144/0.140 to
  0.154/0.241 m**, in **real time on one consumer GPU**.
* On ground-truth BEV histories, the forecaster beats the strongest prior methods on SIND by **66.7% ADE / 41.7% FDE**.
* New benchmark: **R3ST++** (Blender, built from SIND trajectories), plus transfer to **TUMTraf-V2X**.

## Folder structure
```
day-86-octr2a/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / config.yaml / requirements.txt
├── octr/
│   ├── sim.py       # junction + IDM traffic + signals, 2 pinhole cameras, simulated detector, IPM, Hungarian matching
│   └── model.py     # PyTorch core: soft_overlap_loss, BEVProjector (transformer), GRUForecaster, OCTR2A, baselines
├── train.py         # --run data | proj (--loss overlap|l2|l1, --views both|A) | fc (--hist proj|gt)
├── evaluate.py      # every stage on the held-out simulation -> results/summary.json, RESULTS.md
├── simulate.py      # OpenCV "AI in action": both camera views, BEV overlay, live error graphs, table
├── make_diagram.py  # assets/architecture.png
├── run_all.sh       # the two training queues used here (2 CPUs, ~55 min)
├── tests/test_octr2a.py   # 10 tests (camera round trip, IPM bias direction, masking, loss bounds, windows ...)
├── results/         # summary.json, RESULTS.md, clips.json, logs/, ckpt/ (18 checkpoints)
└── assets/          # octr2a_simulation.gif / .mp4 / still.png / architecture.png
```

## Run
```bash
pip install -r requirements.txt
python train.py --run data                                  # ~1 min: 3 train / 1 val / 1 test simulations
python train.py --run proj --loss overlap --seed 0          # ~6 CPU-min (4,000 steps)
python train.py --run fc --hist proj --seed 0               # ~6 CPU-min, cascade on the frozen projector
./run_all.sh                                                # everything: 18 runs, ~55 min on 2 CPUs
python evaluate.py                                          # ~1 min
python simulate.py --out assets/octr2a_simulation.gif --mp4 assets/octr2a_simulation.mp4   # ~40 s
pytest -q tests
```

## The toy setup
* **World (my construction):** a 4-way signalised junction (20 s / 3 s / 20 s / 3 s cycle). IDM cars and vans
  go straight or turn; cyclists ride the kerb lane; pedestrians cross on zebras during the other phase. About 21
  agents are in view at a time.
* **Cameras:** two pinholes (1280x720, f = 760 px) on 8 m poles at the SW and NE corners, both aimed at the centre.
* **Detector:** the projected 3-D box with 1.5 px + 2% noise, 3% random misses, occlusion drops (>55% covered →
  dropped with p 0.85) and 4% class flips. Per-camera tracking is perfect.
* **Matching:** Hungarian matching on size-compensated IPM ground points, 3.5 m gate. On the test set, 9.9% of
  paired frames join two different objects. An object left unmatched in both views creates a duplicate track (8,900
  of them). The view-A copy is scored and the duplicates are counted, not scored.
* **Task:** 12 frames (1.2 s) of camera observations → BEV track → 12 future frames (1.2 s), at 10 Hz.
* **Projector (stage 1):** tokens [BEV query | view A | view B]. A view token holds the box, its log size and the
  geometric IPM point. 3 pre-norm transformer layers (d 128); a missing view is masked. Output = mean IPM point +
  learned residual. 0.63 M params.
* **Loss:** `1 - mean_s exp(-d² / 8s²)` for s = 0.25 ... 4 m, the overlap (Bhattacharyya coefficient) of two
  Gaussians. Compared against L2 and L1.
* **Forecaster (stage 2):** a 2-layer GRU (128) on [position, displacement, class] plus a one-shot MLP decoder,
  0.26 M params. **Cascade:** trained on the frozen projector's tracks of the training simulations. **Control:**
  the same GRU trained on perfect tracks.
* **Baselines:** raw IPM, size-compensated IPM, a camera-A-only projector, and constant velocity. Constant
  velocity uses the better of a 4- or 12-frame fit, chosen on test in the baseline's favour.
* 3 seeds for every learned model. CIs: 95%, bootstrap over agents.

## Results (held-out simulation: 501 agents, 92,531 agent-frames, 16,119 windows; 3 seeds)
Full tables: [results/RESULTS.md](results/RESULTS.md).

**Stage 1, BEV projection error (m):**

| Method | mean | median | p90 | wrongly matched pair |
|---|---|---|---|---|
| IPM, mean of both cameras | 1.047 | 0.554 | 2.655 | 0.852 |
| IPM + class-size compensation | 0.572 | 0.355 | 1.279 | 0.853 |
| Transformer, L2 loss | **0.317** | 0.204 | 0.682 | **0.627** |
| Transformer, L1 loss | 0.321 | 0.198 | 0.675 | 0.750 |
| **Transformer, overlap loss (OCTR2A)** | 0.319 | **0.194** | **0.663** | 0.708 |

**One camera vs the opposite pair:** camera A alone gives a BEV estimate for 75.8% of in-scene agent-frames; the
pair covers 94.0%. On the frames camera A sees, the pair helps IPM (0.625 → 0.519 m). It does not help the learned
projector (0.291 → 0.296 m, CI −0.000..+0.011).

**Stage 2, 1.2 s forecast (m):**

| History | Forecaster | ADE | FDE | miss > 2 m |
|---|---|---|---|---|
| ground truth | constant velocity | 0.191 | 0.459 | 4.5% |
| ground truth | GRU | 0.064 | 0.173 | 1.7% |
| IPM + size compensation | constant velocity | 0.887 | 1.330 | 20.2% |
| OCTR2A projector | constant velocity | 0.635 | 1.062 | 15.3% |
| OCTR2A projector | GRU trained on perfect tracks | 4.623 | 9.747 | 86.2% |
| **OCTR2A projector** | **GRU, cascade (OCTR2A)** | **0.327** | **0.575** | **7.1%** |

**Latency (CPU, 1 thread, detector not timed):** 5.3 ms per frame for 21 agents (matching 1.3, projector 2.1,
GRU 1.8 ms); both networks on 60 agents take 6.9 ms.

| Claim | This toy |
|---|---|
| BEV trajectories from paired opposite-corner RGB cameras | **Works.** Transformer projection 0.32 m vs 0.57 m for size-compensated IPM (−44%, CI −0.27..−0.24 m) and 1.05 m for raw IPM |
| Opposite-corner pairing | **Coverage, not accuracy:** 76% → 94% of agent-frames. Where camera A sees the object, the learned pair ties the single view, and wrong matches fatten its tail (p90 0.60 vs 0.56 m) |
| Cascade training | **Reproduced, strongly:** a GRU trained on perfect tracks collapses on projected ones (4.62 m ADE). Cascade-trained: 0.33 m |
| Soft multi-scale overlap loss | **No gain:** ties L2/L1 in mean (+0.002 m vs L2, CI −0.001..+0.005), −4% median, and worse than L2 on wrongly matched pairs |
| Real time | **Yes on CPU** for the projector + GRU + matching (5.3 ms / 21 agents). A real detector would dominate |
| Forecaster −66.7% ADE vs SOTA on SIND (GT histories) | **Not tested against SOTA.** My GRU is −66.6% vs **constant velocity** on clean tracks: the same number by coincidence, a different (weaker) claim |
| ADE/FDE 0.144-0.154 / 0.140-0.241 m | **Not comparable:** different world and detector. Mine end to end: 0.327 / 0.575 m, vs 0.887 / 1.330 m for IPM + CV (−63%) |

### Reading it honestly
* **The win is the learned projection plus cascade training.** Box-bottom IPM puts a car on its nearest edge,
  and a fixed class-size shift only fixes part of that, because heading matters. The transformer learns the rest.
* **Why the overlap loss didn't help here:** my targets are clean centres, and only 4.9% of frames carry a wrong
  match. In that regime L2 is already well behaved. The overlap loss saturates on outliers, so it learns to *ignore*
  wrong pairs rather than hedge on them, which is why it is worse on exactly those frames. It may matter more with
  the paper's footprint/heatmap targets, which I did not have.
* **The second camera is about coverage:** occlusion and field of view leave a quarter of agent-frames invisible
  to camera A. Where both see the object, one view plus a learned bias correction is already enough. Pairing then
  adds wrong-match risk.
* **The cascade gap is exaggerated by the toy:** my "perfect" tracks are noise-free, so the GT-trained GRU learned
  to trust per-frame displacements completely. Real ground truth is noisier, but the direction is clear.
* **Toy limits:** one invented junction, a simulated detector (no images, no CNN), perfect per-camera tracking,
  duplicates excluded from scoring, CPU training, 3 seeds.
* **Clip choice:** scene 1 is random, scene 2 the busiest 8 s (selected), scene 3 the median of 9 random windows.
  OCTR2A wins all 8 distinct pool windows on forecast ADE.

## Core module (`octr/model.py`)

```python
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
```

(sim.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo / zip.)
