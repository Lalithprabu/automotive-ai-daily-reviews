# Day 92 - UniCORN: one model that forecasts 4D occupancy and answers questions about the future

A toy re-implementation of **"UniCORN: Unified Vision-Centric 4D Occupancy Forecasting and ReasoNing for Autonomous
Driving"** (Yuxiang Yang, Jiaru Zhong, Huaiyuan Xu, Junliang Chen, Yi Wang, Lap-Pui Chau; HK PolyU),
[arXiv 2612.05416](https://arxiv.org/abs/2612.05416), cs.CV, 3 Dec 2026. Project page:
[metarobo.github.io/UniCORN](https://metarobo.github.io/UniCORN/) (venue listed as AAAI 2027).
arXiv was rate-limited all run, so everything quantitative about the paper comes from the authors' project page.
The world is **synthetic** and the "VLM" is a 0.31 M-parameter model trained on 2 CPUs. See [SOURCING.md](SOURCING.md).

![simulation](assets/unicorn_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (project page)
* 4D occupancy forecasters predict geometry but cannot reason; driving VLMs reason about 3D scenes but do not
  forecast. UniCORN puts both in **one** vision-centric VLM that sees only historical multi-view images.
* Pipeline: images lifted to voxels aligned to the current ego frame, temporal fusion into 3D-aware BEV features;
  a **semantic-guided interaction** module lets the text select query-relevant visual tokens and uses
  cross-attention to restore global context, so **625 compact BEV tokens** enter a shared **7B** LLM; the LLM's
  features are projected back into voxel space to refine future occupancy and flow. Three training stages.
* **DriveReason-4D**: 102,864 future-oriented QA pairs with chain-of-thought (854 scenes, 17,292 frames; ~85 % of
  perception queries target 0.5-2.0 s ahead). Categories: Temporal Existence, Status Evolution, Temporal Comparison,
  plus Planning / Behavior / Prediction.
* Results: DriveReason-4D perception accuracy **67.16** (Qwen2.5-VL-32B 58.40, DriveLM 41.49), Behavior 64.25.
  Occupancy (inflated GMO): avg future IoU **29.21** vs Drive-OccWorld 28.70 (which uses oracle CAN bus, commands and
  plans) and OCFNet 27.98; but IoU at 2 s **26.94**, below Drive-OccWorld 28.60 and BEVDet4D 27.87. Fine-grained
  GMO + GSO: future mean IoU 17.09 vs 13.50.
* Ablation: joint training +8.42 accuracy over QA-only and +0.31 avg future IoU over Occ.-only; without the
  interaction 28.72 IoU / 57.56 accuracy; without CoT 29.05 / 58.34 (Behavior 25.22).

## Folder structure
```
day-92-unicorn/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt
├── unicorn/
│   ├── sim.py        # synthetic town: roads, intersection, parked/moving vehicles, pedestrians, buildings;
│   │                 #   ray-cast "camera lifting" with depth smear; GMO/GSO occupancy + flow labels
│   ├── qa.py         # toy DriveReason-4D: TE / SE / TC / Behavior questions about the next 2 s
│   └── models.py     # PyTorch core: BEVEncoder, SemanticGuidedInteraction, SharedLLM, OccHead, UniCORNLite
├── train.py          # --run data | train --variant full|occonly|qaonly|nointer|base|nohist|fullqa025
├── evaluate.py       # IoU (current / 2 s / avg future), flow EPE, QA accuracy, paired bootstrap, token selection
├── simulate.py       # OpenCV "AI in action": input vs prediction vs ground truth + QA panel + live IoU (gif/mp4, --show)
├── make_diagram.py   # assets/architecture.png
├── run_all.sh        # full pipeline on 2 CPUs (~2 h)
├── tests/test_unicorn.py   # 8 tests
├── results/          # summary.json, RESULTS.md, clips.json, logs/, ckpt/ (11 checkpoints), discarded/
└── assets/           # unicorn_simulation.gif / .mp4, still.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh            # data (~4 min) -> 11 models in two queues (~1.5 h) -> evaluation -> simulation -> diagram
python simulate.py --show                                 # watch it live in an OpenCV window
pytest -q tests
```
(`run_all.sh` lists the 10 main runs; add `python train.py --variant fullqa025 --seed 0 --epochs 10` for the
loss-weight check.)

## The toy setup (my construction unless stated)
* **World:** 48 m x 48 m BEV grid, 1 m cells, ego at the centre driving north at 0-10 m/s in a two-lane road with
  parking lanes, sidewalks, building blocks and poles; an intersection in 60 % of scenes (oncoming, cross and
  turning traffic, crossing pedestrians). Keyframes every 0.5 s (nuScenes rate): **history -1.5..0 s (4 frames),
  forecast 0.5..2.0 s** (the paper's DriveReason-4D range). Classes follow Cam4DOcc: **GMO** (vehicles, parked or
  moving, and pedestrians) and **GSO** (buildings, poles). 2D BEV, no height; one "fine" GMO definition (no inflated
  variant).
* **"Camera lifting":** for each history frame, a 360-degree ray-cast from the ego position at that time (occluded
  space unobserved), monocular depth noise that smears every visible surface along its ray (sigma 7 % of range),
  range-dependent misses and 5 % class confusion; all frames aligned to the current ego frame. 5 channels:
  occupied evidence, observed free, vehicle, pedestrian, structure. Parked and moving cars look the same in one frame.
* **Questions (toy DriveReason-4D):** one per type per scene when possible, 5 tokens `[TYPE, TIME, CLASS, SECTOR,
  RING]` (8 sectors x near/far zones). TE: will a vehicle / pedestrian / road user be in a zone at T? SE: will the
  object now in a zone be moving or stopped at T? TC: will it be closer to us at T than now? Behavior (2 s):
  straight / turn / stop / stationary. Answers balanced by rejection. No free text, **no chain-of-thought**.
* **UniCORN-lite (0.31 M):** per-frame conv stem + temporal fusion -> F (24 x 24) -> 144 BEV tokens;
  semantic-guided interaction keeps **k = 36 of 144** tokens by text relevance (top-k with a straight-through gate)
  and lets them cross-attend to all 144; a 3-layer Transformer "LLM" over [36 visual ; 5 text ; ANS]; the ANS token
  answers (masked to the type's legal answers); the visual outputs are scattered back to their cells and refine the
  occupancy head. The occupancy pass uses the prompt `OCC`. Losses: BCE (GMO positives x4) + 0.1 L1 flow + CE answer.
* **Variants:** full (joint, equal weights) | Occ.-only | QA-only | w/o Interaction (2 x 2 average-pooled, text-agnostic
  36 tokens) | OCFNet-lite (occupancy head without the LLM path) | current frame only (history zeroed) | full with QA
  loss x0.25. 10 epochs, AdamW + one-cycle, best epoch on 500 validation scenes.
* **Data:** 6,000 training, 500 validation, **1,500 test** scenes (fresh seeds). Seeds: 2 for full, Occ.-only,
  QA-only, w/o Interaction; 1 for the rest.

## Results (1,500 held-out scenes; mean over seeds)
Full tables, per-horizon curves and parameter counts: [results/RESULTS.md](results/RESULTS.md).

**Occupancy forecasting** (IoU %, accumulated over scenes; avg IoUf = mean over 0.5 / 1.0 / 1.5 / 2.0 s)

| method | GMO IoUc | GMO IoUf (2 s) | **GMO avg IoUf** | GSO IoUf | flow EPE (cells) |
|---|---|---|---|---|---|
| Persistence of the observed current frame | 11.32 | 7.36 | 8.28 | 3.34 | - |
| Persistence of the TRUE current frame (oracle, sees occluded space) | 100.00 | 53.02 | 60.24 | 100.00 | - |
| OCFNet-lite (occupancy only, no LLM path) | 72.74 | 49.48 | **56.92** | 74.66 | 0.434 |
| Occ.-only (same network as full, no QA loss) | 72.27 | 49.52 | **56.83** | 75.05 | 0.425 |
| **UniCORN-lite (joint, equal loss weights)** | 66.91 | 45.69 | 51.94 | 71.75 | 0.568 |
| UniCORN-lite, QA loss x0.25 (1 seed) | 70.13 | 48.08 | 55.11 | 73.54 | 0.468 |
| w/o Interaction (pooled tokens) | 68.12 | 46.69 | 53.24 | 72.46 | 0.518 |
| Current frame only (no 4D) | 60.84 | 40.69 | 46.31 | 65.24 | 0.702 |

**Future-oriented QA** (accuracy %; All = pooled TE + SE + TC, as the paper's "overall perception accuracy")

| method | TE | SE | TC | **All** | Behavior |
|---|---|---|---|---|---|
| Majority answer per type (blind) | 50.47 | 54.65 | 64.88 | 56.66 | 53.61 |
| QA-only | 78.33 | 81.17 | 73.14 | 77.55 | 73.10 |
| w/o Interaction | 77.67 | 82.91 | 74.11 | 78.23 | 77.21 |
| Current frame only (no 4D) | 78.27 | 83.28 | 73.71 | 78.42 | 76.53 |
| **UniCORN-lite (joint)** | 78.10 | 82.21 | 76.09 | **78.80** | 76.50 |
| UniCORN-lite, QA loss x0.25 (1 seed) | 78.33 | 84.21 | 76.92 | **79.82** | **79.59** |

Per seed (seed 0 / seed 1): QA All full 79.09 / 78.51, w/o Interaction 76.97 / 79.49, QA-only 77.08 / 78.02;
Behavior full 76.26 / 76.73, QA-only 73.95 / 72.24; avg IoUf full 52.13 / 51.74, Occ.-only 57.09 / 56.56.

**Paired bootstrap, same-seed pairs (difference, 95 % CI), seed 0 | seed 1:**
* avg future GMO IoU, full - Occ.-only: **-4.96** (-5.20..-4.72) | **-4.82** (-5.05..-4.59)
* avg future GMO IoU, full - w/o Interaction: -0.71 (-0.87..-0.55) | -1.91 (-2.08..-1.74)
* avg future GMO IoU, full - current frame only: **+5.82** (+5.52..+6.12)
* QA All, full - QA-only: +2.00 (+1.14..+2.96) | +0.49 (-0.45..+1.33)
* QA Behavior, full - QA-only: **+2.31** (+0.75..+3.74) | **+4.49** (+2.91..+6.15)
* QA All, full - w/o Interaction: +2.12 (+1.18..+3.10) | **-0.98** (-1.82..-0.18)
* QA All, full - current frame only: +0.67 (-0.20..+1.51)

**What the interaction keeps:** of the 36 tokens selected for a question, 10.5 % / 8.0 % (two seeds) overlap the zone
the question names, vs 8.4 % if chosen at random.

| Claim | This toy |
|---|---|
| History-only (4D) input is what makes future reasoning possible | **For occupancy, yes:** +5.8 avg future GMO IoU over the same model fed only the current frame. **For my QA, no:** +0.7 accuracy, CI includes 0 (my questions are mostly answerable from the layout: parking lane = stationary, oncoming lane = approaching) |
| Joint training helps reasoning (paper +8.42 accuracy over QA-only) | **Partly:** Behavior +2.3 / +4.5 (both CIs > 0); overall accuracy +2.0 / +0.5 (one CI includes 0) |
| Joint training does not hurt (helps) forecasting (paper +0.31 IoU over Occ.-only) | **Not reproduced:** at equal loss weights the joint model loses **4.9 IoU** to Occ.-only (both seeds); with the QA loss x0.25 the cost shrinks to 1.7 and QA is the best of all runs (79.8; 1 seed). A 0.3 M model has little spare capacity: the trade-off is set by the loss weights |
| LLM features projected back to voxels refine the forecast | **Not reproduced:** Occ.-only (with the LLM path) 56.83 vs OCFNet-lite (without) 56.92 |
| Semantic-guided interaction improves both tasks (paper: w/o interaction 28.72 IoU / 57.56 accuracy) | **Not reproduced:** forecasting is 0.7 / 1.9 IoU *worse* with it; QA +2.1 / -1.0 across seeds; selected tokens barely favour the asked zone (10.5 % / 8.0 % vs 8.4 % chance), because the cross-attention to all tokens makes the selection nearly free to ignore |
| Chain-of-thought matters (paper: Behavior 64.25 -> 25.22 without CoT) | **Not tested:** no language rationales in the toy |

### Reading it honestly
* **What reproduces:** a single network can do both jobs from history alone, history matters for the forecast,
  and training on future-oriented questions together with occupancy makes the behaviour answers better.
* **What does not:** the forecast pays for the reasoning. The paper's own table hints at the same tension: UniCORN
  has the best avg future IoU (29.21) but not the best 2 s IoU (26.94 vs 28.60 / 27.87), and its +0.31 gain over
  Occ.-only is small. In the toy, with equal loss weights, the joint model loses ~5 IoU; reweighting recovers most of
  it. Treat "unification is free" as unproven until someone reports the loss-weight sweep.
* **The interaction module** did not learn spatial focus here. My relevance is a dot product between a pooled
  5-token question and BEV tokens; the paper's exact formulation is not on the project page. A selection
  supervised by the zone, or without the global cross-attention, might behave differently: not tested.
* **Two seeds** for the main variants, one for the rest. The interaction effect on QA flips sign between seeds.
* **Toy limits:** synthetic 2D BEV world, ray-cast stand-in for camera lifting, 1 m cells, templated questions
  instead of language, no CoT, no planning questions, a 0.31 M "LLM". Nothing here says anything about a 7B model on
  nuScenes; it says which parts of the mechanism survive at small scale.
* **One run was discarded:** the first seed-0 full model hit NaN at epoch 7 (the straight-through gate divided by
  a sigmoid that underflowed to 0). Fixed with a log-space gate (forward identical) and retrained; the old run is in
  `results/discarded/`. The seed-1 full model and the Occ.-only seed-0 model trained with the old gate without NaN.
* **Clip choice:** one continuous drive, seed 92, intersection 30 m ahead, fixed before rendering; the model
  answers 2 of its 4 questions correctly (on the ~1,500 test questions per type it gets ~78 %).

## Core modules
* `unicorn/models.py`: `BEVEncoder`, `SemanticGuidedInteraction`, `PooledTokens`, `SharedLLM`, `OccHead`,
  `UniCORNLite`, `occ_loss`.
* `unicorn/sim.py`: the synthetic world and camera-lifting stand-in. `unicorn/qa.py`: the question generator.
* `simulate.py`: the real-time OpenCV overlay.

## Core module (`unicorn/models.py`)

```python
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
```

(sim.py, qa.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo.)
