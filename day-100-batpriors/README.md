# Day 100 - BATPriors: behaviour-aware trajectory priors for end-to-end planning

A toy re-implementation of **"BATPriors: Learning Behavior-Aware Trajectory Priors for End-to-End Autonomous
Driving"** (Haojie Gui, Kai Yang, Yuansheng Lian, Anyou Wang, Ning Deng, Mengchi Cai, Junjie Zhang, Xiaolin Tang,
Meng Li, Shen Li), [arXiv 2612.13257](https://arxiv.org/abs/2612.13257), cs.RO, submitted 8 Dec 2026. Rebuilt from
the **abstract only**: the full text was rate-limited by the fetch service and no code was found. The data is a
**synthetic 3-lane road world with a stochastic rule-based expert** (not NAVSIM), and the scene encoder is a 4-layer
transformer standing in for the paper's VLM. Everything trains on 2 CPUs in about 95 minutes. See
[SOURCING.md](SOURCING.md).

![simulation](assets/batpriors_simulation.gif)

![architecture](assets/architecture.png)

![results](assets/results_tiles.png)

## What the paper claims (abstract)
* Datasets give **one expert trajectory per scene** although several manoeuvres can be feasible. Regression averages
  the modes, winner-takes-all needs reliable mode assignment, fixed precomputed anchors adapt poorly to the scene.
* **BATPriors:** learnable **behaviour queries** (combinations of lateral and longitudinal manoeuvres) attend to hidden
  states from **multiple VLM layers**; a decoder produces **scene-conditioned trajectory priors** per behaviour;
  several candidates per behaviour are **refined with local BEV features sampled in vehicle-geometry-aware regions**
  at the future poses.
* **NAVSIM v1 PDMS 92.7, NAVSIM v2 EPDMS 89.3.**

## Folder structure
```
day-100-batpriors/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt / run_all.sh / run_queue.sh
├── batpriors/
│   ├── scenes.py     # synthetic 3-lane scenes, stochastic expert (one demo per scene, feasible-behaviour oracle),
│   │                 # BEV rasteriser, controller stand-in (track) and a NAVSIM-style toy PDM score
│   └── models.py     # PyTorch core: SceneEncoder, QueryDecoder (multi-layer memory), footprint_points,
│                     # GeometryRefiner, BATPriors, baselines (Regressor, WTA, AnchorPlanner), losses, PDMSScorer
├── train.py          # --run data | --run model --variant V --seed N
├── distil_scorer.py  # my extension: rule-score distillation on top of a frozen BATPriors
├── evaluate.py       # 8 variants x 2 seeds -> results/summary.json, results/RESULTS.md
├── simulate.py       # OpenCV "AI in action": input raster, 9 priors, plan rollout, telemetry, 3 rule-picked scenes
├── make_diagram.py   # assets/architecture.png, assets/results_tiles.png
├── tests/test_batpriors.py    # 10 tests
├── results/          # summary.json, RESULTS.md, clip.json, logs/, ckpt/ (14 models + 2 scorers)
└── assets/           # batpriors_simulation.gif / .mp4, still_scene*.png, architecture.png, results_tiles.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data -> 14 models (2 queues) -> scorer -> evaluation -> clip -> diagrams -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World:** straight 3-lane road (3.5 m lanes), ego on its lane centre at the origin, 5-14 m/s. Scene types: slow
  lead (35 %), stopped vehicle or truck (15 %), ego lane closed ahead (15 %), free road (35 %), plus 0-2 vehicles per
  other lane. Vehicles keep lane at constant speed (non-reactive, as in NAVSIM's PDM score).
* **Expert (one demonstration per scene):** for each of 9 behaviours (left/keep/right x accel/cruise/decel) a nominal
  plan is built (constant acceleration + quintic lane change of 3.0-4.0 s) and checked for feasibility. The expert
  samples one feasible behaviour from softmax(utility / 0.35) with utility = progress - |end speed - hidden desired
  speed| - lane-change and braking costs, then samples its parameters inside the behaviour. In 41 % of test scenes
  the expert's most likely behaviour had < 70 % probability: the data is genuinely multimodal, and each scene shows
  one mode. Mean 4.8 feasible behaviours per scene.
* **Input:** 4 x 36 x 128 BEV raster at 0.5 m (drivable, lane lines, vehicles now, vehicles 0.5 s ago) + ego speed.
  **Output:** 6 waypoints at 0.5 s (3 s).
* **Toy PDMS** (0-1, x100 for NAVSIM's format): NC x DAC x (5 TTC + 2 comfort + 5 EP) / 12, scored on an *executed*
  trajectory (constrained quintic least-squares fit through the waypoints, a stand-in for NAVSIM's LQR tracking).
  NAVSIM comfort thresholds; EP relative to the best feasible behaviour; rear-end hits only count once the ego has
  left its lane. The expert scores 0.962 (EP < 1 when it brakes), constant velocity 0.633.
* **Splits:** 24,000 train / 2,000 val (checkpoint choice by ADE of the selected plan) / 4,000 test scenes.
* **BATPriors (388 k params):** conv stem -> 1 m local map F1 + 72 tokens -> 4 transformer layers (d 64). 9
  behaviour queries x 2 decoder layers over the concatenated outputs of all 4 layers -> per behaviour p(b), 4
  candidates + scores. Refiner: for each of the 36 candidates, grid-sample F1 at 6 footprint points (centre, front
  bumper, 4 corners of a 4.6 x 1.9 m box) at each pose -> residual + score. Loss: CE(behaviour) + min-of-4 L1 for the
  demonstrated behaviour's priors and refined candidates + CE over all 36 candidate scores. Selection: argmax of
  log p(b) + log softmax_36(score).
* **Baselines (same encoder):** single-trajectory L1 regression; 36 free queries with winner-takes-all; 36 fixed
  k-means anchors + offsets (nearest-anchor classification). **Ablations:** no refinement; refinement sampling the
  pose centre only; queries reading only the last encoder layer. **Extension (mine, not in the abstract):** a scorer
  distilled from the toy PDM sub-scores of the model's own candidates, backbone frozen.
* 5 epochs, AdamW, one-cycle LR 1e-3, batch 64, 1 CPU thread per model, 2 seeds.

## Results (mean of 2 seeds; full tables in [results/RESULTS.md](results/RESULTS.md))

| variant | params | toy PDMS | per seed | NC | DAC | TTC | comfort | EP | ends between lanes | coverage@2m | best of candidates (s0) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Single-trajectory regression | 294 k | 0.785 | 0.813 / 0.756 | 0.919 | 0.963 | 0.845 | 0.716 | 0.917 | 11.8 % | 0.379 | 0.813 |
| Winner-takes-all, 36 modes | 296 k | 0.731 | 0.851 / 0.610 | 0.866 | 0.957 | 0.776 | 0.688 | 0.929 | 10.3 % | 0.969 | 0.964 |
| Fixed anchors (36) + offsets | 297 k | 0.831 | 0.860 / 0.802 | 0.926 | 0.987 | 0.886 | 0.783 | 0.916 | 0 % | 0.995 | 0.986 |
| BATPriors, no refinement | 300 k | 0.872 | 0.858 / 0.886 | 0.967 | 0.992 | 0.936 | 0.669 | 0.945 | 0 % | 0.996 | 0.972 |
| BATPriors, centre-point refinement | 378 k | 0.860 | 0.867 / 0.854 | 0.933 | 0.991 | 0.904 | 0.797 | 0.947 | 0 % | 0.998 | 0.986 |
| BATPriors, last-layer queries | 388 k | **0.907** | 0.902 / 0.911 | 0.980 | 0.994 | 0.955 | 0.784 | 0.943 | 0 % | 0.997 | 0.977 |
| **BATPriors (full)** | 388 k | 0.876 | 0.870 / 0.881 | 0.940 | 0.996 | 0.911 | 0.824 | 0.946 | 0 % | 0.999 | 0.982 |
| BATPriors + distilled scorer (mine) | 463 k | 0.891 | 0.881 / 0.902 | 0.984 | 0.994 | 0.959 | 0.803 | 0.889 | 0 % | 0.999 | 0.982 |

* **Multimodality is handled:** BATPriors and the anchor planner never end between lanes; regression (11.8 %) and
  WTA (10.3 %) do. Every BATPriors variant covers essentially all feasible behaviours within 2 m (regression 38 %).
* **Behaviour queries do what they say:** the top candidate of query b is labelled b in 99.9 % of feasible cases
  (all 9 behaviours >= 0.99).
* **Planning quality:** full BATPriors 0.876 vs 0.785 regression (+12 %), 0.831 anchors, 0.731 WTA; biggest gains on
  stopped vehicles (0.755 vs 0.574) and closures (0.866 vs 0.700). It is also the most seed-stable model (0.870 / 0.881;
  WTA 0.851 / 0.610 collapsed on seed 1).
* **Selection is the bottleneck:** the best of BATPriors' 36 candidates scores 0.982 but the chosen one 0.876. Its
  behaviour head puts 15 % probability on infeasible behaviours; 6.4 % of its test plans score 0 (regression 11.8 %,
  anchors 8.5 %). Behaviour match with the demonstration is 50 % (always guessing the expert's most likely behaviour would match ~74 %).
* **Not reproduced:** (1) multi-layer memory: queries reading only the last layer scored **0.907 > 0.876**; (2)
  refinement adds 0.4 points over raw priors (it fixes comfort, 0.67 -> 0.82, but costs NC / TTC); footprint vs
  centre-point sampling +1.6 points, about the size of the seed spread.
* **Extension:** distilling the rule score into a candidate scorer lifts PDMS to 0.891 (NC 0.984) by braking more
  (EP 0.889). A planning-aware scorer, not more candidates, is where the remaining headroom is in this toy.
* **Latency (1 CPU thread):** 5.2 ms single scene, 474 ms per 256 scenes (regression 2.8 / 290).
* **Clip** (rules fixed before rendering): first multimodal slow-lead scene (BATPriors 0.92 vs regression 0.38), first
  closure scene (1.00 vs 0.97), and BATPriors' worst scene (test 9: picks infeasible right-cruise and collides, 0.00
  vs regression 1.00).

| Claim (abstract) | This toy |
|---|---|
| Behaviour priors fix mode averaging under one-demo supervision | **Yes:** 0 % straddling vs 11.8 %, 99.9 % coverage, faithful queries |
| Scene-conditioned priors beat fixed anchors | **Partly:** +4.5 PDMS points and more stable, but anchors cover the feasible set just as well (99.5 %); the gain is in picking |
| Multi-layer VLM attention helps | **Not reproduced** (no VLM here; last layer only was better) |
| Geometry-aware local refinement helps | **Weak:** +0.4 over priors only, +1.6 over centre-point sampling, near seed noise |
| NAVSIM PDMS 92.7 / EPDMS 89.3 | **Not comparable** (synthetic world, toy PDMS) |

### Changes along the way (all before the reported runs)
1. **Encoder cost:** 289 tokens ran 0.7 s per step on one thread; coarsened to 72 tokens (2 x 8 m each) with the 1 m
   local map kept for the refiner: 0.32 s per step.
2. **Selection rule:** the first version scored candidates only within each behaviour (log p(b) + log p(k | b)). On
   the first data version it reached 0.742 vs regression 0.822: the behaviour head put 28 % mass on infeasible
   behaviours and nothing could veto them. Scoring all 36 candidates jointly (CE over 36) lets the refiner reject
   whole behaviours. Those models were discarded (not in the zip).
3. **Scorer:** the first toy PDMS scored a cubic spline through raw waypoints, so a 0.1 m waypoint error broke the
   jerk limit. Switched to a controller stand-in (constrained quintic fit). Lane changes faster than ~2.9 s then broke
   NAVSIM's 8.37 m/s^3 jerk limit, so the expert's lane-change duration became 3.0-4.0 s and **all data was
   regenerated and all models retrained** with the same scorer used for feasibility and evaluation.

### Reading it honestly
* The candidate set is the easy part: even fixed anchors cover the feasible behaviours. What the behaviour queries buy
  here is a better-structured choice (behaviour first, then shape) and stability across seeds.
* With imitation-only scoring, picking one of several valid futures from one demonstration is still hard: 15 % of
  the behaviour probability lands on manoeuvres that collide or leave the road. The paper's selection rule is not in
  the abstract; it matters a lot.
* The VLM is the paper's key input and is absent here; "multi-layer" over 4 small layers says little about
  multi-layer over a VLM.
* Toy limits: straight road, constant-speed agents, open-loop scoring, 5 epochs, 2 seeds, abstract-only rebuild.

## Core module (`batpriors/models.py`)
Every tensor shape is commented through the forward pass.

```python
"""PyTorch core of a toy BATPriors: behaviour-aware, scene-conditioned trajectory priors for end-to-end planning
(Gui, Yang, Lian, Wang, Deng, Cai, Zhang, Tang, Li, Li; arXiv 2612.13257, rebuilt from the abstract only).

Paper (abstract): one expert trajectory per scene makes multimodal planning ill-posed (regression averages modes,
winner-takes-all needs reliable mode assignment, fixed anchors do not adapt to the scene). BATPriors uses learnable
BEHAVIOUR QUERIES (lateral x longitudinal manoeuvre combinations) that attend to hidden states from MULTIPLE LAYERS
of a vision-language model; a decoder turns them into scene-conditioned trajectory PRIORS per behaviour; several
candidates per behaviour are REFINED with local BEV features sampled in VEHICLE-GEOMETRY-AWARE regions at the
future poses. NAVSIM v1 PDMS 92.7, NAVSIM v2 EPDMS 89.3.

Toy mapping (sizes, the stand-in for the VLM, the losses and the selection rule are mine):

    raster (B, 4, 36, 128)  BEV: drivable, lane lines, agents now, agents 0.5 s ago (0.5 m / px)
    ego    (B, 1)           speed / 10
    SceneEncoder            conv stem -> F1 (B, 32, 18, 64) local map at 1 m / cell (used by the refiner)
                            -> tokens (B, 72, 64) + ego token -> 4 transformer layers. Returns ALL layer outputs.
                            (A 4-layer scene transformer stands in for the paper's VLM: no language here.)
    BehaviourDecoder        9 learnable queries (left/keep/right x accel/cruise/decel), 2 decoder layers:
                            self-attention among behaviours + cross-attention to the concatenated hidden states of
                            all 4 encoder layers (+ layer embeddings)                     -> (B, 9, 64)
    PriorHead               per behaviour: logit p(behaviour) and K = 4 candidate trajectories + scores
                            traj = constant-speed base (v0 * t, 0) + [15, 3] * MLP(...)   -> (B, 9, 4, 6, 2)
    GeometryRefiner         per candidate pose (x, y, heading) sample F1 at P = 6 points of the ego footprint
                            (centre, front bumper, 4 corners) with grid_sample -> MLP with the behaviour feature
                            -> residual (6, 2) + refined candidate score
    selection               argmax over (b, k) of log p(b) + log softmax_36(score)[b, k]

Training (one demonstration per scene, behaviour label b* read off the demonstration):
    CE(behaviour logits, b*) + min_k L1(prior[b*, k], demo) + min_k L1(refined[b*, k], demo)
    + CE over ALL 36 candidate scores with target (b*, k*)
Only the demonstrated behaviour's candidates are regressed; the other 8 queries learn from scenes where THEY were
demonstrated. That is how one-trajectory-per-scene data still trains 9 scene-conditioned priors.

Baselines in the same file: Regressor (single trajectory, L1), WTA (36 free queries, winner-takes-all) and
AnchorPlanner (36 fixed k-means anchors + offsets, nearest-anchor classification).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .scenes import EGO_L, EGO_W, T, T_WP, XMAX, XMIN, YMAX, YMIN

NB, K = 9, 4                                          # behaviours, candidates per behaviour
SCALE = torch.tensor([15.0, 3.0])                     # output scaling (m) for x, y residuals


def kin_base(ego: torch.Tensor) -> torch.Tensor:
    """Constant-speed straight prior (B, T, 2): x = v0 * t. Shared by every variant except the anchor planner."""
    t = torch.as_tensor(T_WP, dtype=ego.dtype, device=ego.device)
    x = (ego[:, :1] * 10.0) * t[None]                 # (B, T)
    return torch.stack([x, torch.zeros_like(x)], -1)


# ================================================================================================== encoder
class SceneEncoder(nn.Module):
    def __init__(self, d: int = 64, n_layers: int = 4):
        super().__init__()
        self.stem1 = nn.Sequential(nn.Conv2d(4, 16, 3, stride=2, padding=1), nn.GELU(),
                                   nn.Conv2d(16, 32, 3, padding=1), nn.GELU())                   # (B, 32, 18, 64)
        self.stem2 = nn.Sequential(nn.Conv2d(32, d, 3, stride=2, padding=1), nn.GELU(),
                                   nn.AvgPool2d((1, 4)), nn.Conv2d(d, d, 1))                    # (B, d, 9, 8)
        self.pos = nn.Parameter(torch.randn(1, 9 * 8 + 1, d) * 0.02)
        self.ego = nn.Linear(1, d)
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, raster, ego):
        f1 = self.stem1(raster)                                          # (B, 32, 18, 64) local map, 1 m / cell
        tok = self.stem2(f1).flatten(2).transpose(1, 2)                  # (B, 72, d), 2 m x 8 m per token
        h = torch.cat([self.ego(ego)[:, None], tok], 1) + self.pos       # (B, 73, d), token 0 = ego
        hs = []
        for lyr in self.layers:
            h = lyr(h)
            hs.append(self.norm(h))                                      # hidden states of EVERY layer
        return f1, hs


class QueryDecoder(nn.Module):
    """n learnable queries -> 2 decoder layers over the memory built from the chosen encoder layers."""

    def __init__(self, n_queries: int, d: int = 64, layers=(0, 1, 2, 3), n_dec: int = 2):
        super().__init__()
        self.use = tuple(layers)
        self.q = nn.Parameter(torch.randn(1, n_queries, d) * 0.1)
        self.layer_emb = nn.Parameter(torch.zeros(len(self.use), 1, d))
        self.dec = nn.ModuleList([nn.TransformerDecoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True)
                                  for _ in range(n_dec)])

    def forward(self, hs, q_extra=None):
        mem = torch.cat([hs[l] + self.layer_emb[i] for i, l in enumerate(self.use)], 1)   # (B, n_layers*73, d)
        q = self.q.expand(mem.shape[0], -1, -1)
        if q_extra is not None:
            q = q + q_extra
        for lyr in self.dec:
            q = lyr(q, mem)                                              # self-attn + cross-attn + FFN
        return q                                                         # (B, n_queries, d)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


# ================================================================================================== refiner
def footprint_points(traj: torch.Tensor, geometry: bool = True) -> torch.Tensor:
    """traj (..., T, 2) -> sample points (..., T, P, 2) of the ego footprint at every future pose.

    Heading from finite differences of the plan (origin prepended). geometry=True: centre, front bumper and the 4
    corners of the 4.6 x 1.9 m box (P = 6). geometry=False: centre only (P = 1), the ablation.
    """
    prev = torch.cat([torch.zeros_like(traj[..., :1, :]), traj[..., :-1, :]], -2)
    d = traj - prev
    n = d.norm(dim=-1, keepdim=True)
    h = torch.where(n > 0.05, d / n.clamp(min=1e-6), torch.tensor([1.0, 0.0], device=traj.device))  # (..., T, 2)
    p = torch.stack([-h[..., 1], h[..., 0]], -1)                         # left normal
    if not geometry:
        return traj.unsqueeze(-2)
    lon = torch.tensor([0.0, EGO_L / 2, EGO_L / 2, EGO_L / 2, -EGO_L / 2, -EGO_L / 2], device=traj.device)
    lat = torch.tensor([0.0, 0.0, EGO_W / 2, -EGO_W / 2, EGO_W / 2, -EGO_W / 2], device=traj.device)
    return traj.unsqueeze(-2) + lon[:, None] * h.unsqueeze(-2) + lat[:, None] * p.unsqueeze(-2)


class GeometryRefiner(nn.Module):
    def __init__(self, d: int = 64, c_map: int = 32, geometry: bool = True):
        super().__init__()
        self.geometry = geometry
        P = 6 if geometry else 1
        self.feat = nn.Linear(P * c_map, d)
        self.pose = nn.Linear(4, d)
        self.out = mlp(T * d + d, 128, T * 2 + 1)

    def forward(self, f1, traj, bfeat):
        """f1 (B, C, 18, 64); traj (B, N, T, 2) candidates (detached); bfeat (B, N, d) query feature per candidate.
        -> residual (B, N, T, 2), score logit (B, N)."""
        B, N = traj.shape[:2]
        pts = footprint_points(traj, self.geometry)                     # (B, N, T, P, 2)
        P = pts.shape[-2]
        u = 2 * (pts[..., 0] - XMIN) / (XMAX - XMIN) - 1                 # grid x <-> raster column <-> world x
        v = 2 * (pts[..., 1] - YMIN) / (YMAX - YMIN) - 1                 # grid y <-> raster row    <-> world y
        grid = torch.stack([u, v], -1).reshape(B, N, T * P, 2)
        s = F.grid_sample(f1, grid, align_corners=False)                 # (B, C, N, T*P), zeros off the map
        s = s.permute(0, 2, 3, 1).reshape(B, N, T, P * f1.shape[1])      # (B, N, T, P*C)
        tt = torch.as_tensor(T_WP, dtype=traj.dtype, device=traj.device).expand(B, N, T)[..., None] / 3.0
        hd = traj - torch.cat([torch.zeros_like(traj[..., :1, :]), traj[..., :-1, :]], -2)
        pose = torch.cat([traj / 30.0, torch.atan2(hd[..., 1:], hd[..., :1].clamp(min=1e-3))], -1)  # x, y, heading
        g = F.gelu(self.feat(s) + self.pose(torch.cat([pose, tt], -1)))  # (B, N, T, d)
        h = torch.cat([g.flatten(2), bfeat], -1)                         # (B, N, T*d + d) per-candidate feature
        o = self.out(h)                                                  # (B, N, T*2 + 1)
        self.last_hidden = h
        return o[..., :-1].reshape(B, N, T, 2) * SCALE.to(traj) * 0.2, o[..., -1]


# ================================================================================================== models
class BATPriors(nn.Module):
    def __init__(self, d: int = 64, refine: bool = True, geometry: bool = True, layers=(0, 1, 2, 3)):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(NB, d, layers)
        self.prior = mlp(d, 128, K * T * 2 + K + 1)                      # K trajectories, K scores, 1 behaviour logit
        self.refiner = GeometryRefiner(d, 32, geometry) if refine else None

    def forward(self, raster, ego):
        B = raster.shape[0]
        f1, hs = self.enc(raster, ego)
        q = self.dec(hs)                                                 # (B, 9, d) behaviour features
        o = self.prior(q)
        beh_logit = o[..., -1]                                           # (B, 9)
        cand_logit = o[..., K * T * 2:K * T * 2 + K]                     # (B, 9, K)
        prior = kin_base(ego)[:, None, None] + o[..., :K * T * 2].reshape(B, NB, K, T, 2) * SCALE.to(o)
        out = dict(beh_logit=beh_logit, prior=prior, prior_logit=cand_logit)
        if self.refiner is not None:
            res, s = self.refiner(f1, prior.reshape(B, NB * K, T, 2).detach(), q.repeat_interleave(K, 1))
            out["refined"] = prior + res.reshape(B, NB, K, T, 2)
            out["cand_hidden"] = self.refiner.last_hidden                # (B, 36, T*d + d), for the extension
            out["ref_logit"] = s.reshape(B, NB, K)
        final = out.get("refined", prior)
        logit = out.get("ref_logit", cand_logit)
        # candidate scores compete across ALL 36 candidates (so the refiner can veto a whole behaviour),
        # plus the behaviour prior
        joint = beh_logit.log_softmax(-1)[..., None] + logit.flatten(1).log_softmax(-1).reshape(B, NB, K)
        joint = joint - joint.flatten(1).logsumexp(-1)[:, None, None]  # renormalise over the 36 candidates
        out["cands"] = final.reshape(B, NB * K, T, 2)
        out["cand_logp"] = joint.reshape(B, NB * K)
        out["select"] = out["cands"][torch.arange(B), out["cand_logp"].argmax(-1)]
        return out


class Regressor(nn.Module):
    """Old way 1: one trajectory per scene, L1 to the demonstration (averages the modes)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(1, d)
        self.head = mlp(d, 128, T * 2)

    def forward(self, raster, ego):
        _, hs = self.enc(raster, ego)
        tr = kin_base(ego) + self.head(self.dec(hs)[:, 0]).reshape(-1, T, 2) * SCALE.to(raster)
        return dict(cands=tr[:, None], cand_logp=torch.zeros(tr.shape[0], 1), select=tr)


class WTA(nn.Module):
    """Old way 2: 36 free queries, winner-takes-all regression + classification of the winner."""

    def __init__(self, d: int = 64, n: int = NB * K):
        super().__init__()
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(n, d)
        self.head = mlp(d, 128, T * 2 + 1)

    def forward(self, raster, ego):
        _, hs = self.enc(raster, ego)
        o = self.head(self.dec(hs))
        tr = kin_base(ego)[:, None] + o[..., :-1].reshape(o.shape[0], -1, T, 2) * SCALE.to(o)
        lp = o[..., -1].log_softmax(-1)
        return dict(cands=tr, cand_logp=lp, select=tr[torch.arange(tr.shape[0]), lp.argmax(-1)])


class AnchorPlanner(nn.Module):
    """Old way 3: 36 FIXED anchors (k-means of training demonstrations) + scene-conditioned offsets; the class
    target is the anchor nearest to the demonstration (VADv2 / DiffusionDrive-style vocabulary, much smaller)."""

    def __init__(self, anchors: np.ndarray, d: int = 64):
        super().__init__()
        self.register_buffer("anchors", torch.as_tensor(anchors, dtype=torch.float32))          # (36, T, 2)
        self.enc = SceneEncoder(d)
        self.dec = QueryDecoder(len(anchors), d)
        self.anchor_emb = nn.Linear(T * 2, d)
        self.head = mlp(d, 128, T * 2 + 1)

    def forward(self, raster, ego):
        _, hs = self.enc(raster, ego)
        qa = self.anchor_emb(self.anchors.flatten(1) / 30.0)[None]                                 # (1, 36, d)
        o = self.head(self.dec(hs, qa))
        tr = self.anchors[None] + o[..., :-1].reshape(o.shape[0], -1, T, 2) * SCALE.to(o) * 0.3
        lp = o[..., -1].log_softmax(-1)
        return dict(cands=tr, cand_logp=lp, select=tr[torch.arange(tr.shape[0]), lp.argmax(-1)])


class PDMSScorer(nn.Module):
    """EXTENSION, not in the paper's abstract: predicts the toy PDM sub-scores (NC, DAC, TTC, comfort, EP) of
    each of the 36 refined candidates from the refiner's per-candidate feature (Hydra-MDP-style distillation of
    the rule-based score). Trained after BATPriors with the backbone frozen. Selection = argmax of
    sigmoid(nc) * sigmoid(dac) * (5 sigmoid(ttc) + 2 sigmoid(c) + 5 ep) / 12."""

    def __init__(self, d_in: int = T * 64 + 64):
        super().__init__()
        self.net = mlp(d_in, 128, 5)

    def forward(self, h):                                                # (B, 36, d_in) -> (B, 36, 5) logits
        return self.net(h)

    @staticmethod
    def expected_pdms(logits):
        p = torch.sigmoid(logits)
        return p[..., 0] * p[..., 1] * (5 * p[..., 2] + 2 * p[..., 3] + 5 * p[..., 4]) / 12


VARIANTS = {
    "regress": "Single-trajectory regression (L1)",
    "wta": "Winner-takes-all, 36 free modes",
    "anchors": "Fixed anchors (36 k-means) + offsets",
    "bat_noref": "BATPriors, priors only (no refinement)",
    "bat_centre": "BATPriors, refinement at pose centre only",
    "bat_last": "BATPriors, queries see last encoder layer only",
    "bat_full": "BATPriors (multi-layer queries + geometry-aware refinement)",
}


def build_model(variant: str, anchors: np.ndarray | None = None) -> nn.Module:
    return {"regress": lambda: Regressor(),
            "wta": lambda: WTA(),
            "anchors": lambda: AnchorPlanner(anchors),
            "bat_noref": lambda: BATPriors(refine=False),
            "bat_centre": lambda: BATPriors(geometry=False),
            "bat_last": lambda: BATPriors(layers=(3,)),
            "bat_full": lambda: BATPriors()}[variant]()


# ================================================================================================== losses
def l1(a, b):
    return (a - b).abs().sum(-1).mean(-1)                                # mean over T of |dx| + |dy|, (...)


def loss_fn(variant: str, out: dict, demo: torch.Tensor, label: torch.Tensor, anchor_idx=None):
    """demo (B, T, 2) metres; label (B,) behaviour index of the demonstration."""
    B = demo.shape[0]
    ar = torch.arange(B)
    if variant == "regress":
        return l1(out["select"], demo).mean()
    if variant == "wta":
        d = l1(out["cands"], demo[:, None])                               # (B, 36)
        k = d.argmin(-1)
        return d[ar, k].mean() + F.nll_loss(out["cand_logp"], k)
    if variant == "anchors":
        d = l1(out["cands"], demo[:, None])
        return d[ar, anchor_idx].mean() + F.nll_loss(out["cand_logp"], anchor_idx)
    # BATPriors: only the demonstrated behaviour's K candidates are regressed
    loss = F.cross_entropy(out["beh_logit"], label)
    dp = l1(out["prior"][ar, label], demo[:, None])                       # (B, K)
    kp = dp.argmin(-1)
    loss = loss + dp[ar, kp].mean()
    if "refined" in out:
        dr = l1(out["refined"][ar, label], demo[:, None])
        kr = dr.argmin(-1)
        loss = loss + dr[ar, kr].mean() + F.cross_entropy(out["ref_logit"].flatten(1), label * K + kr)
    else:
        loss = loss + F.cross_entropy(out["prior_logit"].flatten(1), label * K + kp)
    return loss


def kmeans_anchors(demos: np.ndarray, k: int = NB * K, iters: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = demos.reshape(len(demos), -1)
    C = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (a == j).any():
                C[j] = X[a == j].mean(0)
    return C.reshape(k, T, 2).astype(np.float32)


def nearest_anchor(anchors: np.ndarray, demos: np.ndarray) -> np.ndarray:
    return np.abs(demos[:, None] - anchors[None]).sum(-1).mean(-1).argmin(1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
```
