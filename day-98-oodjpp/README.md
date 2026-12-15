# Day 98 - OOD-aware joint prediction & planning (contrastive + reconstruction filtering)

A toy re-implementation of **"OOD-Aware Joint Prediction and Planning for Autonomous Driving with Contrastive Learning
and Reconstruction-Based Filtering"** (Yiran Zhang, Hui Shi, Shanhe Lou, Chen Lv; cs.RO),
[arXiv 2612.15629](https://arxiv.org/abs/2612.15629), submitted 9 Dec 2026. Rebuilt from the **abstract only**: the
method details and tables were not readable from here and no code was found. The world is a **synthetic 2-lane
highway** (ego, lead, cut-in neighbour). Everything trains on 2 CPUs in about 15 minutes. See [SOURCING.md](SOURCING.md).

![simulation](assets/oodjpp_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Driving models trained on clean data with little exposure to critical situations are **overconfident out of
  distribution** (OOD), and balanced safety-critical data is expensive.
* A **joint prediction-and-planning** (JPP) model. **Stackelberg-inspired sequential optimisation + diffusion models**
  generate **counterfactual** samples; the **encoder** is trained on real + counterfactual samples; the **decoder**
  learns to **reconstruct anchors from the real dataset**.
* At inference, JPP candidates are **filtered by contrastive similarity scores and reconstruction errors**; a
  **contingency plan** runs when no candidate passes.
* Trained on Argoverse 2; closed loop on AV2, HighD, RounD, NGSIM, nuScenes, under log-replay, cooperative, hybrid
  and adversarial settings. **Best variant: 85.3 % overall successful-accomplishment.** The contingency can be
  over-conservative and cause unnecessary stops.

## Folder structure
```
day-98-oodjpp/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt / run_all.sh
├── oodjpp/
│   ├── world.py      # 2-lane highway: scenario families, lead/neighbour dynamics, Stackelberg follower,
│   │                 # privileged "revealed-events" expert planner, closed-loop episodes, windows/features
│   └── models.py     # PyTorch core: JointPredictor, joint/CV-residual representations, ContrastScorer,
│                     # AnchorAE, GatedPlanner (filter + contingency)
├── train.py          # --run data | --run model --family real|aug --seed N
├── evaluate.py       # --part test --seed N (closed loop) | report
├── simulate.py       # OpenCV "AI in action": baseline vs full planner in 3 rule-picked episodes
├── make_diagram.py   # assets/architecture.png
├── tests/test_oodjpp.py       # 10 tests
├── results/          # summary.json, RESULTS.md, test_seed*.json, clip.json, logs/, ckpt/
└── assets/           # oodjpp_simulation.gif / .mp4, still_*.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~35 s) -> 6 models (2 queues, ~12 min) -> closed loop (~2 min) -> report -> clip -> diagram -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World:** 10 Hz, 10 s episodes, ego in lane 0 with longitudinal control, a lead car ahead (optional braking event),
  a neighbour in lane 1 that may cut in (smooth-step lateral profile) and then follows the lead (IDM). The expert
  drives the first 2 s; the planner under test drives the remaining 8 s and replans every 0.5 s.
* **Real data (`id`):** polite cut-ins (3.5-5.5 s, only with a gap >= 10 m), mild lead braking (-1..-3 m/s², 40 %),
  ego 20-28 m/s. 6,000 episodes -> 66 k windows (2 s history -> 3 s joint future).
* **Counterfactuals (`adv`), Stackelberg-style:** the ego is the leader and announces its plan; the neighbour is the
  follower and best-responds with a fast cut-in (1.0-1.6 s) as soon as the announced plan predicts a 0-5 m gap at
  merge completion. The expert answers. 3,000 episodes -> 33 k windows. **The paper's diffusion sampler is omitted.**
* **Expert (labels + reference):** grid search over two-piece acceleration profiles against the other cars' futures,
  where an event is known only once it has started ("revealed events"). 0 collisions in the test sets (1 in 3,000
  counterfactual training episodes).
* **Model:** `JointPredictor` (422 k params): history (3 cars x 20 steps x [x, v, y] + desired speed) -> MLP ->
  6 joint modes (ego acceleration plan, lead x, neighbour x / y over 3 s) + logits; WTA training. Two families x
  3 seeds: **real** (real windows only) and **aug** (real + counterfactual).
* **Filters:** both look at the candidate minus each car's constant-velocity extrapolation. `ContrastScorer`
  (234 k): InfoNCE between history and true joint future; score = cosine. `AnchorAE` (36 k): bottleneck auto-encoder
  fitted on **real** futures only; score = MSE. Thresholds: 2 % rejection each on real validation windows.
  `GatedPlanner`: the most likely candidate that passes; none -> **contingency, -6 m/s² until the next replan**.
* **Closed-loop test sets (500 episodes each):** `id`; `adv` (the Stackelberg follower, reactive to the planner under
  test); `ood_brake` (lead brakes at -6..-8 m/s², never in training, not even in the counterfactuals); `ood_fast`
  (32-36 m/s, benign). **Success** = no collision, no unnecessary stop (ego < 1 m/s for >= 1 s in an episode where the
  expert never stops), progress >= 80 % of the expert's. "Overall" = mean of the 4 sets.

## Results (mean over 3 seeds; full tables in [results/RESULTS.md](results/RESULTS.md))

| variant | overall success | `id` | `adv` | `ood_brake` | `ood_fast` | collisions (overall) | unnecessary stops |
|---|---|---|---|---|---|---|---|
| real only, top-1 mode | 81.9 % | 100.0 % | 95.8 % | 31.7 % | 100.0 % | 18.1 % | 0.1 % |
| real only + both filters | 82.3 % | 99.8 % | 84.3 % | 52.2 % | 92.8 % | 10.9 % | 5.8 % |
| real + CF, top-1 | **84.1 %** | 100.0 % | 99.7 % | 38.8 % | 98.1 % | 15.2 % | 0.2 % |
| real + CF + contrastive filter | 84.1 % | 100.0 % | 99.7 % | 38.7 % | 98.1 % | 15.2 % | 0.2 % |
| real + CF + reconstruction filter | 81.9 % | 99.9 % | 92.1 % | 44.5 % | 91.1 % | 13.3 % | 2.8 % |
| real + CF + both filters (full) | 81.2 % | 99.1 % | 91.7 % | 44.8 % | 89.1 % | 13.2 % | 3.0 % |

* **Counterfactuals:** collisions in adversarial episodes with a cut-in 10.7 % -> 0 %; open-loop top-1 ego ADE on
  counterfactual validation scenes 1.15 -> 0.41 m (on real scenes: 0.127 m real-only vs 0.142 m augmented). They also help the unseen emergency
  brake a little (31.7 -> 38.8 %).
* **Filter:** on `ood_brake` it fires on 20 % of replans, collisions 60.9 -> 52.8 % (cut-in episodes 30 -> 11 %).
  On benign scenes it costs: `adv` 99.7 -> 91.7 % (8.2 % unnecessary stops), `ood_fast` 98.1 -> 89.1 %.
* **Per seed (overall):** full 84.9 / 74.0 / 84.8 %; CF top-1 84.2 / 83.0 / 85.2 %. Seed 1's filter fired on 18 %
  of `adv` and `ood_fast` replans.
* **Latency:** 1.0 ms per scene for predictor + both scorers on one CPU thread.
* **Clip** (rules fixed before rendering): adversarial episode 1, the baseline gets cut in on (closest gap 0.9 m), the
  full planner slows earlier and the neighbour never cuts in; emergency brake episode 0, both crash (the filter fires
  on 4 replans, too late); fast episode 0, no false alarm.

| Claim (abstract) | This toy |
|---|---|
| Counterfactual critical samples make the JPP model robust | **Yes, for the kind of event generated:** adversarial cut-in collisions 10.7 % -> 0 %; little transfer to an emergency brake (+7 pts) |
| Contrastive + reconstruction filtering catches OOD candidates | **Partly:** reconstruction yes (+6 pts on `ood_brake`); the contrastive score almost never fired (< 1 % of replans) |
| Best variant 85.3 % overall | **Not comparable** (different world and metric). My best is counterfactuals WITHOUT the filter, 84.1 % |
| Contingency can be over-conservative | **Reproduced, strongly:** 8-11 pts lost on benign or already-handled scenes; it decides the net result |

### Reading it honestly
* **The filter's net effect is negative here.** It buys +6 pts on emergency brakes and loses 8-9 pts on adversarial
  and fast benign scenes. The trade-off depends entirely on the scenario mix and the threshold; 2 % rejection on real
  windows does not control closed-loop false alarms under shift.
* **The decoder fitted on real data rejects the counterfactual lesson.** On `adv` the reconstruction filter fires on
  11 % of replans (0.7 % on `id`): the hard braking the counterfactuals taught looks "unreal" to an anchor model of
  real futures. Fitting the anchors on real + counterfactual futures would probably fix this and weaken the OOD signal.
* **Without counterfactuals the filter is roughly neutral too:** real-only + filter 82.3 % vs 81.9 %.
* **The contrastive score was useless in my setup.** Its 2 % threshold sits at a negative cosine, and candidates rarely
  fall below it. Hard negatives (perturbed futures of the same scene) would likely be needed.
* **A contingency brake cannot fix late detection:** in `ood_brake` 53 % still crash. The predictor never forecasts
  the brake (the cyan dots in the clip), and the filter fires only once the history already shows hard braking.
* **Toy limits:** 1-D ego control, three cars, scripted agents, an expert with revealed-event knowledge, no diffusion,
  MLPs instead of the paper's architecture, my success metric. Abstract-only rebuild.

## Core module (`oodjpp/models.py`)

```python
"""PyTorch core of a toy "OOD-aware joint prediction and planning with contrastive learning and reconstruction-based
filtering" (Zhang, Shi, Lou, Lv; arXiv 2612.15629, abstract only).

Paper (abstract): a joint prediction-and-planning (JPP) model; Stackelberg-inspired sequential optimisation plus
diffusion models generate COUNTERFACTUAL critical samples; the ENCODER is trained on real + counterfactual samples,
the DECODER learns to RECONSTRUCT ANCHORS from the real dataset; at inference the JPP candidates are FILTERED by
CONTRASTIVE SIMILARITY scores and RECONSTRUCTION ERRORS, and a CONTINGENCY plan takes over when no candidate passes.
Trained on Argoverse 2, closed-loop tests on AV2 / HighD / RounD / NGSIM / nuScenes; best variant 85.3 % overall
successful-accomplishment; the contingency can be over-conservative (unnecessary stops).

Toy mapping (my construction; module sizes, losses, thresholds and the contingency are mine):
    JointPredictor   history features (B, 141) -> MLP trunk -> K = 6 JOINT modes. Each mode = an ego PLAN (30 accels)
                     + predictions of the lead (x) and the neighbour (x, y) over 3 s, plus a mode logit. Agent
                     positions are residuals on constant velocity. Trained winner-takes-all on the joint error.
    joint_repr       mode -> normalised joint trajectory J (4, 30): ego x (integrated plan), lead x, neighbour x, y.
    residual_repr    what both filters see: J minus each agent's constant-velocity extrapolation (x10).
    ContrastScorer   scene encoder f(history) and candidate encoder g(residual J) -> unit vectors; symmetric InfoNCE on
                     (scene, true joint future) pairs. Score s_c = cos(f, g(candidate)): "does this candidate look
                     like a future this scene produces?"
    AnchorAE         residual candidate (120) -> 16-d bottleneck -> residual, trained ONLY on real joint futures ("anchors from the
                     real dataset"). Score s_r = reconstruction MSE: "does this candidate look like real driving?"
    GatedPlanner     candidates sorted by mode probability; the first with s_c >= tau_c AND s_r <= tau_r is executed;
                     if none passes -> contingency plan (constant -6 m/s^2 until the next replan). Thresholds are quantiles on REAL
                     validation windows (2 % rejection each).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from .world import DT, F, FEAT, LANE

K = 6
TIME = torch.arange(1, F + 1, dtype=torch.float32) * DT                    # (F,) seconds after the current step
SCALE = torch.tensor([50.0, 50.0, 50.0, LANE]).view(1, 4, 1)               # normalisation of joint trajectories


def mlp(i, h, o, depth=2):
    layers, c = [], i
    for _ in range(depth):
        layers += [nn.Linear(c, h), nn.LayerNorm(h), nn.GELU()]
        c = h
    return nn.Sequential(*layers, nn.Linear(c, o))


def ego_x(acc, ve):
    """Integrate an acceleration plan (..., F) from speed ve (...) -> ego displacement (..., F) (speed >= 0)."""
    v = F_.relu(ve.unsqueeze(-1) + torch.cumsum(acc, -1) * DT)
    return torch.cumsum(v, -1) * DT


def joint_repr(acc, lead_x, nb_x, nb_y, ve):
    """-> normalised joint trajectory (..., 4, F)."""
    j = torch.stack([ego_x(acc, ve), lead_x, nb_x, nb_y], -2)
    return j / SCALE


def cv_repr(ctx, k=None):
    """Constant-velocity joint trajectory from the current state ctx (B, 7) -> (B, 4, F) or (B, k, 4, F)."""
    t = TIME.view(1, F)
    j = torch.stack([ctx[:, 1:2] * t, (ctx[:, 2:3] - ctx[:, 0:1]) + ctx[:, 3:4] * t,
                     (ctx[:, 4:5] - ctx[:, 0:1]) + ctx[:, 5:6] * t, ctx[:, 6:7].expand(-1, F)], 1) / SCALE
    return j if k is None else j.unsqueeze(1).expand(-1, k, -1, -1)


def residual_repr(J, ctx):
    """What the filters look at: joint trajectory MINUS constant velocity (removes the trivial speed dependence),
    rescaled so that a 1 m (lateral 0.35 m) deviation is ~0.2."""
    cv = cv_repr(ctx, J.shape[1]) if J.dim() == 4 else cv_repr(ctx)
    return (J - cv) * 10.0


def target_repr(y, ve):
    """targets (B, 4, F) = [ego accel, lead x, nb x, nb y] -> normalised joint trajectory (B, 4, F)."""
    return joint_repr(y[:, 0], y[:, 1], y[:, 2], y[:, 3], ve)


# ===================================================================================================== predictor
class JointPredictor(nn.Module):
    """History -> K joint (ego plan, lead, neighbour) futures + mode logits."""

    def __init__(self, width: int = 256, k: int = K):
        super().__init__()
        self.k = k
        self.trunk = mlp(FEAT, width, width, depth=3)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(width, k * 4 * F))
        self.logit = nn.Sequential(nn.GELU(), nn.Linear(width, k))

    def forward(self, feat, ctx):
        """feat (B, 141); ctx (B, 7) = current [xe, ve, xl, vl, xn, vn, yn] (metres, m/s).

        Returns acc (B, K, F) m/s^2, lead_x / nb_x (B, K, F) metres relative to the ego now, nb_y (B, K, F), logits (B, K).
        """
        b = feat.shape[0]
        z = self.trunk(feat)                                               # (B, W)
        r = self.head(z).view(b, self.k, 4, F)
        acc = 5.5 * torch.tanh(r[:, :, 0]) - 2.5                           # in [-8, 3]
        t = TIME.view(1, 1, F)
        lead_cv = (ctx[:, 2] - ctx[:, 0]).view(b, 1, 1) + ctx[:, 3].view(b, 1, 1) * t
        nb_cv = (ctx[:, 4] - ctx[:, 0]).view(b, 1, 1) + ctx[:, 5].view(b, 1, 1) * t
        lead_x = lead_cv + 10.0 * r[:, :, 1]                               # residual on constant velocity
        nb_x = nb_cv + 10.0 * r[:, :, 2]
        nb_y = (ctx[:, 6].view(b, 1, 1) + LANE * r[:, :, 3]).clamp(-0.5, LANE + 0.5)
        return acc, lead_x, nb_x, nb_y, self.logit(z)

    def candidates(self, feat, ctx):
        acc, lx, nx, ny, lg = self(feat, ctx)
        J = joint_repr(acc, lx, nx, ny, ctx[:, 1:2].expand(-1, self.k))    # (B, K, 4, F)
        return acc, J, lg


def predictor_loss(model, feat, ctx, y):
    """Winner-takes-all on the joint error + cross-entropy on the winning mode + ego-accel term."""
    acc, J, lg = model.candidates(feat, ctx)
    Jt = target_repr(y, ctx[:, 1]).unsqueeze(1)                            # (B, 1, 4, F)
    w = torch.tensor([2.0, 1.0, 1.0, 1.0]).view(1, 1, 4, 1)
    err = (F_.smooth_l1_loss(J, Jt.expand_as(J), reduction="none", beta=0.02) * w).mean((-1, -2))   # (B, K)
    best = err.argmin(1)
    i = torch.arange(len(best))
    l_reg = err[i, best].mean()
    l_acc = ((acc[i, best] - y[:, 0]) ** 2).mean() / 25.0
    l_cls = F_.cross_entropy(lg, best)
    return l_reg + l_acc + 0.1 * l_cls, dict(reg=l_reg.item(), acc=l_acc.item(), cls=l_cls.item())


# ===================================================================================================== filters
class ContrastScorer(nn.Module):
    """Scene / joint-candidate embeddings trained with symmetric InfoNCE."""

    def __init__(self, width: int = 256, dim: int = 64, temp: float = 0.1):
        super().__init__()
        self.f = mlp(FEAT, width, dim)
        self.g = mlp(4 * F, width, dim)
        self.temp = temp

    def scene(self, feat):
        return F_.normalize(self.f(feat), dim=-1)

    def cand(self, J):
        return F_.normalize(self.g(J.flatten(-2)), dim=-1)

    def loss(self, feat, R):
        """R: residual joint futures (B, 4, F) of the true futures."""
        zs, zc = self.scene(feat), self.cand(R)                            # (B, D) each
        logits = zs @ zc.T / self.temp                                     # (B, B): positives on the diagonal
        lab = torch.arange(len(zs))
        return 0.5 * (F_.cross_entropy(logits, lab) + F_.cross_entropy(logits.T, lab))

    def score(self, feat, R):
        """feat (B, 141), R residual candidates (B, K, 4, F) -> cosine similarity (B, K)."""
        return (self.scene(feat).unsqueeze(1) * self.cand(R)).sum(-1)


class AnchorAE(nn.Module):
    """Bottleneck auto-encoder of joint futures, fitted on REAL futures only."""

    def __init__(self, width: int = 128, code: int = 16):
        super().__init__()
        self.enc = mlp(4 * F, width, code, depth=1)
        self.dec = mlp(code, width, 4 * F, depth=1)

    def forward(self, J):
        x = J.flatten(-2)
        return self.dec(self.enc(x)).view_as(J)

    def score(self, J):
        """(..., 4, F) -> reconstruction MSE (...)."""
        return ((self(J) - J) ** 2).mean((-1, -2))


# ===================================================================================================== planner
CONTINGENCY_ACC = -6.0


class GatedPlanner(nn.Module):
    """Joint predictor + candidate filter + contingency.

    mode: 'none' (top-1 mode), 'contrast', 'recon' or 'both' (filter by the named scores).
    """

    def __init__(self, pred: JointPredictor, contrast: ContrastScorer | None = None, ae: AnchorAE | None = None,
                 tau_c: float = -1.0, tau_r: float = 1e9, mode: str = "none"):
        super().__init__()
        self.pred, self.contrast, self.ae, self.mode = pred.eval(), contrast, ae, mode
        self.tau_c, self.tau_r = tau_c, tau_r

    @torch.no_grad()
    def forward(self, feat, ctx):
        acc, J, lg = self.pred.candidates(feat, ctx)                       # (B, K, F), (B, K, 4, F), (B, K)
        b, k = lg.shape
        R = residual_repr(J, ctx)
        sc = self.contrast.score(feat, R) if self.contrast is not None else torch.ones(b, k)
        sr = self.ae.score(R) if self.ae is not None else torch.zeros(b, k)
        ok = torch.ones(b, k, dtype=torch.bool)
        if self.mode in ("contrast", "both"):
            ok &= sc >= self.tau_c
        if self.mode in ("recon", "both"):
            ok &= sr <= self.tau_r
        order = lg.argsort(1, descending=True)                             # most likely first
        ok_sorted = ok.gather(1, order)
        first = ok_sorted.float().argmax(1)                                # first passing candidate in that order
        any_ok = ok_sorted.any(1)
        pick = order[torch.arange(b), first]
        plan = acc[torch.arange(b), pick].clone()
        plan[~any_ok] = CONTINGENCY_ACC
        return plan, dict(pick=pick, contingency=~any_ok, sc=sc, sr=sr, ok=ok, acc=acc, J=J, prob=lg.softmax(1))
```
