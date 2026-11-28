# Day 83 - ObsBridge: forecasting pedestrians from a broken history

A toy re-implementation of the core ideas in **"ObsBridge: Observation-Grounded Conditioning for Ego Trajectory
Prediction"** (Zhenhao Wang, Shaofeng Liang, Jiemin Wu, Sijia Chen, Keni Shi, Nan Li, Wenshuo Chen, Bowen Tian,
Runwei Guan, Yutao Yue), [arXiv 2611.32447](https://arxiv.org/abs/2611.32447), submitted 24 Nov 2026. It was rebuilt
from the **abstract only**, with **synthetic** ego-view pedestrian scenes and an **invented** camera and corruption
model. See [SOURCING.md](SOURCING.md). The authors list official code at github.com/shawnliang420/ObsBridge.

![simulation](assets/obsbridge_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* In ego-view pedestrian forecasting, occlusion, limited visibility and tracking errors corrupt the observed history.
  Impute-then-forecast predictors are trained on clean histories and are sensitive to the errors left in recovered
  ones. Auxiliary reconstruction branches compute interactions on raw, corrupted coordinates.
* **ObsBridge** is a flow-based forecaster with observation-grounded historical bridging:
  * a **frozen estimator** recovers history from agent-relative and ego-relative positions, image-plane locations and
    visibility;
  * an **agent-wise curriculum** gradually replaces clean teacher histories with estimated ones before context
    encoding;
  * a **residual geometry adapter** fuses the encoded motion with the original observation evidence;
  * **social attention** conditions the flow-based generator.
* On EgoTraj-TBD it reports **minADE@20 −6.5% and minFDE@20 −8.7%**, and SOTA "across multiple benchmarks".

## Folder structure
```
day-83-obsbridge/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / config.yaml / requirements.txt
├── ob/
│   ├── scene.py       # social-force pedestrians + moving ego, 90° camera, occlusion / track loss / depth noise / ID switches
│   └── model.py       # PyTorch core: HistoryEstimator, curriculum_mix, GeometryAdapter, FlowHead, ObsBridgeNet
├── train.py           # --run estimator | clean | est | curr | est_ad | obsbridge
├── evaluate.py        # all runs -> results/summary.json, RESULTS.md (scene-bootstrap CIs), per_agent.npz
├── simulate.py        # OpenCV "AI in action": camera + tracker, two bird's-eye forecasts, live telemetry
├── make_diagram.py    # assets/architecture.png
├── run_all.sh         # the training queue used here (2 parallel CPU queues)
├── tests/test_obsbridge.py   # 10 tests
├── results/           # summary.json, RESULTS.md, clips.json, per_agent.npz, logs/, ckpt/*.pt
└── assets/            # obsbridge_simulation.gif / .mp4 / still.png / architecture.png
```

## Run
```bash
pip install -r requirements.txt
python train.py --run estimator --threads 2   # ~5 min; generates 16k + 2k scenes (~1 min) and caches estimated histories
python train.py --run obsbridge --seed 0      # ~4 CPU-min (1 thread, 12k steps); same for clean / est / curr / est_ad
python evaluate.py                            # ~3 min for 15 models
python simulate.py --out assets/obsbridge_simulation.gif --mp4 assets/obsbridge_simulation.mp4   # ~4 min
pytest -q tests
```

## The toy setup
* **World:** an ego walks forward (0.4-1.4 m/s, slowly drifting yaw) among 4-10 pedestrians in a social-force model
  (goal attraction, mutual and ego repulsion). The pedestrians turn and stop at random, so futures are multimodal.
  dt = 0.4 s, 8 observed steps (3.2 s), 12 future steps (4.8 s). There are 16,000 training and 2,000 held-out scenes.
* **Camera and corruption (my construction):**
  * 90° field of view and 0.5-15 m range.
  * Occlusion when the angular extent overlaps a closer pedestrian (85%).
  * Track-loss bursts of 1-4 steps for 30% of agents, plus 8% random misses.
  * Depth noise σ = 0.05 + 0.03·r and bearing noise 0.6°.
  * 4% identity switches.
  * Overall, **64.6% of history steps are detected**, and **57% of agents are "heavy"** (seen in ≤4 of 8 steps, or
    not at the current step).
* **Inputs per step (7 features):** position in the current ego frame, position in that step's ego frame, bearing,
  inverse depth (≈ box height) and the visibility flag. Missed steps are zeros.
* **Frozen estimator:** a 2-layer BiGRU (246k params) trained with L1 against clean history, then frozen. Its error is
  0.28 m over the history and **0.44 m at the current step** (heavy 0.61, light 0.21).
* **Predictor (`ob/model.py`):** an MLP motion encoder, the optional residual geometry adapter (zero-init, gated), a
  2-layer social Transformer over agents and a rectified-flow head. Sampling uses 20 draws with 10 Euler steps. 196k
  params without the adapter, 224k with it.
* **Configurations:** all of them are evaluated on the estimator's recovered history.
  * `clean`: trained only on clean history (impute, then forecast).
  * `est`: trained on estimated history from step 0.
  * `curr`: agent-wise curriculum, p(estimated) ramped from 0 to 1 between 10% and 60% of training.
  * `est_ad`: estimated history plus the adapter.
  * `obsbridge`: curriculum plus adapter.
  * Oracle: the clean model given the clean history.
  * Training: 12,000 steps of 64 scenes, AdamW 2e-3 with one-cycle decay, 3 seeds each.

## Results (2,000 held-out scenes, 9,856 pedestrians, mean of 3 seeds)
Full tables are in [results/RESULTS.md](results/RESULTS.md).

| Configuration | minADE@20 | minFDE@20 | heavy ADE | heavy FDE | light ADE | light FDE |
|---|---|---|---|---|---|---|
| trained on clean history (baseline) | 1.169 | 1.493 | 1.375 | 1.693 | 0.897 | 1.226 |
| trained on estimated history | 0.898 | 1.189 | 1.014 | 1.295 | 0.744 | 1.048 |
| + agent-wise curriculum | 0.899 | 1.188 | 1.018 | 1.297 | 0.742 | 1.042 |
| + geometry adapter (no curriculum) | 0.878 | 1.173 | 0.988 | 1.268 | 0.731 | 1.047 |
| **curriculum + adapter (ObsBridge-style)** | **0.878** | **1.171** | 0.990 | 1.269 | 0.728 | 1.041 |
| *oracle: clean model, clean history* | *0.506* | *0.858* | *0.513* | *0.869* | *0.496* | *0.843* |

Per-seed standard deviations are 0.000-0.010 m. Paired differences are seed-averaged per agent, with 95% CIs from a
scene bootstrap.

| Claim / component | This toy |
|---|---|
| ObsBridge beats impute-then-forecast (paper: ADE −6.5%, FDE −8.7%) | **Reproduced, and larger:** ADE −25.0% (CI −0.303..−0.281 m), FDE −21.5% (CI −0.339..−0.306 m) |
| Training on estimated histories is what matters | **Yes, it carries almost everything:** `est` vs `clean` ADE −23.2% |
| Agent-wise curriculum (gradual vs abrupt switch) | **No measurable effect:** `curr` vs `est` +0.1% ADE (CI −0.002..+0.004 m); `obsbridge` vs `est_ad` 0.0% |
| Residual geometry adapter (raw evidence back in) | **Small, consistent gain:** −2.3% ADE (CI −0.025..−0.016 m), −1.3% FDE. Heavy agents −2.5%, light −1.7% |

### Reading it honestly
* **Why the gain is larger than the paper's:** my corruption is heavy (57% of agents heavily corrupted, 0.44 m
  current-step error), and the clean-trained baseline has never seen a recovered history. Its 20 samples scatter
  widely, as the red fan in the clip shows. The effect size depends on how corrupted the deployment histories are.
* **The curriculum's job may be optimisation stability in a bigger model.** Here a 224k-param model trained on
  estimated histories from step 0 converges just as well. My result does not test that, and it does not contradict
  the paper. It just does not confirm the curriculum.
* **The adapter helps, but the estimator is the bottleneck.** The oracle is 0.37 m better than every deployable
  model. Raw evidence adds 0.02 m.
* **Per pedestrian, the baseline still wins 32% of the time** (heavy 30%, light 35%). Over whole clips it lost all 99
  pool scenes (first 8 frames scored).
* **Toy limits:** invented camera, crowds and corruption. 2D positions only, no image appearance features. A small
  MLP/GRU estimator. No benchmark data. 12k CPU steps, 3 seeds. Not comparable to the paper's numbers.
* **Clip choice:** scene 1 is random (seed 83). Scene 2 is the median of the 99 pool wins. Scene 3 is the pool's
  smallest advantage, because there were no losses. Within clips the baseline wins 14, 11 and 8 of 40 frames.

## Core module (`ob/model.py`)
```python
"""PyTorch core of an ObsBridge-style forecaster: observation-grounded historical bridging for ego-view pedestrian
trajectory prediction.  Re-implementation from the ABSTRACT of arXiv 2611.32447 (Wang, Liang, Wu, Chen, Shi, Li, Chen,
Tian, Guan, Yue, "ObsBridge: Observation-Grounded Conditioning for Ego Trajectory Prediction").

What the abstract states, and where it lives in this file:
  (1) a FROZEN ESTIMATOR recovers historical motion from agent-relative and ego-relative positions, image-plane
      locations and visibility states                                                   -> class HistoryEstimator
  (2) an AGENT-WISE CURRICULUM gradually replaces clean teacher histories with complete estimated histories before
      context encoding                                                                   -> curriculum_mix()
  (3) a RESIDUAL GEOMETRY ADAPTER fuses the encoded motion with the original observation evidence
                                                                                         -> class GeometryAdapter
  (4) SOCIAL ATTENTION aggregates the representations, which condition a FLOW-BASED trajectory generator
                                                                                         -> ObsBridgeNet, FlowHead
Everything below the level of those sentences (sizes, MLP motion encoder, rectified-flow path, 10 Euler steps,
gating form, curriculum schedule) is my construction.

Shapes (B scenes, N = 10 agent slots, T = 8 observed steps, H = 12 future steps, F = 7 observation features,
D = 64 model width, K = 20 samples):

    feats  (B, N, T, F)  raw detections in the t0 ego frame + per-step ego frame + image plane + visibility
    hist   (B, N, T, 2)  history the predictor is conditioned on (clean teacher OR estimated)
    anchor (B, N, 2)     = hist[:, :, -1]: everything is predicted relative to it
    motion encoder       MLP over [hist - anchor, diff(hist)]                        -> m   (B, N, D)
    geometry adapter     MLP over observation evidence (relative to anchor), gated   -> m + g * W o
    social attention     2 Transformer layers over agents (padding mask), + anchor embedding -> s (B, N, D)
    flow head            v_theta(x_t, t, [m, s]) on x = (future - anchor) / 3 m, flattened (H*2 = 24)
                         train: x_t = (1 - t) x0 + t x1, x0 ~ N(0, I), loss || v_theta - (x1 - x0) ||^2
                         sample: Euler-integrate dx/dt = v_theta from fresh noise, K draws -> K futures
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scene import N_FEAT, T_FUT, T_OBS

SCALE = 3.0                                     # metres per unit for the flow target


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def norm_feats(feats):
    """(.., T, 7) -> scaled features: positions / 10 m, u and 1/r as is, visibility flag."""
    s = feats.new_tensor([0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0])
    return feats * s


# ============================================================================================= (1) estimator
class HistoryEstimator(nn.Module):
    """Bidirectional GRU over one agent's T detection steps -> recovered positions for ALL T steps.

    Invisible steps enter as zeros with vis = 0, so the GRU must interpolate gaps, extrapolate a lost tail and
    down-weight identity-switch outliers. Trained once with L1 against clean history, then FROZEN.
    Output = mean of visible detections (a crude anchor) + learned correction, which keeps it well conditioned.
    """

    def __init__(self, h=96):
        super().__init__()
        self.gru = nn.GRU(N_FEAT, h, num_layers=2, batch_first=True, bidirectional=True)
        self.out = mlp(2 * h, h, 2)

    def forward(self, feats):                    # (B, N, T, F) -> (B, N, T, 2)
        B, N, T, _ = feats.shape
        x = norm_feats(feats).reshape(B * N, T, -1)
        vis = feats[..., 6:7].reshape(B * N, T, 1)
        base = (feats[..., :2].reshape(B * N, T, 2) * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp(min=1)
        h, _ = self.gru(x)
        return (base + self.out(h) * 3.0).reshape(B, N, T, 2)


# ============================================================================================= (2) curriculum
def curriculum_p(step, total, start=0.1, end=0.6):
    """Probability that an agent gets its ESTIMATED history (instead of the clean teacher) at this step."""
    return float(min(max((step / total - start) / (end - start), 0.0), 1.0))


def curriculum_mix(clean, est, p):
    """Agent-wise replacement: each agent independently takes est with prob p.  (B, N, T, 2) x2 -> (B, N, T, 2)"""
    pick = (torch.rand(clean.shape[:2], device=clean.device) < p).float()[..., None, None]
    return pick * est + (1 - pick) * clean


# ============================================================================================= (3) adapter
class GeometryAdapter(nn.Module):
    """Residual geometry adapter: m <- m + sigmoid(W_g [m, o]) * W_o o,  o = MLP(observation evidence).

    The evidence is the RAW detection sequence (not the estimate) re-centred on the anchor, plus the per-step ego-frame
    position, image-plane bearing, inverse depth and visibility. W_o is zero-initialised, so training starts from the
    plain motion encoding and the adapter only adds what the raw evidence explains beyond the recovered history
    (e.g. "this tail was never seen", "this step jumped = probably an ID switch").
    """

    def __init__(self, d):
        super().__init__()
        self.enc = mlp(T_OBS * N_FEAT, 2 * d, d)
        self.gate = nn.Linear(2 * d, d)
        self.proj = nn.Linear(d, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, m, feats, anchor):         # m (B, N, D), feats (B, N, T, F), anchor (B, N, 2)
        vis = feats[..., 6:7]
        f = feats.clone()
        f[..., :2] = (feats[..., :2] - anchor[:, :, None]) * vis                   # evidence relative to the anchor
        o = self.enc(norm_feats(f).flatten(2))                                     # (B, N, D)
        g = torch.sigmoid(self.gate(torch.cat([m, o], -1)))
        return m + g * self.proj(o)


# ============================================================================================= (4) social + flow
class FlowHead(nn.Module):
    """Velocity field v_theta(x_t, t | c) for rectified flow matching over the flattened future (H*2)."""

    def __init__(self, c, w=192):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(T_FUT * 2 + 32 + c, w), nn.GELU(), nn.Linear(w, w), nn.GELU(),
                                 nn.Linear(w, w), nn.GELU(), nn.Linear(w, T_FUT * 2))

    @staticmethod
    def t_emb(t):                                # (M,) -> (M, 32) sinusoidal
        f = torch.exp(torch.arange(16, device=t.device) * (-math.log(1000.0) / 15))
        a = t[:, None] * 1000.0 * f[None]
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, x, t, c):                  # x (M, 24), t (M,), c (M, C) -> (M, 24)
        return self.net(torch.cat([x, self.t_emb(t), c], -1))


class ObsBridgeNet(nn.Module):
    """adapter=False gives the plain flow forecaster (motion encoder + social attention + flow head)."""

    def __init__(self, d=64, adapter=True):
        super().__init__()
        self.motion = mlp(T_OBS * 4, 128, d)
        self.adapter = GeometryAdapter(d) if adapter else None
        self.pos = mlp(2, 32, d)
        layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True, norm_first=True)
        self.social = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.flow = FlowHead(2 * d)

    def context(self, hist, feats, mask):
        anchor = hist[:, :, -1]                                                    # (B, N, 2)
        rel = hist - anchor[:, :, None]                                            # (B, N, T, 2)
        vel = torch.diff(hist, dim=2, prepend=hist[:, :, :1])                      # (B, N, T, 2)
        m = self.motion(torch.cat([rel / SCALE, vel], -1).flatten(2))              # (B, N, D)
        if self.adapter is not None:
            m = self.adapter(m, feats, anchor)
        tok = m + self.pos(anchor / 10.0)
        pad = ~mask
        pad = pad & ~(pad.all(1, keepdim=True))                                    # never mask a whole scene
        s = self.social(tok, src_key_padding_mask=pad)                             # (B, N, D)
        return torch.cat([m, s], -1), anchor                                       # (B, N, 2D)

    def loss(self, hist, feats, fut, mask):
        c, anchor = self.context(hist, feats, mask)
        x1 = ((fut - anchor[:, :, None]) / SCALE).flatten(2)[mask]                 # (M, 24)
        c = c[mask]
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), device=x1.device)
        xt = (1 - t[:, None]) * x0 + t[:, None] * x1
        return F.mse_loss(self.flow(xt, t, c), x1 - x0)

    @torch.no_grad()
    def sample(self, hist, feats, mask, k=20, steps=10, gen=None):
        """-> (B, N, K, H, 2) futures in the t0 ego frame."""
        c, anchor = self.context(hist, feats, mask)
        B, N, C = c.shape
        cc = c[:, :, None].expand(B, N, k, C).reshape(-1, C)
        x = torch.randn(len(cc), T_FUT * 2, generator=gen, device=c.device)
        for i in range(steps):
            t = torch.full((len(cc),), i / steps, device=c.device)
            x = x + self.flow(x, t, cc) / steps
        return x.reshape(B, N, k, T_FUT, 2) * SCALE + anchor[:, :, None, None]


def min_ade_fde(pred, fut, mask):
    """pred (B, N, K, H, 2), fut (B, N, H, 2), mask (B, N) -> per-agent minADE, minFDE (M,) each."""
    d = torch.linalg.norm(pred - fut[:, :, None], dim=-1)                          # (B, N, K, H)
    ade, fde = d.mean(-1).min(-1).values, d[..., -1].min(-1).values
    return ade[mask], fde[mask]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    B, N = 2, 10
    feats, hist = torch.randn(B, N, T_OBS, N_FEAT), torch.randn(B, N, T_OBS, 2)
    fut, mask = torch.randn(B, N, T_FUT, 2), torch.rand(B, N) > 0.3
    est = HistoryEstimator()
    print("estimator", n_params(est), tuple(est(feats).shape))
    for a in (False, True):
        m = ObsBridgeNet(adapter=a)
        print("adapter", a, f"{n_params(m):,}", m.loss(hist, feats, fut, mask).item(), tuple(m.sample(hist, feats, mask).shape))
```

(scene.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo / zip.)
