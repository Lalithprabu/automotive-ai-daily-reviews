# Day 97 - Scene-level conformal guarantees for BEV object detection, with per-axis uncertainty scales

A toy re-implementation of **"Scene-Level Conformal Guarantees for Bird's-Eye-View Object Detection with Per-Axis
Uncertainty Scales"** (Mehak Saleem, Eunjeong Hyeon; cs.CV), [arXiv 2612.12332](https://arxiv.org/abs/2612.12332),
listed 9 Dec 2026. Rebuilt from the **abstract only**: the method details, detectors and tables were not readable from
here and no code was found. The world is a **synthetic LiDAR BEV world** with weather and a shared sensor bias per
scene. Everything trains on 2 CPUs in about 25 minutes. See [SOURCING.md](SOURCING.md).

![simulation](assets/scenecp_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Planners act on predicted BEV boxes; an **underestimated** box can cause an unsafe manoeuvre.
* Standard conformal prediction (CP) expands boxes so the true box is inside with a chosen probability, but **only on
  average over objects**. Objects in one scene share weather, traffic and sensor state, so failures **cluster in hard
  scenes**.
* The guarantee moves **from the object to the scene**: in a new scene, a prescribed **fraction of the objects** lie
  entirely inside their expanded boxes. Post hoc, for any detector.
* **Per-axis adaptive uncertainty scaling**: separate longitudinal and lateral margins per object, to avoid
  over-conservative regions.
* 4 detectors on nuScenes and Waymo: **+15.6 to +34.8 pts** of scenes meeting the within-scene target vs object-level
  and hierarchical CP; **median area ratio -18.8 % to -44 %** vs unscaled calibration.

## Folder structure
```
day-97-scenecp/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt / run_all.sh
├── scenecp/
│   ├── world.py      # synthetic LiDAR BEV scenes: weather, shared sensor bias, edge returns, proposals
│   └── models.py     # PyTorch core: BoxRefiner (PointNet + per-axis scale head), axis excess, scores,
│                     # object / hierarchical / scene-level conformal calibrators, SceneConformalDetector
├── train.py          # --run data | --run model --family S|L --seed N
├── evaluate.py       # --part test (per detector) | report
├── simulate.py       # OpenCV "AI in action": object-level vs scene-level boxes on a clear -> rain -> fog drive
├── make_diagram.py   # assets/architecture.png
├── tests/test_scenecp.py      # 10 tests
├── results/          # summary.json, RESULTS.md, test_*.json, clip.json, logs/, ckpt/
└── assets/           # scenecp_simulation.gif / .mp4, still_clear/rain/fog.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~15 s) -> 6 detectors (2 queues) -> calibrate/test -> report -> clip -> diagram -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **Scenes:** one LiDAR sweep, ego at the origin, objects 4-62 m ahead and +-26 m to the side; 3-20 objects (car 60 %,
  truck 12 %, cyclist 10 %, pedestrian 18 %), ~10 detected per scene. **Weather per scene:** clear 50 % / rain 30 % /
  fog 20 %, setting point noise (x1 / 1.8 / 3), keep rate (0.9 / 0.65 / 0.4) and clutter. **Shared, unobservable sensor
  error per scene:** extrinsic yaw bias N(0, 2.5 mrad x noise) and range bias N(0, 5 cm x noise). Returns lie on the
  sensor-facing edges, 25 % of objects are partly occluded, objects with < 3 returns are not detected.
* **Detector:** a coarse proposal (centre of returns + noise, class-prior size, noisy yaw) refined by a PointNet
  (`BoxRefiner`), two sizes: **S** (18 k params) and **L** (171 k). Its scale head predicts (sigma_long, sigma_lat),
  trained as the 90 % quantile of the axis excess. Train / cal / test: 4,000 / 1,500 / 2,000 scenes (40 k / 15 k /
  19.5 k objects), 3 seeds per size.
* **Score:** e_long, e_lat = how far the true box's corners stick out of the predicted box along / across its heading.
  Per-axis score s = max(e_long / sigma_long, e_lat / sigma_lat); expanding by margins q x sigma_a contains the truth
  iff s <= q. Ablations: isotropic (one adaptive scale = max sigma) and unscaled (one margin in metres).
* **Calibrators:** object-level CP (90 % quantile of pooled object scores); hierarchical CP (same, objects weighted
  1 / n_j); **scene-level CP** (per scene, S_j = the ceil(0.9 n_j)-th smallest score, then the ceil((J+1) 0.9)-th
  smallest S_j: for a new exchangeable scene, P(>= 90 % of its objects covered) >= 90 %); and an "object-matched"
  check: object-level CP with its level raised on the calibration set until 90 % of calibration scenes pass.
* Each number: mean over 3 seeds x 50 calibration draws of 750 scenes.

## Results (detector L; S in [results/RESULTS.md](results/RESULTS.md))

| calibrator | scaling | scenes with >= 90 % covered | fog scenes | objects covered | median area ratio | cars |
|---|---|---|---|---|---|---|
| object-level CP | unscaled | 63.1 % | 19.9 % | 90.7 % | 2.92 | 2.92 |
| object-level CP | per-axis | 59.4 % | 41.5 % | 90.3 % | 2.41 | 2.07 |
| hierarchical CP | per-axis | 60.6 % | 42.7 % | 90.6 % | 2.43 | 2.09 |
| scene-level CP | unscaled | 90.5 % | 74.6 % | 97.7 % | 5.43 | 5.42 |
| scene-level CP | isotropic | 91.0 % | 85.6 % | 97.7 % | 3.67 | 2.88 |
| **scene-level CP** | **per-axis** | **90.8 %** | 83.1 % | 97.7 % | **3.20** | **2.65** |
| object-matched | per-axis | 91.1 % | 83.5 % | 97.7 % | 3.22 | 2.67 |

* Detector S: scene CP per-axis 90.6 % vs 61.2 % (object) / 62.6 % (hierarchical); area 5.81 -> 3.71 (-36 %).
* beta = 0.8 (L): scene CP 90.0 % of scenes vs 84.0 % for object CP; area 3.65 -> 2.56 with per-axis scales.
* Learned scales (L): truck (2.00, 0.76) m, car (0.69, 0.55), pedestrian (0.43, 0.34); clear (0.62, 0.38) vs fog
  (1.16, 0.89).
* Seed spread of scene CP per-axis: 90.1-91.5 % of scenes. Refiner: 1.0 ms per scene of 10 objects on 1 CPU thread
  (S: 0.28 ms); calibration itself is a sort.
* Clip (drive seed 7, not selected): 99 / 105 frames meet 90 % with scene CP vs 62 / 105 with object CP; median area
  x4.96 vs x3.44.

| Claim (abstract) | This toy |
|---|---|
| Object-level CP misses the within-scene target in many scenes | **Yes:** 59-63 % of scenes pass at 90 % object coverage; fog scenes 20-42 % |
| Scene-level CP raises the share of scenes meeting the target by 15.6-34.8 pts | **Reproduced, within range:** +25 to +31 pts (L), +26 to +29 (S), across scalings and both baselines |
| Hierarchical CP is not enough | **Yes:** +1-3 pts over object-level, it still targets average coverage |
| Per-axis scaling cuts median area 18.8-44 % vs unscaled | **Reproduced:** -41 % (L), -36 % (S); cars -51 % (L) |

### Reading it honestly
* **The guarantee is paid for in area.** To get 90 % of objects in 90 % of scenes, scene CP covers 97.7 % of objects,
  and its boxes are ~33 % larger than object-level CP's (median x3.20 vs x2.41).
* **The same boxes came out of a tuned object-level quantile.** Raising the object-level level on the calibration
  set until 90 % of calibration scenes pass gave q and areas within 1 %. What scene-level CP adds is the stated rule
  and a finite-sample guarantee at the scene level, not tighter boxes.
* **Most of the area saving is adaptivity, not "per-axis".** An isotropic adaptive scale already gets x3.67; splitting
  it by axis gets x3.20 (-13 %). Trucks benefit most (sigma_long is 2.6x sigma_lat).
* **Marginal over scenes, not per condition.** Fog scenes reach 83 % (L) and 76 % (S), clear ones 95-97 %. A
  per-weather target would need per-condition calibration (Mondrian-style), which costs more calibration data.
* **Exchangeability is the whole contract.** The guarantee holds for scenes drawn like the calibration set; under a
  new sensor, city or weather mix it is void. My test scenes come from the same simulator.
* **Clustering diagnostics are softer than expected.** The 10 % worst test scenes hold 26 % (L) / 31 % (S) of
  object-level misses vs 24 % if misses were spread at random; the per-weather breakdown shows the clustering more
  clearly (object coverage 93 % clear vs 85 % fog).
* **Toy limits:** synthetic 2-D returns, perfect detection of objects with >= 3 points (no false positives, missed
  objects are not counted), a 2-stage PointNet instead of the paper's 4 detectors, no tracking across frames. Score,
  scale head, calibration rule and beta / alpha are mine.

## Core module (`scenecp/models.py`)

```python
"""PyTorch core of a toy "scene-level conformal guarantees for BEV object detection with per-axis uncertainty scales".

Paper (Saleem, Hyeon; arXiv 2612.12332, abstract only):
    * planners use predicted BEV boxes; an UNDER-estimated box can cause an unsafe manoeuvre, so we want statistical
      bounds on box error.
    * standard conformal prediction (CP) inflates boxes so the true box is contained with a chosen probability, but
      only ON AVERAGE OVER OBJECTS. Objects in a scene share weather, traffic and sensor state, so misses CLUSTER in
      hard scenes.
    * the guarantee is lifted from the object to the SCENE: in a new scene, a prescribed FRACTION of the objects lies
      entirely inside its expanded box (with a stated probability over scenes). Post hoc, any detector.
    * PER-AXIS ADAPTIVE UNCERTAINTY SCALING: separate longitudinal and lateral margins per object, to avoid
      over-conservative boxes. Claimed: +15.6 to +34.8 pts of scenes meeting the target vs object-level and
      hierarchical CP; median area ratio -18.8 to -44 % vs unscaled calibration (4 detectors, nuScenes + Waymo).

Toy mapping (my construction; the paper's score, quantile rule and scale estimator were not readable):
    BoxRefiner      second-stage detector head. Points of one object in its proposal frame (N, 64, 2) + mask
                    (N, 64) + global features (N, 10) -> PointNet (shared MLP, masked max+mean pool) -> MLP ->
                    box residual (dx, dy, dlog l, dlog w, dyaw) and TWO SCALES (sigma_long, sigma_lat) > 0.
                    sigma_a is trained as the 90 % quantile (pinball loss) of the axis excess e_a below, i.e. "how
                    far past my predicted edge can the true box stick out along this axis".
    axis_excess     true box corners expressed in the PREDICTED box frame (u along the predicted heading, v across):
                        e_long = max_c |u_c| - l_hat / 2,   e_lat = max_c |v_c| - w_hat / 2          (N, 2)
                    the true box is inside a box grown by margins (m_long, m_lat) iff e_long <= m_long and
                    e_lat <= m_lat.
    score           s_i = max(e_long / sigma_long, e_lat / sigma_lat)           (per-axis scaled)
                          max(e_long, e_lat) / sigma_iso, sigma_iso = max(sigma) (isotropic adaptive, ablation)
                          max(e_long, e_lat)                                   (unscaled: one margin in metres)
                    expanding with margins m_a = q * sigma_a contains the truth iff s_i <= q.
    calibrators     object-level CP: q = ceil((n+1)(1-a))-th smallest object score (pooled over objects)
                    hierarchical CP: same quantile, objects weighted 1 / n_j so every scene counts once
                    SCENE-LEVEL CP:  per calibration scene j, S_j = ceil(beta * n_j)-th smallest object score
                                     ( = the smallest q that covers a beta fraction of that scene's objects),
                                     q = ceil((J+1)(1-alpha))-th smallest S_j.
                                     For a new exchangeable scene: P( covered fraction >= beta ) >= 1 - alpha.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .world import FEAT_G

TAU = 0.9                               # quantile the scale head is trained for
SIG_MIN = 0.03                          # metres


# ============================================================================================= detector head
class BoxRefiner(nn.Module):
    """PointNet second stage: proposal-frame points -> refined BEV box + per-axis uncertainty scales."""

    def __init__(self, width: int = 64, depth: int = 2):
        super().__init__()
        layers, c = [], 2
        for _ in range(depth):
            layers += [nn.Linear(c, width), nn.GELU()]
            c = width
        layers += [nn.Linear(c, 2 * width), nn.GELU()]
        self.point = nn.Sequential(*layers)                         # shared per-point MLP: (N, P, 2) -> (N, P, 2w)
        self.head = nn.Sequential(nn.Linear(4 * width + FEAT_G, 2 * width), nn.GELU(),
                                  nn.Linear(2 * width, 2 * width), nn.GELU())
        self.box = nn.Linear(2 * width, 5)                          # dx, dy, dlog l, dlog w, dyaw
        self.scale = nn.Sequential(nn.Linear(2 * width + 5, width), nn.GELU(), nn.Linear(width, 2))

    def forward(self, pts, mask, glob):
        """pts (N, P, 2) metres in the proposal frame, mask (N, P) bool, glob (N, 10).

        Returns box residual (N, 5) and sigma (N, 2) = (sigma_long, sigma_lat) in metres.
        """
        h = self.point(pts / 5.0)                                   # (N, P, 2w)
        m = mask[..., None].float()
        hmax = (h - 1e4 * (1 - m)).amax(1)                          # masked max pool  (N, 2w)
        hmean = (h * m).sum(1) / m.sum(1).clamp_min(1)              # masked mean pool (N, 2w)
        z = self.head(torch.cat([hmax, hmean, glob], 1))            # (N, 2w)
        res = self.box(z)
        # the scale head sees the features and the (detached) residual; it never pushes on the box regressor
        sig = F.softplus(self.scale(torch.cat([z.detach(), res.detach()], 1))) + SIG_MIN
        return res, sig


def decode(prop, res):
    """Proposal (N, 5) [x, y, l, w, yaw] + residual (N, 5) -> predicted box (N, 5) in the ego frame."""
    x, y, l, w, yaw = prop.unbind(1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx, dy = res[:, 0], res[:, 1]
    return torch.stack([x + c * dx - s * dy, y + s * dx + c * dy, l * res[:, 2].exp(), w * res[:, 3].exp(),
                        yaw + 0.5 * torch.tanh(res[:, 4])], 1)


def wrap_half_pi(a):
    """Box yaw is symmetric under +pi: wrap differences to [-pi/2, pi/2)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def box_targets(prop, gt):
    """Residual targets in the proposal frame (N, 5); yaw target is the wrapped angle difference."""
    c, s = torch.cos(prop[:, 4]), torch.sin(prop[:, 4])
    qx, qy = gt[:, 0] - prop[:, 0], gt[:, 1] - prop[:, 1]
    return torch.stack([c * qx + s * qy, -s * qx + c * qy, (gt[:, 2] / prop[:, 2]).log(), (gt[:, 3] / prop[:, 3]).log(),
                        wrap_half_pi(gt[:, 4] - prop[:, 4])], 1)


def corners(b):
    """(N, 5) boxes -> (N, 4, 2) corners."""
    x, y, l, w, yaw = b.unbind(1)
    c, s = torch.cos(yaw), torch.sin(yaw)
    dx = torch.stack([l / 2, -l / 2, -l / 2, l / 2], 1)
    dy = torch.stack([w / 2, w / 2, -w / 2, -w / 2], 1)
    return torch.stack([x[:, None] + c[:, None] * dx - s[:, None] * dy, y[:, None] + s[:, None] * dx + c[:, None] * dy], -1)


def axis_excess(pred, gt):
    """True-box corners in the predicted-box frame -> per-axis excess (N, 2) in metres (<= 0 means inside)."""
    cg = corners(gt)                                                # (N, 4, 2)
    c, s = torch.cos(pred[:, 4])[:, None], torch.sin(pred[:, 4])[:, None]
    qx, qy = cg[..., 0] - pred[:, 0:1], cg[..., 1] - pred[:, 1:2]
    u, v = c * qx + s * qy, -s * qx + c * qy                        # (N, 4)
    return torch.stack([u.abs().amax(1) - pred[:, 2] / 2, v.abs().amax(1) - pred[:, 3] / 2], 1)


def losses(model, batch):
    """Box regression (smooth L1) + pinball loss of the scales on the axis excess (stop-gradient on the box)."""
    res, sig = model(batch["pts"], batch["mask"], batch["glob"])
    tgt = box_targets(batch["prop"], batch["gt"])
    l_box = F.smooth_l1_loss(res[:, :4], tgt[:, :4], beta=0.2) + F.smooth_l1_loss(0.5 * torch.tanh(res[:, 4]), tgt[:, 4], beta=0.05)
    with torch.no_grad():
        e = axis_excess(decode(batch["prop"], res), batch["gt"])
    d = e - sig
    l_sig = torch.maximum(TAU * d, (TAU - 1) * d).mean()
    return l_box, l_sig


# ============================================================================================= scores
def scores(e, sig, mode):
    """Nonconformity score per object. e, sig: (N, 2) numpy. mode: 'axis' | 'iso' | 'unscaled'."""
    if mode == "axis":
        return np.max(e / sig, 1)
    if mode == "iso":
        return np.max(e, 1) / np.max(sig, 1)
    return np.max(e, 1)


def scales(sig, mode):
    """Per-object per-axis scale that multiplies q to give the margins (N, 2)."""
    if mode == "axis":
        return sig
    if mode == "iso":
        return np.repeat(np.max(sig, 1, keepdims=True), 2, 1)
    return np.ones_like(sig)


# ============================================================================================= calibrators
def conformal_rank(n, level):
    """Index (1-based) of the split-conformal quantile among n scores."""
    return min(n, int(math.ceil((n + 1) * level)))


def object_cp(s, level):
    """Object-level split CP: P(s_new <= q) >= level marginally over objects."""
    return np.sort(s)[conformal_rank(len(s), level) - 1]


def hierarchical_cp(s, scene, level):
    """Hierarchical (two-level) CP: weighted quantile with w_i = 1 / n_j(i), so each scene has total weight 1.
    Targets marginal coverage of 'a random object of a random new scene' (scene-weighted object coverage)."""
    _, inv, cnt = np.unique(scene, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    J = len(cnt)
    o = np.argsort(s)
    cw = np.cumsum(w[o])
    k = np.searchsorted(cw, min(J, level * (J + 1)) - 1e-9)
    return s[o][min(k, len(s) - 1)]


def scene_scores(s, scene, beta):
    """S_j = ceil(beta * n_j)-th smallest score of scene j: the smallest q covering a beta fraction of its objects."""
    out = []
    for j in np.unique(scene):
        sj = np.sort(s[scene == j])
        out.append(sj[int(math.ceil(beta * len(sj) - 1e-9)) - 1])
    return np.asarray(out)


def scene_cp(s, scene, beta, alpha):
    """Scene-level CP: P_new scene( fraction of objects with s <= q  >=  beta ) >= 1 - alpha."""
    S = scene_scores(s, scene, beta)
    return np.sort(S)[conformal_rank(len(S), 1 - alpha) - 1]


def expand(pred, scale, q, min_dim=0.1):
    """Grow (or shrink, if q < 0) each predicted box by margins q * scale (N, 2) on each side. numpy (N, 5)."""
    out = pred.copy()
    out[:, 2] = np.maximum(pred[:, 2] + 2 * q * scale[:, 0], min_dim)
    out[:, 3] = np.maximum(pred[:, 3] + 2 * q * scale[:, 1], min_dim)
    return out


class SceneConformalDetector(nn.Module):
    """Deployment wrapper: frozen refiner + calibrated scene-level q -> predicted and guaranteed (expanded) boxes."""

    def __init__(self, refiner: BoxRefiner, q: float, mode: str = "axis"):
        super().__init__()
        self.refiner, self.mode = refiner.eval(), mode
        self.register_buffer("q", torch.tensor(float(q)))

    @torch.no_grad()
    def forward(self, pts, mask, glob, prop):
        res, sig = self.refiner(pts, mask, glob)
        pred = decode(prop, res)
        sc = torch.from_numpy(scales(sig.numpy(), self.mode)).float()
        grown = pred.clone()
        grown[:, 2] = (pred[:, 2] + 2 * self.q * sc[:, 0]).clamp_min(0.1)
        grown[:, 3] = (pred[:, 3] + 2 * self.q * sc[:, 1]).clamp_min(0.1)
        return pred, grown, sig
```

(world.py, train.py, evaluate.py, make_diagram.py and the tests are in the repo.)
