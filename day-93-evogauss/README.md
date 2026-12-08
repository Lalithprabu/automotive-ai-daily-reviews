# Day 93 - EvoGauss: forecast occupancy by evolving the scene's Gaussians, and keep every object rigid

A toy re-implementation of **"EvoGauss: A Multimodal Structured Gaussian Evolution World Model For Occupancy
Forecasting and Planning"** (Kanglin Ning, Xingtao Wang, Wenrui Li, Kaiyuan Dong, Yu Gong, Xiaopeng Fan),
[arXiv 2612.00716](https://arxiv.org/abs/2612.00716), submitted 1 Dec 2026. I rebuilt it from the **abstract only**
(arxiv.org was rate-limited; abstract via a mirror). The world is a **synthetic 2D bird's-eye town** and the model
has 0.1 M parameters, trained on 2 CPUs. "EvoGauss-lite" is my name for it. See [SOURCING.md](SOURCING.md).

![simulation](assets/evogauss_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Occupancy world models connect 3D scene understanding with future prediction and planning, but have two problems:
  **incomplete scene initialisation** (limited perception quality) and **structural drift** during prediction
  (no explicit local-rigidity constraint).
* EvoGauss **reuses the semantic Gaussians and encoder features of a camera-LiDAR perception model**, then
  **recurrently evolves scene geometry and semantics together with ego-trajectory prediction**.
* A **local consistency objective** penalises relative-distance changes inside reliable source neighbourhoods while
  allowing common translation and rotation.
* Occ3D-nuScenes: **33.54 % mean mIoU and 57.38 % mean IoU over 1/2/3 s** (camera-mask evaluation), state of the art
  among the compared sensor-input world models, **9.21 FPS** on one RTX 4090.

## Folder structure
```
day-93-evogauss/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt
├── evogauss/
│   ├── sim.py        # synthetic town: IDM traffic, signals, turners, pedestrians, walls/poles; z-buffer visibility;
│   │                 #   "camera-LiDAR" vs "camera-only" semantic-Gaussian perception; GT occupancy; numpy splat
│   └── models.py     # PyTorch core: render, chamfer, lc_pairs, local_consistency, RasterEncoder, EdgeConv,
│                     #   EvoGaussLite, ConvGRUCell, ConvGRUWorld
├── train.py          # --run data | --variant full|nolc|cam|dense|dense_cam --seed N
├── evaluate.py       # mIoU / IoU at 0.5..3 s, ego L2, Gaussian EPE, shape drift, scatter, paired bootstrap, latency
├── simulate.py       # OpenCV "AI in action": input vs prediction vs ground truth + drift panel + live IoU (gif/mp4, --show)
├── make_diagram.py   # assets/architecture.png
├── run_all.sh        # full pipeline on 2 CPUs (~1.7 h)
├── tests/test_evogauss.py   # 8 tests
├── results/          # summary.json, RESULTS.md, clip.json, logs/, ckpt/ (7 checkpoints)
└── assets/           # evogauss_simulation.gif / .mp4, still.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~10 min) -> 7 models in two queues (~1.5 h) -> evaluation -> simulation -> diagram -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World:** 48 m x 48 m BEV grid, 1 m cells, in the current ego frame (north up). A north-south road with one lane per
  direction and parking lanes, sidewalks, walls with driveways and poles; in 60 % of scenes a signalised intersection
  with cross traffic, right-turners from the ego lane, left-turners from the oncoming lane and a crosswalk. Vehicles
  and the ego follow IDM (red lights act as stopped obstacles). Classes: **vehicle, pedestrian, structure**.
* **Time:** history -1.0 / -0.5 / 0 s, forecast 0.5 ... 3.0 s every 0.5 s; metrics are the mean over **1 / 2 / 3 s**
  (the paper's protocol). No camera mask: every cell in the grid counts.
* **Perception stand-in (the "multimodal initialisation"):** an angular z-buffer from the ego decides what is visible.
  Each detected object emits 2D Gaussians on a body lattice (car 4 x 2, truck 7 x 2, pedestrian 1, wall chunk 2,
  pole 1; sigma 0.55 m). **Camera-LiDAR:** ~10 cm noise, detects anything with ~4 % of its outline visible.
  **Camera-only:** depth error 5 % of range along the ray, heading and length noise, misses weakly visible and
  distant objects (and pedestrians beyond 20 m 40 % of the time).
* **EvoGauss-lite (101 k parameters):** a dilated CNN over the 3 history rasters gives encoder features; each Gaussian
  samples them at its mean, 2 kNN EdgeConv layers (k = 8) build tokens; **6 recurrent steps** of EdgeConv on the
  current means + GRU update move every mean and update its opacity, while an ego GRU reads the pooled scene and
  predicts the ego path. A truncated splat renderer turns Gaussians into occupancy per class.
* **Losses:** occupancy BCE on the rendered maps (vehicle x3, pedestrian x6 positive weight) + a two-sided **Chamfer**
  term between vehicle/pedestrian Gaussians and occupied GT cells (the splat alone gives no gradient when a car moves
  6 m per step) + ego L1 + **local consistency** (lambda = 1): for pairs closer than 1.8 m at the source frame, same
  class, both with opacity > 0.5, penalise | |mu_i(t) - mu_j(t)| - |mu_i(0) - mu_j(0)| |. **No Gaussian-level
  correspondence is supervised** (only occupancy), as in an occupancy world model.
* **Baselines:** persistence of the perceived Gaussians; a tracker + constant velocity (per-object velocity from
  the perceived centroids at -0.5 / 0 s, < 0.8 m/s treated as stationary); **ConvGRU dense world model** (the "old
  way": conv encoder -> ConvGRU latent rolled 6 steps -> decoder, with a skip to the current perceived raster;
  190 k parameters); the TRUE current occupancy frozen (an oracle for "perfect perception, no motion").
* **Data:** 4,000 training, 400 validation, **1,000 test** scenes. 6 epochs, AdamW + one-cycle, best epoch on
  validation IoU. Seeds: 2 for EvoGauss-lite and w/o local consistency, 1 for the rest.

## Results (1,000 held-out scenes; mean over seeds)
Full tables and per-horizon curves: [results/RESULTS.md](results/RESULTS.md).

| method | perception | **mIoU** | IoU | vehicle | pedestrian | structure | ego L2 @3 s | shape drift @3 s |
|---|---|---|---|---|---|---|---|---|
| Persistence of perceived Gaussians | camera-LiDAR | 44.15 | 61.28 | 51.27 | 4.84 | 76.33 | 2.45 m (CV) | - |
| Tracker + constant velocity | camera-LiDAR | 49.35 | 65.67 | 62.69 | **14.06** | 71.30 | 2.45 m | - |
| ConvGRU dense world model (old way) | camera-LiDAR | 46.48 | 62.47 | 51.00 | 6.05 | 82.38 | 1.65 m | - |
| w/o local consistency (2 seeds) | camera-LiDAR | 52.92 | 73.44 | 64.27 | 6.23 | 88.25 | 1.46 m | 0.80 m |
| **EvoGauss-lite (2 seeds)** | camera-LiDAR | **53.95** | **74.53** | **64.65** | 5.95 | **91.23** | **1.44 m** | **0.23 m** |
| Oracle: TRUE current occupancy, frozen | - | 56.33 | 77.77 | 63.88 | 5.11 | 100.00 | - | - |
| Tracker + constant velocity | camera-only | 10.69 | 15.66 | 18.34 | 1.72 | 12.00 | 2.45 m | - |
| ConvGRU dense world model | camera-only | 36.54 | 49.23 | 40.53 | 4.70 | 64.39 | 1.05 m | - |
| EvoGauss-lite | camera-only | 25.86 | 36.69 | 47.12 | 3.29 | 27.17 | 1.68 m | 0.21 m |

Per seed (seed 0 / seed 1): EvoGauss-lite mIoU 54.59 / 53.30, IoU 75.96 / 73.11; w/o local consistency mIoU
52.49 / 53.34, IoU 73.21 / 73.68. Shape drift 0.248 / 0.217 vs 0.809 / 0.792 m.

**Paired bootstrap (same scenes, 1,000 resamples, 95 % CI):**
* local consistency, EvoGauss-lite - w/o: mIoU **+2.09** (+1.93..+2.24) on seed 0, **-0.04** (-0.22..+0.15) on seed 1;
  IoU +2.75 (+2.54..+2.92) / **-0.57** (-0.78..-0.36)
* EvoGauss-lite - ConvGRU dense (seed 0): mIoU **+8.11** (+7.87..+8.38), IoU +13.49 (+13.20..+13.80)
* EvoGauss-lite - tracker + CV: mIoU **+5.24** (+4.95..+5.55) | +3.95 (+3.64..+4.28)
* camera-LiDAR vs camera-only initialisation: EvoGauss-lite **+28.73** mIoU; ConvGRU +9.93
* camera-only: EvoGauss-lite - ConvGRU **-10.68** (-10.93..-10.44)

**Gaussian-level diagnostics** (not trained on): end-point error at 3 s of Gaussians on *moving* objects, against the
true future of the body point each was spawned on: EvoGauss-lite 10.26 m, w/o consistency 10.40 m, tracker + CV
2.40 m, persistence 19.0 m.

**Speed:** 101 k parameters, ~23 ms per scene on one CPU thread (batch 1, 224 Gaussians, 6 steps).

| Claim (abstract) | This toy |
|---|---|
| Local consistency prevents structural drift | **Reproduced:** same-vehicle pair distances change 0.23 m vs 0.80 m over 3 s (3.4x less; both seeds) |
| ... and that improves occupancy forecasting | **Mixed:** +2.1 mIoU / +2.8 IoU on seed 0, -0.0 / -0.6 on seed 1. Mean +1.0 mIoU |
| Multimodal (camera-LiDAR) initialisation fixes incomplete scenes | **Reproduced, strongly:** +28.7 mIoU over camera-only Gaussians. With camera-only input the Gaussian model is *worse* than a dense model (25.9 vs 36.5): it can only move what perception found |
| Evolving Gaussians beats dense latent-transition world models | **Reproduced (camera-LiDAR):** +8.1 mIoU / +13.5 IoU over a ConvGRU world model; the ConvGRU barely beats persistence (46.5 vs 44.2) |
| Joint ego-trajectory prediction | Ego L2 at 3 s 1.44 m vs 2.45 m constant velocity and 1.65 m ConvGRU. But the camera-only ConvGRU got 1.05 m, so with one seed the ego numbers are noisy |

### Reading it honestly
* **Rigid is not the same as tracked.** The Gaussians of a moving car end ~10 m from where that car's body point really
  goes (a simple tracker: 2.4 m). The model only gets occupancy + Chamfer supervision, so a Gaussian may "hand over"
  to whatever occupied cell is nearest. The local-consistency loss keeps neighbourhoods rigid but does not fix the
  correspondence (10.26 vs 10.40 m). With real occupancy-flow labels this may look different: not tested.
* **Where the gain comes from:** most of EvoGauss-lite's lead over the tracker is the static scene (structure 91.2 vs
  71.3: it learns to clean up noisy, partial wall Gaussians), plus a little on vehicles (64.7 vs 62.7). On
  **pedestrians the tracker wins** (14.1 vs 6.0): single 0.55 m Gaussians moving 1.3 m/s are where occupancy-only
  supervision is weakest.
* **The structural claim reproduces; the accuracy claim only half does.** Drift drops 3.4x on both seeds; mIoU
  improves on one seed and not the other. Validation agreed (75.3 vs 72.8 on seed 0, 72.5 vs 73.0 on seed 1).
* **Initialisation is everything.** My camera-only sensor model is harsh (depth error 5 % of range, missed weakly
  visible objects), which exaggerates the gap, but the direction is general: an evolution model cannot create an
  object that perception never emitted, while a dense model can at least hallucinate plausible occupancy.
* **Toy limits:** 2D BEV, 1 m cells, isotropic Gaussians with fixed sigma, no semantics evolution (class is fixed,
  opacity evolves), no camera mask, a hand-written perception stand-in instead of a real camera-LiDAR network,
  synthetic IDM traffic, 6 epochs on CPU, 1-2 seeds. Nothing here measures the paper's 3D Occ3D numbers.
* **Bugs fixed before the final runs:** (1) the GT rasteriser first marked any cell touched by a footprint, so even
  perfectly placed Gaussians reached only ~50 % IoU; GT now needs > 50 % cell coverage (small objects: the cell that
  holds their centre); data regenerated before any reported training. (2) The first ConvGRU never predicted a single
  occupied cell after 2 epochs; I added a skip connection from the current perceived raster and retrained it.
* **Clip choice:** one continuous 10 s drive, seed 93, intersection 35 m ahead, fixed before rendering. In it IoU at
  +2 s averages 75.7 (EvoGauss-lite), 70.6 (w/o consistency), 63.3 (tracker + CV), 59.4 (ConvGRU); shape drift at
  +3 s 0.21 vs 1.01 m.

## Core module (`evogauss/models.py`)

```python
"""PyTorch core of a toy EvoGauss: a structured Gaussian-evolution world model for occupancy forecasting.

EvoGauss (Ning, Wang, Li, Dong, Gong, Fan; arXiv 2612.00716, abstract):
    * reuses the SEMANTIC GAUSSIANS and encoder features of a camera-LiDAR perception model as the initial scene
      (fixes "incomplete scene initialisation" of camera-only world models)
    * RECURRENTLY EVOLVES scene geometry and semantics, jointly with ego-trajectory prediction
    * LOCAL CONSISTENCY objective: penalise changes of relative distances inside reliable source neighbourhoods,
      while allowing common translation and rotation (fixes "structural drift" during prediction)
    * Occ3D-nuScenes: 33.54 % mean mIoU / 57.38 % mean IoU over 1/2/3 s (camera mask), 9.21 FPS on an RTX 4090

Toy mapping (my construction; 2D BEV, sizes chosen to train on 2 CPUs):
    RasterEncoder      history rasters of perceived Gaussians (3 frames x 3 classes, 48 x 48) -> feature map
                       (B, 24, 48, 48) = the "encoder features from perception" that each Gaussian samples
    EdgeConv           kNN message passing between Gaussians (k = 8, recomputed on current positions)
    EvoGaussLite       Gaussian tokens -> 2 EdgeConv layers -> 6 recurrent steps of 0.5 s:
                           m_i  = EdgeConv(h, mu)                          neighbourhood message
                           h_i  = GRU([m_i ; f(mu_i) ; e], h_i)            f = encoder features at the CURRENT mean
                           mu_i += Delta(h_i),  alpha_i = sigmoid(o_i + dO(h_i))   geometry + opacity evolve
                           e    = GRU(pool_i h_i, e),  ego += Delta_e(e)   joint ego-trajectory prediction
    render             occupancy_c(x) = 1 - prod_{i in class c} (1 - alpha_i exp(-|x - mu_i|^2 / 2 sigma^2))
    local_consistency  L_lc = mean_{(i,j) in N0} | |mu_i(t) - mu_j(t)| - |mu_i(0) - mu_j(0)| |
                       N0 = pairs closer than r = 1.8 m at the SOURCE frame, same class, both reliable
                       (opacity > 0.5). Distances are invariant to a common rotation + translation.
    ConvGRUWorld       the "old way": dense BEV latent transition (conv encoder -> ConvGRU rolled 6 steps -> decoder)

Shapes: B batch, N = 224 Gaussians (padded, mask), S = 6 future steps, G = 48 grid, C = 3 classes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sim import G, HALF, NC, SIGMA, T_FUT

S = len(T_FUT)
_c = torch.arange(G, dtype=torch.float32) + 0.5
CELL_X = (-HALF + _c).view(1, G).expand(G, G).reshape(-1)          # (G*G,) x of each cell centre
CELL_Y = (HALF - _c).view(G, 1).expand(G, G).reshape(-1)           # (G*G,) y (row 0 = north)


# ------------------------------------------------------------------------------------------------ renderer
R_WIN = 2                                                           # 5 x 5 cell window = +-3.6 sigma
_dr, _dc = torch.meshgrid(torch.arange(-R_WIN, R_WIN + 1), torch.arange(-R_WIN, R_WIN + 1), indexing="ij")
DR, DC = _dr.reshape(-1), _dc.reshape(-1)                           # (25,)


def render(mu, alpha, cls, mask):
    """Differentiable, truncated splatting. Each Gaussian touches only the 5 x 5 cells around its mean.
    Returns log(1 - O) (B, C, G*G), with O_c(x) = 1 - prod_{i in c} (1 - alpha_i exp(-|x - mu_i|^2 / 2 sigma^2))."""
    B, N, _ = mu.shape
    col0 = torch.floor(mu[..., 0] + HALF).long().unsqueeze(-1)                     # (B, N, 1)
    row0 = torch.floor(HALF - mu[..., 1]).long().unsqueeze(-1)
    cols, rows = col0 + DC.to(mu.device), row0 + DR.to(mu.device)                   # (B, N, 25)
    cx, cy = -HALF + cols.float() + 0.5, HALF - rows.float() - 0.5
    d2 = (mu[..., 0:1] - cx) ** 2 + (mu[..., 1:2] - cy) ** 2
    g = (alpha * mask).unsqueeze(-1) * torch.exp(-d2 / (2 * SIGMA ** 2))
    ok = (cols >= 0) & (cols < G) & (rows >= 0) & (rows < G)
    l1m = torch.log1p(-g.clamp(max=0.999)) * ok
    idx = (cls.unsqueeze(-1) * (G * G) + rows.clamp(0, G - 1) * G + cols.clamp(0, G - 1)) * ok
    out = torch.zeros(B, NC * G * G, device=mu.device, dtype=mu.dtype)
    out = out.scatter_add(1, idx.reshape(B, -1), l1m.reshape(B, -1))
    return out.view(B, NC, G * G)


def occ_from_log1m(l1m):
    return -torch.expm1(l1m)                                                       # O = 1 - exp(log(1-O))


def bce_from_log1m(l1m, tgt, pos_w):
    """Binary cross-entropy with log O = log(1 - exp(l1m)) computed stably."""
    log_o = torch.log(-torch.expm1(l1m.clamp(max=-1e-6)))
    w = pos_w.view(1, -1, 1)
    return -(w * tgt * log_o + (1 - tgt) * l1m).mean()


def chamfer(mu, cls, mask, occ, clip=5.0, kmax=((0, 384), (1, 48))):
    """Two-sided Chamfer between Gaussian means and occupied GT cells, per DYNAMIC class (vehicle, pedestrian).
    It gives the long-range gradient that a sigma = 0.55 m splat cannot give when objects move metres per step.
    Up to kmax occupied cells per class are sampled (random subset if more). occ (B, C, G*G) -> scalar."""
    big = 1e4
    lp, lg, n_p, n_g = 0.0, 0.0, 0.0, 0.0
    cxy = torch.stack([CELL_X, CELL_Y], -1).to(mu.device)                          # (K, 2)
    for c, kc in kmax:
        o = occ[:, c]
        idx = (o + 0.01 * torch.rand_like(o)).topk(kc, dim=1).indices                # (B, kc)
        valid = o.gather(1, idx) > 0.5
        d = torch.cdist(mu, cxy[idx])                                               # (B, N, kc)
        mc = mask & (cls == c)
        has = valid.any(1, keepdim=True)
        dp = (d + big * (~valid).unsqueeze(1)).min(2).values.clamp(max=clip)        # Gaussian -> nearest cell
        w = (mc & has).float()
        lp, n_p = lp + (dp * w).sum(), n_p + w.sum()
        dg = (d + big * (~mc).unsqueeze(-1)).min(1).values.clamp(max=clip)          # cell -> nearest Gaussian
        lg, n_g = lg + (dg * valid).sum(), n_g + valid.sum()
    return lp / n_p.clamp(min=1) + lg / n_g.clamp(min=1)


def lc_pairs(mu0, cls, alpha0, mask, r=1.8):
    """Reliable source neighbourhoods: (B, N, N) bool and their source distances."""
    d0 = torch.cdist(mu0, mu0)
    ok = (mask & (alpha0 > 0.5)).unsqueeze(-1)
    A = (d0 < r) & (cls.unsqueeze(-1) == cls.unsqueeze(1)) & ok & ok.transpose(1, 2)
    A = A & ~torch.eye(mu0.shape[1], dtype=torch.bool, device=mu0.device)
    return A, d0


def local_consistency(mu_seq, A, d0):
    """mu_seq (B, S, N, 2): mean |d_ij(t) - d_ij(0)| over reliable pairs and steps."""
    tot = 0.0
    for s in range(mu_seq.shape[1]):
        d = torch.cdist(mu_seq[:, s], mu_seq[:, s])
        tot = tot + ((d - d0).abs() * A).sum()
    return tot / (A.sum().clamp(min=1) * mu_seq.shape[1])


# ------------------------------------------------------------------------------------------------ modules
class RasterEncoder(nn.Module):
    """(B, 3*C, G, G) history rasters -> (B, F, G, G), receptive field ~ 31 cells (cars move up to 13 m in 1 s)."""

    def __init__(self, cin=3 * NC, f=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, f, 3, 1, 1), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 2, dilation=2), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 4, dilation=4), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 8, dilation=8), nn.GELU(),
            nn.Conv2d(f, f, 3, 1, 1))

    def forward(self, x):
        return self.net(x)


def sample_feats(fmap, mu):
    """Bilinear sample of fmap (B, F, G, G) at metric positions mu (B, N, 2) -> (B, N, F); zero outside the grid."""
    grid = torch.stack([mu[..., 0] / HALF, -mu[..., 1] / HALF], -1).unsqueeze(2)    # (B, N, 1, 2)
    return F.grid_sample(fmap, grid, align_corners=False, padding_mode="zeros").squeeze(-1).transpose(1, 2)


class EdgeConv(nn.Module):
    """h_i' = h_i + max_{j in kNN(i)} MLP([h_i ; h_j - h_i ; mu_j - mu_i])."""

    def __init__(self, d, k=12):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, h, mu, mask):
        B, N, d = h.shape
        dist = torch.cdist(mu, mu) + (~mask).unsqueeze(1) * 1e6                       # pads never neighbours
        idx = dist.topk(min(self.k, N), largest=False).indices                        # (B, N, k) (includes self)
        bi = torch.arange(B, device=h.device).view(B, 1, 1)
        hj, pj = h[bi, idx], mu[bi, idx]                                              # (B, N, k, d), (B, N, k, 2)
        hi = h.unsqueeze(2).expand_as(hj)
        rel = (pj - mu.unsqueeze(2)) / 4.0
        m = self.mlp(torch.cat([hi, hj - hi, rel], -1)).max(2).values
        return self.norm(h + m)


class EvoGaussLite(nn.Module):
    def __init__(self, d=48, f=24, k=8):
        super().__init__()
        self.enc = RasterEncoder(f=f)
        self.tok = nn.Sequential(nn.Linear(2 + NC + 1 + f, d), nn.GELU(), nn.Linear(d, d))
        self.e1, self.e2 = EdgeConv(d, k), EdgeConv(d, k)
        self.step_conv = EdgeConv(d, k)
        self.gru = nn.GRUCell(d + f + d, d)
        self.delta = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        self.dopa = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.ego_in = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.ego_gru = nn.GRUCell(2 * d, d)
        self.ego_out = nn.Linear(d, 2)
        for lin in (self.delta[-1], self.dopa[-1]):
            nn.init.zeros_(lin.weight), nn.init.zeros_(lin.bias)
        self.d = d

    def forward(self, raster, mu0, cls, alpha0, mask, ego_hist):
        """raster (B, 3, C, G, G) in [0, 1]; mu0 (B, N, 2); cls (B, N); alpha0 (B, N); mask (B, N) bool;
        ego_hist (B, 2, 2) ego positions at -1.0 / -0.5 s in the current frame.
        Returns mu (B, S, N, 2), alpha (B, S, N), ego (B, S, 2)."""
        B, N, _ = mu0.shape
        fmap = self.enc(raster.flatten(1, 2))                                          # (B, F, G, G)
        oh = F.one_hot(cls, NC).float()
        x = torch.cat([mu0 / HALF, oh, alpha0.unsqueeze(-1), sample_feats(fmap, mu0)], -1)
        h = self.tok(x)
        h = self.e2(self.e1(h, mu0, mask), mu0, mask)
        mf = mask.float().unsqueeze(-1)
        v_ego = (-ego_hist[:, 1]) / 0.5                                                 # ego velocity (B, 2)
        e = self.ego_in(torch.cat([ego_hist.flatten(1) / 10.0, v_ego[:, 1:2] / 10.0], -1))
        mu, ologit = mu0, torch.logit(alpha0.clamp(0.02, 0.98))
        ego = torch.zeros(B, 2, device=mu0.device)
        MU, AL, EG = [], [], []
        for _ in range(S):
            m = self.step_conv(h, mu, mask)
            fcur = sample_feats(fmap, mu)
            inp = torch.cat([m, fcur, e.unsqueeze(1).expand(-1, N, -1)], -1)
            h = self.gru(inp.reshape(B * N, -1), h.reshape(B * N, -1)).view(B, N, -1)
            mu = mu + self.delta(h) * 2.0 * mf                                           # metres per 0.5 s
            ologit = ologit + self.dopa(h).squeeze(-1)
            pooled = torch.cat([(h * mf).sum(1) / mf.sum(1).clamp(min=1), (h - 1e4 * (1 - mf)).max(1).values], -1)
            e = self.ego_gru(pooled, e)
            ego = ego + self.ego_out(e) * 2.0 + torch.stack([torch.zeros_like(v_ego[:, 0]), v_ego[:, 1] * 0.5], -1)
            MU.append(mu), AL.append(torch.sigmoid(ologit)), EG.append(ego)
        return torch.stack(MU, 1), torch.stack(AL, 1), torch.stack(EG, 1)


class ConvGRUCell(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.zr = nn.Conv2d(2 * c, 2 * c, 3, 1, 1)
        self.hh = nn.Conv2d(2 * c, c, 3, 1, 1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.zr(torch.cat([x, h], 1))).chunk(2, 1)
        n = torch.tanh(self.hh(torch.cat([x, r * h], 1)))
        return (1 - z) * h + z * n


class ConvGRUWorld(nn.Module):
    """Old way: dense BEV latent transition. History rasters -> latent (48, 24, 24) -> ConvGRU x 6 -> occupancy.
    The decoder also sees the current perceived raster (skip connection), so it starts from 'the scene now' like the
    Gaussian model does."""

    def __init__(self, c=48, f=24):
        super().__init__()
        self.enc = nn.Sequential(RasterEncoder(f=f), nn.GELU(), nn.Conv2d(f, c, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(c, c, 3, 1, 2, dilation=2))
        self.cell = ConvGRUCell(c)
        self.up = nn.Sequential(nn.ConvTranspose2d(c, 24, 2, 2), nn.GELU())
        self.dec = nn.Sequential(nn.Conv2d(24 + NC, 24, 3, 1, 1), nn.GELU(), nn.Conv2d(24, NC, 3, 1, 1))
        self.ego_in = nn.Linear(5, c)
        self.ego_out = nn.Linear(2 * c, 2)

    def forward(self, raster, ego_hist):
        B = raster.shape[0]
        v_ego = (-ego_hist[:, 1]) / 0.5
        now = raster[:, -1]                                                            # (B, C, G, G) at t = 0
        z = self.enc(raster.flatten(1, 2))
        z = z + self.ego_in(torch.cat([ego_hist.flatten(1) / 10.0, v_ego[:, 1:2] / 10.0], -1))[:, :, None, None]
        h, x = z, z
        logits, ego, EG = [], torch.zeros(B, 2, device=raster.device), []
        for _ in range(S):
            h = self.cell(x, h)
            x = h
            logits.append(self.dec(torch.cat([self.up(h), now], 1)))          # skip: current perceived raster
            ego = ego + self.ego_out(torch.cat([h.mean((2, 3)), h.amax((2, 3))], -1)) * 2.0 \
                + torch.stack([torch.zeros_like(v_ego[:, 0]), v_ego[:, 1] * 0.5], -1)
            EG.append(ego)
        return torch.stack(logits, 1), torch.stack(EG, 1)                              # (B, S, C, G, G), (B, S, 2)
```

(sim.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo.)
