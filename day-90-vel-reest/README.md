# Day 90 - Velocity re-estimation amplifies motion-forecasting errors under tracking noise

A toy re-implementation of **"Velocity Re-estimation Amplifies Motion Forecasting Errors under Tracking Noise"**
(Shaoyue Feng, Menglu Wang, Xinyu Chen, HanQin Cai), [arXiv 2612.02303](https://arxiv.org/abs/2612.02303), WACV 2027
Workshops, listed 1-2 Dec 2026. Authors' code: [velocity-reestimation-tracking-noise](https://github.com/fengshaoyue1221-ui/velocity-reestimation-tracking-noise).
I read the abstract (mirrors) and the authors' repository, not the PDF (arXiv was rate-limited). The world here is
**synthetic** and the forecaster is a small MTR-like model trained on CPU. See [SOURCING.md](SOURCING.md).

![simulation](assets/vel_reest_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims
* Motion-forecasting benchmarks use offline-refined agent histories; a car uses online tracking. The gap is not
  mainly the position error itself but **velocity re-estimation**: velocities (and accelerations derived from them)
  computed by finite differences of jittered tracked positions.
* A structured, temporally correlated corruption model `C_lambda` (AR(1) position jitter growing with range, heading,
  velocity re-estimation, size, dropout, truncation, ID swaps), checked against published detector velocity errors.
  Closed-form propagation into velocity, acceleration and constant-velocity extrapolation.
* MTR on Waymo Open Motion, paired interventions at lambda = 0.5: **velocity/acceleration re-estimated, positions
  clean: −28.1 % mAP; positions perturbed, velocities clean: −4.0 %.**
* Mitigation without architecture change: train on an **equal mix of clean and corrupted histories**. Default
  severity (lambda = 1) mAP **0.087 → 0.163**; mean over lambda 0 / 0.25 / 0.5 / 1 **0.196 → 0.230**; clean input
  **0.277** (unchanged).

## Folder structure
```
day-90-vel-reest/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / config.yaml / requirements.txt
├── tracknoise/
│   ├── sim.py        # synthetic intersections (2 crossing roads, lane-following vehicles, pedestrians), WOMD-like arrays
│   ├── noise.py      # C_lambda: vectorised port of the authors' PerceptionNoise + FD / least-squares / Kalman velocity
│   ├── features.py   # target-centric MTR-style inputs (acc = diff(vel)), pathway switches, GT in the noisy frame
│   └── model.py      # PyTorch core: MTRLite (PointNet polylines + Transformer + intention queries), Waymo-style metrics
├── train.py           # --run data | --variant clean / mix / aug / novel --seed k
├── evaluate.py        # 26 corruption conditions x 8 checkpoints, constant-velocity baseline, bootstrap, error stats
├── simulate.py        # OpenCV "AI in action": BEV + live forecasts + telemetry, gif/mp4 (--show for a window)
├── make_diagram.py    # assets/architecture.png
├── run_train_queues.sh  # 8 training runs in two CPU queues (~65 min)
├── tests/test_vel_reest.py   # 8 tests (noise switches, closed form, estimators, features, model, metrics)
├── results/           # summary.json, RESULTS.md, clips.json, logs/, ckpt/ (8 checkpoints)
└── assets/            # vel_reest_simulation.gif / .mp4, still.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
python train.py --run data                         # ~5 min: 12k train / 800 val / 2.5k test scenes
./run_train_queues.sh                              # clean x3, mix x3, aug, novel (8 epochs each, ~16 CPU-min per run)
python evaluate.py --part 0 & python evaluate.py --part 1; wait; python evaluate.py --merge   # ~25 min
python simulate.py --out assets/vel_reest_simulation.gif --mp4 assets/vel_reest_simulation.mp4   # ~15 s
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World:** two roads crossing at a random angle (65-115 deg), 2 lanes per direction. 6-10 vehicles (cruise,
  accelerate, brake to a stop, start from rest; straight, left or right turn; 25 % of straight drivers change lane)
  and 0-3 pedestrians (crossing or on the sidewalk, stop/go). Agent 0 is the ego. 10 Hz, 1.1 s history, 8 s future.
  Up to 4 targets per scene. Train 12,000 scenes (46,225 targets), val 800, **test 2,500 scenes (9,608 targets)**.
* **Noise model (authors' code, ported):** sigma_pos = (0.15 m + 0.005 x range) x class scale (pedestrian 1.5) x
  lambda, AR(1) rho = 0.8; heading 0.05 rad; velocity = (1 − alpha) clean + alpha x finite difference of noisy
  positions, alpha = min(1, lambda), plus 0.2 m/s white noise; size 5 %; dropout 5 %; truncation 10 %; ID swap 5 %
  (all x lambda). Ego clean. The same random numbers in every condition (paired).
* **Inputs, as in MTR:** target-centric frame from the NOISY current state; per agent and frame xy, size, class,
  time one-hot, heading sin/cos, velocity, acceleration = diff(velocity) / 0.1 s; 32 nearest lane polylines.
* **MTR-lite:** 0.32 M parameters, d = 64, PointNet polyline encoders, 2-layer global-attention encoder, 6 intention
  queries from k-means endpoint anchors (per class), 2-layer decoder, nearest-anchor positive assignment, smooth-L1
  + cross-entropy. AdamW + one-cycle (2e-3), batch 128, 8 epochs; the best epoch by validation minADE on a
  50/50 clean / lambda-1 validation set.
* **Training variants (paper's):** clean; **mix** (each sample corrupted with probability 0.5 at lambda 1, fresh noise
  every time); aug (always corrupted); novel (clean-trained, no velocity/acceleration inputs). 3 seeds for clean and
  mix, 1 for aug and novel.
* **Metrics:** minADE / minFDE over 6 modes, Waymo miss rate at 8 s, and **mAP-lite**: Waymo's speed-scaled
  lateral/longitudinal thresholds at 3 / 5 / 8 s, one true positive per agent (its highest-confidence matching mode),
  averaged over steps and classes, **without** Waymo's trajectory-type buckets. Absolute values are not comparable to
  WOMD.

## Results (9,608 held-out agents; mean over 3 seeds for clean / mix)
Full tables, per-seed rows and every condition: [results/RESULTS.md](results/RESULTS.md).

| Training | mAP λ 0 | λ 0.25 | λ 0.5 | λ 1 | λ 2 | mean λ 0-1 | minADE λ 0 | minADE λ 1 |
|---|---|---|---|---|---|---|---|---|
| clean | **0.510** | 0.031 | 0.016 | 0.006 | 0.002 | 0.140 | **2.35 m** | 9.44 m |
| mix (50/50) | 0.422 | 0.166 | 0.150 | 0.092 | 0.044 | **0.207** | 2.53 m | **3.51 m** |
| aug (always noisy) | 0.164 | 0.155 | 0.137 | 0.093 | 0.047 | 0.137 | 3.21 m | 3.43 m |
| novel (no velocity input) | 0.420 | **0.223** | 0.098 | 0.036 | 0.012 | 0.194 | 3.09 m | 4.36 m |
| constant velocity (1 mode) | - | - | - | - | - | - | 10.52 m | 17.74 m |
| *paper, clean / mix (WOMD)* | *0.277 / 0.277* | *0.244 / 0.261* | *0.175 / 0.220* | *0.087 / 0.163* | *0.041 / 0.106* | *0.196 / 0.230* | | |

Paired bootstrap over test scenes (mix minus clean, averaged over the 3 seed pairs): λ 1 mAP **+0.086 (+0.082..+0.090)**,
minADE −5.93 m; λ 0 mAP **−0.087 (−0.094..−0.081)**, minADE +0.18 m.

**Paired interventions (mAP change vs clean input):**

| Training | λ | offset only | velocity only | both | all | all, no re-estimation |
|---|---|---|---|---|---|---|
| clean | 0.5 | −7.6 % | **−96.8 %** | −96.9 % | −97.0 % | −91.2 % |
| clean | 1.0 | −34.0 % | −98.6 % | −98.7 % | −98.8 % | −96.0 % |
| mix | 0.5 | −12.1 % | −54.4 % | −59.5 % | −64.5 % | −66.3 % |
| *paper, clean* | *0.5* | *−4.0 %* | *−28.1 %* | *−32.2 %* | *−36.6 %* | *−15.2 %* |

**Feature pathways (positions clean, velocity re-derived), clean-trained, λ 0.5:** velocity + acceleration −96.8 %;
velocity feature only −55.6 %; acceleration feature only −96.8 %. *Paper: −28.1 / −31.6 / −15.8 %.*

**Velocity estimator (position jitter, full re-estimation), mAP at λ 1:** clean-trained: finite difference 0.007,
least squares (k = 5) 0.013, Kalman 0.019. Mix-trained: finite difference **0.117**, least squares 0.089, Kalman 0.087.
*Paper (repo summary): Kalman helps the clean-trained model (−66.2 % → −56.4 %) and hurts the mix-trained one
(−38.5 % → −45.1 %).*

**Error magnitudes:** vehicles at 10-20 m, λ 1: mean |position error| 0.284 m, mean |velocity error| 1.80 m/s
(authors' repo: 0.285 / 1.81). Closed form (σ 0.15 m, ρ 0.8, full re-estimation): velocity sd 0.949 m/s per axis
(measured 0.959), acceleration sd 14.1 m/s² (measured 14.1), 8 s constant-velocity extrapolation sd 7.6 m.

| Claim | This toy |
|---|---|
| Velocity re-estimation, not the position offset, drives the degradation | **Reproduced, much stronger:** offset only −7.6 %, velocity only −96.8 % (λ 0.5; paper −4.0 / −28.1 %) |
| Error amplification follows the closed form | **Reproduced:** 0.15 m jitter gives 0.96 m/s velocity and 14.1 m/s² acceleration error (theory 0.95 / 14.1) |
| Mixed clean/corrupted training mitigates it, no architecture change | **Reproduced under noise:** λ 1 mAP 0.006 → 0.092, minADE 9.4 → 3.5 m; mean over λ 0-1 0.140 → 0.207 |
| ... while keeping clean-input accuracy (0.277 = 0.277) | **Not reproduced:** clean-input mAP 0.510 → 0.422 (CI −0.094..−0.081), minADE +0.18 m. Seed spread is large (0.37-0.45) |
| Velocity feature hurts more than acceleration feature | **Reversed:** here the acceleration feature does the damage (−96.8 % alone vs −55.6 % for velocity) |
| Kalman velocity helps a clean model, hurts a mix-trained one | **Reproduced (direction):** clean 0.007 → 0.019; mix 0.117 → 0.087 |
| No-velocity model is no fix (paper: worse than clean-trained at λ 1) | **Partly:** better than clean-trained under noise (λ 1: 0.036 vs 0.006) but far worse than mix (0.092), and position jitter alone costs it −68.5 % at λ 0.5 |

### Reading it honestly
* **Why the toy overshoots.** My clean velocities and accelerations are exact derivatives of smooth synthetic paths,
  and a quarter of the drivers change their acceleration inside the history window, so the clean model learns to
  trust them almost completely. At λ 0.25 (vehicle velocity error ~0.13 m/s) it already loses 94 % of its mAP. WOMD
  "clean" histories are themselves imperfect, which regularises MTR. Treat the toy as an existence proof of the
  mechanism, not as an estimate of its size.
* **Acceleration is the real amplifier here.** A second finite difference turns 0.15 m into ~14 m/s² of noise.
  Feeding a forecaster a raw diff(velocity) channel is the design choice to question.
* **The mitigation has a price in the toy.** Half the training samples are corrupted, and after 8 epochs the
  mix-trained model loses 17 % clean-input mAP. Longer training may close it (the paper trains MTR for 30 epochs);
  I did not test that.
* **Smoothing can backfire.** A Kalman or least-squares velocity is closer to the truth, but the mix-trained model
  learned finite-difference noise statistics; a different estimator at test time is a distribution shift. Train with
  the estimator you deploy.
* **Severity matters.** λ 1 gives 1.4-4.0 m/s mean velocity error for vehicles; the paper's camera-ready adds
  "sensor-level" λ 0.35-0.75. The headline paired numbers are at λ 0.5.
* **Toy limits:** synthetic two-road intersections, vehicles do not slow for turns, no cyclists, MTR-lite instead of MTR
  (64 intention points, local attention, GMM heads, NMS), 8 CPU epochs, mAP without trajectory-type buckets, abstract
  + repository only.
* **Clip choice:** scene 1 is a random agent (λ sweep, minADE at λ 1: clean-trained 10.6 m, mix 6.3 m); scene 2 is
  the hardest-braking straight-driving vehicle, where the clean-trained model wins (λ 0.5 full corruption: 1.8 vs
  10.0 m); scene 3 is six random agents at λ 1 (mix better in all six).

## Core modules
* `tracknoise/noise.py`: `corrupt()` (the corruption model), `theory()` (closed form), `kf_track()`, `ls_velocity()`.
* `tracknoise/model.py`: `MTRLite`, `PointNetPolyline`, `motion_metrics()` (minADE, miss rate, mAP-lite).
* `simulate.py`: the real-time OpenCV overlay.
