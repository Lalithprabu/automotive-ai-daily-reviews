# Day 94 - Look or Wait: let a driving planner's own sampling dispersion decide when to switch on more cameras

A toy re-implementation of **"Look or Wait: Dispersion-Gated Sensor Acquisition for Driving Vision-Language-Action
Models"** (Cigdem Kokenoz, Alkim Domeke, Christopher Salas, Long Cheng, Mert D. Pesé, Bing Li),
[arXiv 2612.04672](https://arxiv.org/abs/2612.04672), submitted 2 Dec 2026. I rebuilt it from the **abstract only**.
The world is a **synthetic bird's-eye driving snapshot generator with four cameras**, and the planners have 0.3-0.4 M
parameters, trained on 2 CPUs. There is no language model: "VLA-lite" is an autoregressive waypoint-token decoder that
stands in for how a VLA decodes actions. See [SOURCING.md](SOURCING.md).

![simulation](assets/lookorwait_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Driving VLAs commit to a trajectory with no built-in signal that their sensors are insufficient. The paper asks
  whether the model's **own sampling dispersion, measured before acting**, can say when to **look or wait** and which
  sensor to activate.
* 10B driving VLA restricted to its forward camera: **split-half dispersion predicts plan error, rho = +0.33** on 768
  held-out scenes; the **camera gain grows from +0.58 m to +1.49 m across dispersion quartiles**.
* A calibrated threshold on unseen clips **activates cameras on 30 % of frames and captures 43 % of the benefit**. The
  same statistic drives **deferral and closes 43 % of the oracle risk-coverage gap**.
* Dose-response: **one tele camera closes 86 % of the late-horizon gap, two side cameras 34 %**.
* Replicates with LiDAR on a **truncated-diffusion planner** (NAVSIM), where **dispersion beats the planner's own
  mode-based uncertainty**. Two audits show the signal is information, not an order-statistics artefact.

## Folder structure
```
day-94-look-or-wait/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt
├── lookorwait/
│   ├── world.py      # synthetic snapshots (cross traffic, crosswalks, lead cars, left-lane traffic, lane-change commands),
│   │                 #   full-information IDM expert, 4 camera sectors, tokens for all 8 sensor configs, clip Episode
│   └── models.py     # PyTorch core: SceneEncoder, VLALite (AR tokens), TruncDiffLite (anchors + truncated denoising),
│                     #   dispersion, medoid, split_half, plan_error, calibrate_threshold, gate
├── train.py          # --run data | --model vla|diff --seed N (one model for all sensor configs)
├── evaluate.py       # rho, camera gain by quartile, LOOK gate, WAIT deferral (AURC), dose-response, audits, bootstrap CIs
├── simulate.py       # OpenCV "AI in action": sensors + front-only fan vs after-LOOK fan vs ground truth + live telemetry
├── make_diagram.py   # assets/architecture.png
├── run_all.sh        # full pipeline on 2 CPUs (~45 min)
├── tests/test_lookorwait.py   # 9 tests
├── results/          # summary.json, RESULTS.md, clip.json, per_scene_*.npz, logs/, ckpt/ (4 checkpoints), discarded/
└── assets/           # lookorwait_simulation.gif / .mp4, still.png, still_junction.png, still_end.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~20 s) -> 4 planners in two queues (~25 min) -> evaluation (~16 min) -> clip -> diagram -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World:** ego frame, x right, y forward. Ego lane, a same-direction left lane (lane changes go there), an
  oncoming lane. Optional cross road 7-50 m ahead with cross traffic from either side (5-13 m/s), optional crosswalk
  with pedestrians walking in or waiting, lead cars in the ego lane up to 115 m (30 % stopped), left-lane traffic
  ahead and behind, oncoming distractors. Ego speed 0-15 m/s. 40 % of scenes carry a "change lane left" command.
* **Expert (the ground truth, sees everything):** IDM over 3 s plus three discrete decisions: hold at the stop line if
  cross traffic conflicts, stop for a pedestrian about to enter the path, change lane only if the left lane is free.
  A hidden driving style (desired speed 11-15 m/s, headway, comfort acceleration) adds variation no sensor explains
  (~0.46 m ADE for a mean-style predictor).
* **Sensors:** front +-35 deg / 45 m (always on), tele +-12 deg / 120 m, left and right 30-170 deg / 40 m;
  pedestrians at 0.7x range. Detections carry range-dependent noise drawn **once per agent**, so sensor configs
  differ only in what is visible. 8 configs = front + any subset of {tele, left, right}; flags in the ego token.
* **Planners (trained once for all configs, random config per sample):**
  * **VLA-lite** (434 k params): Transformer scene encoder + autoregressive decoder over 12 tokens (y in 181 bins
    of 0.25 m, x in 19 bins), ordinal soft-label cross-entropy, **noisy teacher forcing**, sampled at temperature 1.
    Own uncertainty: mean token entropy of the greedy decode.
  * **TruncDiff-lite** (287 k params): same encoder, 20 k-means anchors + score head, sample an anchor ~ softmax,
    add truncated noise, denoise in 2 steps. Own uncertainty: **mode-based**, 1 - max softmax.
* **Split-half rule:** 16 samples. Dispersion = mean distance to the half-A mean (8 samples); executed plan = the
  **medoid of half B**. Plan error = ADE over 0.5 ... 3 s; late horizon = error at 3 s.
* **Gate:** threshold on validation (3,000 scenes) for a 30 % camera-on rate, applied to 4,000 test scenes. LOOK =
  switch on tele + both side cameras for that frame and execute the all-camera plan.
* **Data:** 30,000 train / 3,000 val / 4,000 test scenes. VLA-lite 24 epochs, TruncDiff-lite 30, AdamW + one-cycle,
  best epoch on validation loss, 2 seeds each.

## Results (4,000 held-out scenes; mean of 2 seeds)
Full tables with per-seed values and CIs: [results/RESULTS.md](results/RESULTS.md).

| | paper (abstract) | VLA-lite | TruncDiff-lite |
|---|---|---|---|
| ADE front only / all 4 cameras (m) | - | 1.46 / 1.07 | 1.38 / 1.00 |
| **rho(dispersion, plan error)**, front only | **+0.33** | **+0.43** (CI 0.40..0.46) | **+0.55** (0.53..0.57) |
| rho(own uncertainty, plan error) | - | +0.39 (token entropy) | +0.41 (mode-based) |
| dispersion - own, rho (95 % CI) | beats mode-based | **+0.04** (+0.01..+0.07) | **+0.14** (+0.10..+0.18) |
| camera gain by dispersion quartile (m) | +0.58 -> +1.49 | +0.06 / +0.10 / +0.25 / **+1.19** | +0.04 / +0.09 / +0.27 / **+1.14** |
| LOOK: camera-on rate -> share of benefit | 30 % -> **43 %** | 29 % -> **78 %** | 29 % -> **78 %** |
| ... same rate with own uncertainty / random | - | 70 % / 32 % | 59 % / 30 % |
| gated ADE (m) (front 1.46 / all 1.07) | - | 1.15 | 1.08 |
| WAIT: share of oracle risk-coverage gap closed | **43 %** | **64 %** (own 50 %) | **70 %** (own 58 %) |
| 3 s gap closed by tele only | **86 %** | **10 %** | **16 %** |
| 3 s gap closed by two side cameras | **34 %** | **80 %** | **84 %** |

**Audits** (the paper runs two; mine are my own design):
* **Shuffled-scene null:** rho 0.011 (VLA) / 0.009 (diffusion).
* **Same-half vs split-half** (dispersion and plan from the same 8 samples): 0.459 vs 0.432 (VLA), 0.554 vs 0.547
  (diffusion). Reusing draws inflates rho a little; the split-half number is what I report.
* **Not just "fast = hard":** ego speed alone gives rho 0.24; partial rho given speed and the number of visible
  agents is still 0.37 (VLA) / 0.51 (diffusion).
* **Samples per half:** rho 0.25 / 0.39 / 0.43 with 2 / 4 / 8 samples per half (VLA); 0.42 / 0.51 / 0.55 (diffusion).

**Per scenario** (VLA-lite seed 0; front -> all-camera ADE, camera-on rate): lane-change command 1.67 -> 1.12, on 39 %;
yield at junction 2.17 -> 1.55, on 53 %; brake for lead car 1.42 -> 0.99, on 29 %; nothing special 1.14 -> 0.91, on 12 %.

| Claim (abstract) | This toy |
|---|---|
| Split-half dispersion predicts plan error | **Reproduced, stronger:** rho 0.43 / 0.55 vs 0.33. My world has fewer error sources unrelated to sensing |
| Camera gain grows with dispersion | **Reproduced:** the top quartile holds almost all of it (+1.1-1.2 m vs +0.04-0.06 m in the bottom one) |
| A 30 % gate captures a large share of the benefit | **Reproduced, stronger:** 78 % vs 43 %. Random gating gets 30-32 % |
| Deferral closes a share of the oracle gap | **Reproduced:** 64-70 % vs 43 % |
| Dispersion beats the planner's own uncertainty | **Clearly vs mode-based** (+0.14 rho, diffusion). **Barely vs token entropy** (+0.04, autoregressive) |
| Tele closes most of the late-horizon gap | **Not reproduced, reversed:** tele 10-16 %, sides 80-84 %. Which camera pays depends on where the hidden hazards are |
| The signal is not an order-statistics artefact | **Consistent:** shuffled null ~0, same-half only slightly higher, survives controls for speed / visible agents |

### Reading it honestly
* **The dose-response is a property of the world, not of the method.** In my generator the hidden hazards that change a
  3 s plan are mostly lateral (left-lane traffic blocking a commanded lane change, cross traffic from the side). A
  stopped car 50-115 m ahead barely changes 3 s of IDM motion, so the tele camera matters little. The paper's real
  data says the opposite. Treat "which camera" as something to measure per vehicle and domain.
* **Dispersion predicts error better than it predicts camera benefit.** rho(dispersion, gain) is only 0.19-0.24, and
  dispersion still predicts error with all four cameras on (rho 0.40-0.44): some disagreement comes from hidden style
  and genuinely ambiguous situations that no camera resolves. The gate works because the benefit is concentrated in
  the high-dispersion tail, not because every high-dispersion frame needs a camera.
* **"Benefit captured" can exceed 100 % for the oracle** (131-145 %): for some scenes the extra cameras make the plan
  *worse* (more agents, sampling noise), so the total net benefit is smaller than the sum of positive gains.
* **The win over the planner's own uncertainty depends on the planner.** Token entropy of the autoregressive decoder
  is almost as good as dispersion (CI +0.01..+0.07); mode scores of the diffusion planner are clearly worse.
* **Cost and stability:** 16 samples per frame is 16 decodes, and the signal weakens quickly with fewer. The gate is
  frame-by-frame and flickers in the clip; a deployed version needs hysteresis and camera wake-up latency, which I
  do not model.
* **Toy limits:** 2D snapshots, perfect association, no occlusion, a hand-written expert as ground truth,
  open-loop evaluation, 0.3-0.4 M-parameter planners, 2 seeds. Nothing here measures the paper's VLA or NAVSIM numbers.
* **Bug fixed before the final runs:** the first VLA-lite trained with clean teacher forcing extrapolated its own
  prefix (teacher-forced error ~0.2 m, free-running ADE 2.4 m with all cameras, 3.1 m error at 3 s). Noisy teacher
  forcing (half the input tokens shifted by a few bins, clean targets) brought it to 1.07 m. The old checkpoints are
  in results/discarded/ and none of their numbers are reported above.
* **Clip choice:** one scripted 16 s drive (seed 94), fixed before rendering: blocked lane change, junction with
  cross traffic from the right, stopped car far ahead. Cameras on 28 % of frames (50 % / 42 % / 0 % in the three
  phases); ADE 1.99 m front only vs 1.39 m gated.

## Core module (`lookorwait/models.py`)
See [lookorwait/models.py](lookorwait/models.py) for the full, commented implementation (SceneEncoder, VLALite with
noisy teacher forcing, TruncDiffLite, dispersion, medoid, split_half, plan_error, calibrate_threshold, gate).
