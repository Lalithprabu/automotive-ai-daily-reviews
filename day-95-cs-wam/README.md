# Day 95 - CS-WAM: a conformal safety shield on a latent world-action model

A toy re-implementation of **"CS-WAM: Conformal Safety-Shielded Latent World-Action Models for Real-Time
Out-of-Distribution Autonomous Driving"** (Jianxun Cui, Ping Wu, Tianhao Yang),
[arXiv 2612.07204](https://arxiv.org/abs/2612.07204), submitted 4 Dec 2026. Rebuilt from the **abstract only**. The world
is a **synthetic two-lane longitudinal driving simulator** with cut-ins, hard braking and sensor-noise shifts. The
world-action model has 59 k parameters and predicts the **in-lane gap** (a 1-D occupancy of the ego corridor) 2 s
ahead, given the planned accelerations. Everything trains on 2 CPUs. See [SOURCING.md](SOURCING.md).

![simulation](assets/cswam_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Learned clearance predictors **hallucinate with overconfidence when perception degrades**, and iterative QP safety
  filters have high tail latency and fail under unmodelled OOD dynamics.
* CS-WAM: **unclipped online adaptive conformal inference (ACI) over max-over-horizon optimistic residuals** plus an
  **exact closed-form, box-constrained longitudinal KKT shield** (batched gradient-free rollouts, O(H), no solver).
  Delayed-feedback miscoverage bound O(H/(Tγ)); zero intervention in nominal cruise.
* **Coverage 89.8-90.5 %** vs **42.5-51.4 %** for static conformal (Occ3D-nuScenes, OccStress-nuScenes, 5 seeds).
* **2,400 MetaDrive episodes:** OOD collisions **49.0 % -> 0.0 %**, violations **59.0 % -> 31.0 %**; **1.59 ms**
  median latency, **P99 3.56x lower than CBF-QP**.

## Folder structure
```
day-95-cs-wam/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt
├── cswam/
│   ├── world.py      # vectorised synthetic world: lead + cut-in car, ID / OOD regimes, noisy sensors, IDM, dataset windows
│   └── models.py     # PyTorch core: WorldActionModel, scores, StaticCP, ACI, ego_disp, kkt_shield, cbf_qp
├── train.py          # --run data | --run model --seed N   (ID data only)
├── evaluate.py       # --part open | closed --seed N | latency | report
├── simulate.py       # OpenCV "AI in action": static vs adaptive bound on the same OOD scene + live telemetry
├── make_diagram.py   # assets/architecture.png
├── run_all.sh        # full pipeline on 2 CPUs (~25 min)
├── tests/test_cswam.py        # 8 tests
├── results/          # summary.json, RESULTS.md, open_loop.json, closed_loop_s*.json, latency.json, clip.json, logs/, ckpt/
└── assets/           # cswam_simulation.gif / .mp4, still_cutin.png, still_brake.png, still_end.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~6 s) -> 3 models (~3 min each) -> evaluation (~15 min) -> clip -> diagram -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World (10 Hz):** ego lane + adjacent lane. A lead car follows random piecewise-constant accelerations; an
  adjacent car may cut in. **ID:** lead accelerations in [-3, +1.5] m/s², cut-ins 20-40 m ahead at 0.6-1.0 m/s
  lateral (50 %), sensor noise x1. **OOD:** plus hard-brake events (-6 ... -8.5 m/s², 75 % of episodes), cut-ins 6-15 m
  ahead at 1.5-2.5 m/s that brake 2-5 m/s² for 1.5 s (70 %), sensor noise x2.5, per-episode radar range-rate bias
  N(0, 1 m/s). Agents do not react to each other.
* **World-action model (59,201 params):** 1 s of noisy sensor features (10 x 9) -> GRU -> latent z0 (64); latent
  rollout z_k = GRUCell(emb(a_k, k), z_{k-1}) for 20 steps; decoder -> gap change added to the observed gap. Smooth-L1
  loss, trained on **ID only** (65 k windows from 1,500 episodes), 14 epochs, 3 seeds. Val MAE 0.48-0.49 m over 2 s.
* **Score (paper's idea: max-over-horizon optimistic residual):** s = max_k (ĝ_k - g_k)/σ_k, σ_k = per-step
  validation MAE. Covered <=> the true gap stays above ĝ_k - q σ_k at every step of the 2 s horizon. α = 0.1.
* **Static CP:** q = split-conformal quantile of 13 k ID calibration scores (q = 2.19 for seed 0).
* **ACI:** α_{t+1} = α_t + γ(α - err_t), γ = 0.005, labels 20 steps late, q_t = (1 - α_t) quantile of calibration +
  last 400 online scores, **α_t floored at 0.005** for the quantile (the paper uses unclipped ACI; see below).
* **KKT shield:** min (a - a_nom)² s.t. ego displacement(a, τ_k) + 2 m ≤ lower-bound obstacle position(τ_k) for all 20
  steps, a ∈ [-9, 2]. Displacement is monotone in a, so each step is an upper bound u_k (moving or stopping case) and
  a* = clip(min(a_nom, min_k u_k), -9, 2). If a_nom is feasible it is returned unchanged.
* **Nominal planner:** comfort-limited ACC (IDM, T = 1.0 s, a ∈ [-3.5, 1.5]) on the latest noisy observation.
* **Closed loop:** 32 cars x 25 consecutive 12 s episodes per cell (800 episodes), same scenes for every controller,
  conformal state carried across a car's episodes. Collision = true gap ≤ 0; violation = gap < 2 m or time headway
  < 0.5 s above 2 m/s. CBF-QP baseline: h = gap_lo - 2 m - 0.5 s·v, h_{t+1} ≥ 0.7 h_t, solved by SciPy SLSQP.

## Results (3 world-model seeds; full tables in [results/RESULTS.md](results/RESULTS.md))
| | paper (abstract) | this toy |
|---|---|---|
| coverage, static conformal | 42.5-51.4 % | ID **90.6 %**, OOD **60.6 %** (59.7-61.2), ID->OOD stream 76.7 % |
| coverage, ACI | 89.8-90.5 % | ID **90.0 %**, OOD **89.9 %** (89.8-90.0), ID->OOD 89.9 % |
| mean bound margin q·σ (static / ACI) | - | ID 1.18 / 2.62 m, OOD 1.18 / **9.40 m** |
| OOD collisions: nominal -> CS-WAM | 49.0 % -> **0.0 %** | 36.7 % -> **1.0 %** (static-bound shield 7.0 %, raw prediction 10.2 %, CBF-QP + ACI 1.1 %) |
| OOD violations: nominal -> CS-WAM | 59.0 % -> 31.0 % | 60.4 % -> **18.3 %** (static 28.9 %, CBF-QP + ACI 20.2 %) |
| ID collisions: nominal -> CS-WAM | removed | 2.7 % -> 0.4 % |
| shield latency median / P99 | 1.59 ms (full) / 3.56x lower than CBF-QP | KKT **0.068 / 0.146 ms**, CBF-QP (SLSQP) 0.47 / 11.95 ms: **82x** at P99 |
| full step (world model + ACI + shield) median / P99 | - | KKT 2.85 / 5.02 ms, CBF-QP 3.29 / 14.90 ms: **3.0x** at P99 |

Closed-loop cost of the adaptive bound in OOD traffic: mean speed 13.76 m/s (nominal) -> 11.99 (CS-WAM) vs 13.18
(static shield); mean |a - a_nom| 1.60 m/s² vs 0.57; hard braking (< -4 m/s²) on 17.5 % of steps vs 10.2 %. Online
coverage inside the closed loop: 89.6 % (ACI) vs 54.8 % (static).

| Claim (abstract) | This toy |
|---|---|
| Static conformal loses coverage under OOD shift | **Reproduced:** 90.6 % ID -> 60.6 % OOD (paper 42.5-51.4 %) |
| ACI keeps ~90 % coverage under shift | **Reproduced:** 89.8-90.0 % on every stream, including an ID -> OOD switch (86.5 % in the first 500 windows after it) |
| Shield removes OOD collisions | **Mostly:** 36.7 % -> 1.0 %, not 0 %. The static-bound shield already gets 7.0 % |
| Violations fall but do not vanish | **Reproduced in shape:** 60.4 % -> 18.3 % |
| Closed-form shield beats CBF-QP on tail latency | **Reproduced for the shield itself (82x at P99); 3.0x once the world model is counted** |
| Zero intervention in nominal safe cruise | **By construction:** a feasible a_nom is returned unchanged; ID mean intervention 0.25 m/s² (vs 0.08 static) |

### Reading it honestly
* **Coverage is bought with margin.** The 90 % guarantee is about how often the bound holds, not how tight it is. In
  OOD traffic the ACI bound is ~8x wider than the static one, which shows up as slower driving and hard braking (< -4 m/s²) on
  17.5 % of steps, where the nominal ACC never brakes harder than -3.5 m/s². A paper-level comparison needs speed / comfort numbers next
  to the collision rate; I could not see whether the paper reports them.
* **Unclipped ACI did not work for me as stated.** With 2 s delayed labels, one cut-in produces ~20 consecutive misses,
  α_t goes negative and the bound becomes infinite (or, with my first cap, 3x the largest calibration score: braking
  at -9 m/s² in ID traffic). With γ = 0.02 that happened on 27 % of the ID stream. γ = 0.005 plus a floor at the
  99.5 % empirical quantile fixed it. The paper's O(H/(Tγ)) bound says the same thing: delay H costs coverage unless γ
  is small.
* **The score is heavy-tailed.** Normalised max-over-horizon residuals have a 99.5 % quantile of ~37 σ: cut-ins are
  discontinuities a smooth predictor cannot see coming, so any bound that covers them is wide when it matters.
* **The win over CBF-QP is mostly about the solver.** Both shields with ACI have about the same safety (1.0 vs 1.1 %
  collisions). The KKT clip is 82x faster at P99, but my CBF-QP is a generic SLSQP call; a hand-written 1-D CBF would
  also be a clip. Counting the world model, the full-step gain is 3.0x, close to the paper's 3.56x.
* **Clip choice:** the scene in the GIF is the **first of 31 random OOD scenes in which the static-bound shield
  crashes** (scene seed 9530): a selected failure case. In it the static shield hits the car ahead at 8.4 s; the ACI
  shield keeps a 5.2 m minimum gap. In my hand-scripted scene (`--scripted`) neither crashed (min gap 3.78 vs 3.82 m).
* **Toy limits:** 1-D gap instead of 3D occupancy, non-reactive agents (cars can drive through each other, visible in
  the clip), perfect actuation, a hand-made OOD regime, 3 seeds. Nothing here measures the paper's model, nuScenes or
  MetaDrive.

## Core module (`cswam/models.py`)
See the file; the full source is reproduced in the daily review document.
