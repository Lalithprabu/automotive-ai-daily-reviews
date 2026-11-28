# Day 85 - ProMo-CoOp: trajectory prediction that obeys traffic rules

A toy re-implementation of the core ideas in **"Data-Driven Trajectory Prediction via Probabilistic Modes and
Constrained Optimization"** (Danyang Li, Ana Theodora Balaci, Matthew Cleaveland, Roberto Tron),
[arXiv 2611.28720](https://arxiv.org/abs/2611.28720), listed 24 Nov 2026. I rebuilt it from the **abstract only**, on
a **synthetic** signalised intersection. See [SOURCING.md](SOURCING.md).

![simulation](assets/promocoop_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* **ProMo-CoOp** is a two-stage, data-driven trajectory predictor.
* A **Gaussian Mixture Model** clusters trajectories into **behavioural modes**.
* At prediction time, a **convex optimisation** produces **one candidate trajectory per mode**.
* Optional **Signal Temporal Logic (STL)** constraints can be added, using **predicate satisfaction probabilities
  estimated with Conditional Flow Matching (CFM)**.
* It **outperforms state-of-the-art baselines**. The abstract gives no numbers and names no dataset.

## Folder structure
```
day-85-promocoop/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / config.yaml / requirements.txt
├── pc/
│   ├── sim.py         # synthetic signalised junction: IDM traffic, signal cycle, red-light runners, the STL rule
│   └── model.py       # PyTorch core: ConditionalGMM, ModeQP (batched ADMM), STL robustness, CFMNet, DeepMTP, ProMoCoOp
├── train.py           # --run data | gmm (--K) | cfm | mtp   (--n 1000 for the small-data regime)
├── evaluate.py        # --select (K, lam on validation), then all models -> results/summary.json, RESULTS.md
├── simulate.py        # OpenCV "AI in action": bird's-eye junction, focus car, STL gate panel, live ADE, table
├── make_diagram.py    # assets/architecture.png
├── run_all.sh / run_gmm.sh   # the queues used here (2 CPUs)
├── tests/test_promocoop.py   # 10 tests (incl. ADMM QP vs scipy L-BFGS-B, conditional GMM vs regression)
├── results/           # summary.json, RESULTS.md, select.json, clips.json, per_window.npz, logs/, ckpt/
└── assets/            # promocoop_simulation.gif / .mp4 / still.png / architecture.png
```

## Run
```bash
pip install -r requirements.txt
python train.py --run data                              # ~30 s: 3 train / 1 val / 1 test simulations
python train.py --run gmm --K 96 --seed 0               # ~35 CPU-min (K 8: ~2 min)
python train.py --run cfm --seed 0                      # ~3 CPU-min (12k steps)
python train.py --run mtp --seed 0                      # ~3 CPU-min
python evaluate.py --select && python evaluate.py       # selection ~10 min, evaluation ~25 min on 2 threads
python simulate.py --out assets/promocoop_simulation.gif --mp4 assets/promocoop_simulation.mp4   # ~20 min
pytest -q tests
```

## The toy setup
* **World (my construction):** a 4-way junction, two inbound lanes per arm (inner lane: straight or left; outer:
  straight or right). IDM car-following, curve-speed limits, a 24 s signal cycle, a dilemma zone (cars that cannot
  stop at ≤ 4.5 m/s² go on) and **6% red-light runners**. Positions are recorded at 5 Hz, and the history has 8 cm
  noise. Each car is seen in its own "south approach" frame.
* **Task:** 2 s of history (10 points) plus the signal state, the time to the next change and the leader gap/speed
  → 3 s future (15 points). 6 trajectories per model. Train 201,733 windows; test = 8,000 random windows from a
  separate simulation, plus all 280 test windows whose true future runs a red light.
* **The rule (STL):** φ_stop = G[0, T_green] (y ≤ stop line). It applies when the light is red now and the car is
  ≥ 1 m before the line.
* **Models:**
  * `cv`: constant velocity.
  * `mtp` (the "old way"): DeepMTP, an MLP that regresses 6 trajectories + probabilities, trained winner-takes-all.
    525k params.
  * `cfm`: conditional flow matching, 6 samples. 555k params. It also supplies P(φ).
  * `gmm`: the GMM part alone. A full-covariance GMM on [history features, future]. Each mode is conditioned on the
    history (Gaussian conditioning), and the top 6 modes are kept by p(k | h).
  * `promo`: GMM + one convex QP per mode (Mahalanobis distance to the conditioned mode mean under its conditional
    covariance + acceleration penalty, solved by batched ADMM in torch).
  * `promo_always`: the STL rule enforced as linear bounds whenever it applies.
  * `promo_cfm` (ProMo-CoOp as I read it): the rule enforced only when P_CFM(φ | h) ≥ 0.5, estimated from 64 samples.
* **Selection on validation:** K ∈ {6 ... 96} and λ ∈ {0 ... 0.03} for full data, K ∈ {8, 16} for 1,000 windows.
  Chosen: **K = 96, λ = 0** (full); K = 16, λ = 0.01 (1,000 windows). 3 seeds for every learned model.

## Results (8,000 held-out windows; 3 seeds)
Full tables, CIs and per-seed numbers: [results/RESULTS.md](results/RESULTS.md).

| Model | minADE6 | minFDE6 | top-1 ADE | runner top-1 ADE | illegal top-1 (cars that stop) | top-1 accel (truth 2.98 m/s²) |
|---|---|---|---|---|---|---|
| constant velocity | 2.421 | 5.760 | 2.421 | 2.270 | 36.4% | 0.00 |
| **DeepMTP (baseline)** | **0.170** | **0.217** | **0.397** | 1.255 | 0.07% | 1.43 |
| CFM, 6 samples | 0.249 | 0.390 | 0.538 | 1.677 | 0.29% | 2.03 |
| ProMo: GMM + QP (K 96) | 0.241 | 0.362 | 0.424 | **1.012** | 0.12% | 1.04 |
| + STL always | 0.264 | 0.414 | 0.446 | 7.877 | 0.00% | 1.05 |
| **+ STL, CFM gate (ProMo-CoOp)** | 0.243 | 0.367 | 0.425 | 1.065 | 0.04% | 1.04 |
| *1,000 training windows:* | | | | | | |
| DeepMTP | 0.453 | 0.704 | 0.748 | 2.770 | 3.62% | 10.05 |
| CFM | **0.380** | **0.704** | **0.676** | **1.875** | 2.41% | 3.37 |
| ProMo: GMM + QP (K 16) | 0.519 | 1.008 | 0.804 | 2.639 | 4.52% | 0.92 |
| + STL, CFM gate | 0.518 | 1.007 | 0.803 | 2.645 | **1.01%** | 0.92 |

**STL gate:** P_CFM(φ) averages **0.997 for cars that stop and 0.12 for red-light runners**. The rule is imposed on
98% of stoppers and 12% of runners (full data; 97% and 10% with 1,000 windows).

| Claim | This toy |
|---|---|
| Outperforms state-of-the-art baselines | **Not reproduced against the neural regressor:** minADE6 +43% (0.170 → 0.243, CI +0.070..+0.075), top-1 ADE +7% (CI +0.013..+0.042). **Beats CFM sampling:** minADE6 −2.3%, top-1 −21%. Better on runners' top-1 than DeepMTP: −0.24 m without the gate (CI −0.48..−0.02), −0.19 m with it (CI −0.42..+0.03) |
| One convex-optimisation trajectory per mode | Works, but the smoothness term was tuned to **λ = 0**, so without an active rule the QP returns the GMM mode mean (identical metrics) |
| STL constraints | **Reproduced as a mechanism:** illegal top-1 predictions among cars that stop fall from 0.12% to 0.04% (full data) and **from 4.5% to 1.0%** (1,000 windows) |
| Satisfaction probabilities from CFM | **Essential:** always enforcing the rule raises runners' top-1 ADE from 1.0 to **7.9 m** and minADE6 by +9.5%. The gate costs +0.7% minADE6 overall |

### Reading it honestly
* **The neural baseline is simply more accurate here.** The GMM needs many modes to approximate the history →
  future map: validation minADE6 fell from 0.51 m (K 8) to 0.24 m (K 96), still improving at the top of my grid,
  while DeepMTP reaches 0.17 m. Its conditional means are linear in the history within each mode.
* **No data-efficiency win:** with 1,000 windows, CFM is the most accurate and ProMo the least. ProMo's trajectories
  stay smooth, though (0.9 m/s² vs DeepMTP's jagged 10 m/s²; truth 3.0).
* **Where ProMo helps is structure, not accuracy:** inspectable modes, explicit probabilities, and a place to
  insert rules. In the full-data regime the network had already learned the rule (0.07% illegal), so the
  constraint mostly helps when data are scarce.
* **The gate is what makes the rule safe to add:** a hard rule wipes out the 1-in-20 runner. Even with the gate, the
  runner in the clip is first given P(φ) ≈ 0.8, so for about half a second its blue forecast stops while the car
  does not, before the gate switches the rule off.
* **Toy limits:** one invented junction, one rule, perfect signal timing (SPaT) known to every model, no
  multi-agent interaction beyond a leader feature, no benchmark, CPU training, 3 seeds.
* **Clip choice:** scene 1 is a random time window, scene 2 the first red-light runner (selected), scene 3 the median
  of 12 random windows by ProMo − baseline. **The baseline wins all 12 pool windows** and 41-45 of the 60 frames in
  each scene.

## Core module
See [`pc/model.py`](pc/model.py): `ConditionalGMM`, `ModeQP`, `stl_robustness`, `CFMNet`, `satisfaction_prob`,
`DeepMTP`, `ProMoCoOp`.
