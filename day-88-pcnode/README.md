# Day 88 - PC-NODE: every car's path from two camera timestamps

A toy re-implementation of the core idea in **"Physics-Constrained Neural ODEs for Learning Traffic Dynamics and
Trajectories from Road Entry/Exit Times"** (Dennis Bogatov Wilkman, Karl Henrik Johansson, Matthieu Barreau),
[arXiv 2611.30577](https://arxiv.org/abs/2611.30577), v1 23 Nov 2026. I rebuilt it from the **abstract only**, on
**synthetic** traffic. See [SOURCING.md](SOURCING.md).

![simulation](assets/pcnode_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Learn microscopic traffic dynamics and **reconstruct every vehicle's trajectory** from only the **entry/exit
  timestamps** two cameras record at a road section, plus the positions of a **probe vehicle leading the platoon**.
* A **Neural ODE + local density approximation** gives a follow-the-leader model whose **speed-density relation is a
  neural network**.
* With sparse data an **unconstrained network can learn inadmissible relations** (negative speeds, non-zero speed on a
  fully congested road). A **normalisation of a monotone network with a learned regime change** enforces the
  endpoint conditions and guarantees admissibility, while still able to approximate any admissible relation.
* Simulation: recovers the first-order relation; **mean maximum position error 2.50 m (first-order) and 2.51 m
  (second-order) on a 125 m segment**. Real ring-road data: the model stays admissible, **both baselines violate the
  constraints**. The data spread shows the limits of a first-order, homogeneous-driver model.

## Folder structure
```
day-88-pcnode/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / config.yaml / requirements.txt
├── pcnode/
│   ├── sim.py        # 125 m section, probe stop-and-go, worlds A (1st-order), B (2nd-order, mixed), C (2nd-order)
│   └── model.py      # PyTorch core: MonotoneMLP, ConstrainedSpeedDensity, baselines, differentiable FTL rollout
├── train.py          # --run data | fit (exit-timestamp loss only)
├── evaluate.py       # MMPE, exit MAE, FD error, admissibility, overlaps, bootstrap CIs -> results/
├── simulate.py       # OpenCV "AI in action": road view, live time-space diagram, learned V(rho), error graph
├── make_diagram.py   # assets/architecture.png
├── run_all.sh        # everything used here (2 CPUs, ~2 h)
├── tests/test_pcnode.py      # 9 tests (admissible for any init, monotone net, oracle reconstruction, gradients ...)
├── results/          # summary.json, RESULTS.md, clips.json, logs/, ckpt/ (42 checkpoints, 352 kB)
└── assets/           # pcnode_simulation.gif / .mp4 / still.png / architecture.png
```

## Run
```bash
pip install -r requirements.txt
python train.py --run data --world all                       # ~1 min: 48 train / 12 val / 64 test episodes per world
python train.py --world first --model pcnode --seed 0        # ~5 CPU-min (500 full-batch steps through 500 Euler steps)
python evaluate.py                                           # ~4 min
python simulate.py --out assets/pcnode_simulation.gif --mp4 assets/pcnode_simulation.mp4   # ~1 min (--show to watch)
pytest -q tests
```

## The toy setup (all my construction)
* **Road:** one lane, 125 m between an entry camera (x = 0) and an exit camera (x = 125 m). A probe car leads a
  platoon of 24 followers, cruising at 10-17 m/s with one or two stops or slow-downs (a light or an incident
  downstream), so queues form and spill back through the section. Initial gaps 10-60 m, so free flow is visited too
  (about a quarter of in-section vehicle-steps).
* **Observed (the only training signal):** entry and exit timestamps of every follower (noise 0.05 s) and the probe's
  GPS at 1 Hz (noise 0.5 m), linearly interpolated onto the model grid.
* **Ground-truth worlds:** A = first-order FTL with homogeneous drivers and a Newell-type relation (vmax 15 m/s, jam
  spacing 7 m, headway 1.5 s, so free flow up to 29.5 m spacing); B = second-order relaxation (tau 0.6-1.4 s) with
  heterogeneous drivers (vmax ±15%, jam 6-8 m, headway 1.2-1.8 s); C = second-order (tau 1 s), homogeneous. In B and
  C an emergency rule stops overlaps, so queues compress to ~4.8 m.
* **Model:** a first-order FTL Neural ODE: x_i = 0 until its entry time, then dx_i/dt = V(1 / (x_{i-1} - x_i)),
  explicit Euler at 0.2 s. A differentiable exit time (time spent before 125 m, with a sigmoid of width 0.75 m) is
  fitted to the observed exit timestamps with a Huber loss. 500 full-batch Adam steps, one-cycle lr 0.02, best
  validation exit-time error kept. **The true trajectories are used only for evaluation.**
* **V(rho) variants:** **PC-NODE** (V = vmax on [0, rho_c], then vmax (1 - (h(z) - h(0)) / (h(1) - h(0))) with a
  monotone MLP h and z = (rho - rho_c) / (rho_max - rho_c); vmax, rho_max, rho_c learned); **PC-NODE without regime
  change** (rho_c = 0); **unconstrained MLP** (2 x 32 tanh; warm-started on a generic decreasing prior because
  cold-started it collapses to a constant 12.7 m/s and never recovers); **Greenshields** (vmax (1 - rho/rho_max)).
* **Metric:** MMPE = mean over vehicles of the maximum |x_pred - x_true| while the vehicle is inside the section
  (my reading of "mean maximum position error"). 64 test episodes x 24 cars per world, 3 seeds, 95% paired
  bootstrap CIs over episodes.
* **Reference:** the true V* of world A plugged into the same Neural ODE, i.e. the floor left by sensor noise and
  Euler steps.

## Results (held-out: 64 episodes x 24 cars per world; mean of 3 seeds)
Full tables: [results/RESULTS.md](results/RESULTS.md).

| V(rho) | World A MMPE (m) | World A, 6 train episodes | World B (2nd-order, mixed) | World C (2nd-order) | admissible A / B / C |
|---|---|---|---|---|---|
| true V* (reference floor) | 2.93 | - | 16.42 | 10.90 | - |
| Greenshields | 25.50 | 28.38 | 24.09 | - | 3/3, 3/3, - |
| unconstrained MLP | 5.55 | 6.38 | 10.96 | 12.47 | **0/3**, 2/3, 2/3 |
| PC-NODE, no regime change | 3.11 | 3.52 | 10.20 | - | 3/3, 3/3, - |
| **PC-NODE** | **2.99** | **3.20** | **10.02** | **10.65** | **3/3, 3/3, 3/3** |

Paired MMPE differences (95% CI): PC-NODE − MLP = −2.56 m (−2.97..−2.14) in A, −3.18 m (−3.72..−2.63) with 6
episodes, −0.94 m (−1.30..−0.57) in B, −1.81 m (−2.33..−1.28) in C. Learned regime change vs none: −0.12 m
(−0.24..−0.01) in A, −0.32 m (−0.45..−0.18) with 6 episodes, −0.18 m in B.

**Recovered relation (world A, 3 seeds):** vmax 14.8 m/s (truth 15), critical spacing 28.5 m (truth 29.5), jam
spacing **9.4 m (truth 7)**. RMSE vs V* over the densities seen in training: 0.52 m/s (no regime: 0.40; MLP 0.74;
Greenshields 2.15).

| Claim | This toy |
|---|---|
| Trajectories can be reconstructed from entry/exit times + a leading probe | **Reproduced in world A:** MMPE 2.99 m on a 125 m section, right at the 2.93 m floor the true relation reaches. Exit-time error 0.10 s |
| 2.50 m (first-order), 2.51 m (second-order) | **First-order: close (2.99 m).** **Second-order: not reproduced.** 10.0-10.7 m in my worlds B and C. A first-order model reacts instantly while my second-order drivers lag by ~1 s in hard stop-and-go, and even the true V* scores 10.9-16.4 m there |
| Recovers the first-order speed-density relation | **Partly:** vmax and the regime change are recovered within 1.3% and 3.4%; the jam end is not (9.4 vs 7 m), because the data almost never get denser than 8.4 m spacing. Admissibility fixes the endpoint, not its location |
| Unconstrained network learns inadmissible relations | **Reproduced, mildly:** 0/3 admissible in world A and 0/3 with 6 episodes (2/3 in B and C). Violations sit where data never go: V(0) 16.8-19.4 m/s vs 15, and −0.3 to −0.8 m/s at bumper-to-bumper. In rollouts they caused 0-2 negative-speed steps per seed, not crashes |
| The constraint guarantees admissibility | **Yes, by construction:** 12/12 PC-NODE runs admissible, tested for any initialisation. But in world C 108 reconstructed vehicle-steps per seed still have gaps < 4.5 m: they enter within 4.5 m of their leader (queues compress to 4.8 m there), and an admissible V cannot undo a bad initial gap |
| Learned regime change matters | **Small but significant:** −0.12 m (A), −0.32 m with 6 episodes |
| Sparse data hurts the unconstrained net more | **Reproduced:** 6 episodes cost PC-NODE +0.21 m and the MLP +0.83 m |

### Reading it honestly
* **The constraint's biggest win here is accuracy, not just physics.** The MLP's error is 1.9x PC-NODE's in world A
  mainly because nothing pins its free-flow speed: it learned 16.8-17.2 m/s instead of 15.
* **Its admissibility violations are small.** They sit beyond the densities the data visit. A plausible-looking
  learned curve can still be wrong exactly where a safety argument needs it (jams).
* **The MLP needed help to train at all.** Cold-started, it collapsed to a constant 12.7 m/s (cars pass through
  each other, so density gives no gradient). I warm-started it on the same generic prior Greenshields starts from.
* **Second-order traffic is the real limit.** In worlds B and C every first-order variant is 10+ m off at its worst
  moment, which matches the authors' own caveat about first-order, homogeneous models. My stop-and-go profile is
  harsh (stops from 17 m/s at 2-3 m/s²), and the paper's 2.51 m suggests milder second-order dynamics.
* **Toy limits:** synthetic single-lane traffic, one probe per platoon, Gaussian sensor noise, no missed or swapped
  detections at the cameras (real EET matching is hard), Euler at 0.2 s, 3 seeds, CPU training, no ring-road
  experiment. Greenshields runs are identical across seeds (deterministic full-batch fit on the same 48 episodes).
* **Clip choice:** scene 1 is a random test episode, scene 2 the episode with the most queued vehicle-steps (selected
  on traffic, not on results; the MLP beats PC-NODE there, 3.03 vs 3.65 m), scene 3 the median episode by PC-NODE
  error.

## Core module (`pcnode/model.py`)

```python
"""PyTorch core: speed-density relations and a differentiable follow-the-leader Neural ODE trained only on
entry/exit timestamps. Re-implementation from the ABSTRACT of arXiv 2611.30577 (Dennis Bogatov Wilkman,
Karl Henrik Johansson, Matthieu Barreau, "Physics-Constrained Neural ODEs for Learning Traffic Dynamics and
Trajectories from Road Entry/Exit Times"). All layer sizes, the exact normalisation and the training recipe are mine.

Shapes (B episodes, N followers, T time steps of DT seconds):
    entry, exit   (B, N)   camera timestamps (s)
    probe         (B, T)   leader position on the DT grid (m), interpolated from 1 Hz GPS
    x             (B, N, T) reconstructed follower positions (m)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

RHO_SCALE = 0.15          # veh/m, typical density used to normalise network inputs
GAP_MIN = 1.0             # m, local density rho = 1 / max(gap, GAP_MIN), so rho <= 1 veh/m numerically


def inv_softplus(y):
    return float(torch.log(torch.expm1(torch.tensor(float(y)))))


class MonotoneMLP(nn.Module):
    """h: [0, 1] -> R, non-decreasing. All weights pass through softplus (>= 0) and activations are monotone
    (tanh), so dh/dz >= 0 everywhere. Width-w, two hidden layers: a universal approximator of monotone functions
    on a compact interval as w grows."""

    def __init__(self, w=16):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(w, 1) * 0.5 + 1.0)
        self.b1 = nn.Parameter(torch.linspace(-2.0, 2.0, w))
        self.W2 = nn.Parameter(torch.randn(w, w) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(w))
        self.W3 = nn.Parameter(torch.randn(1, w) * 0.1)

    def forward(self, z):                                    # z (...,) in [0, 1]
        h = torch.tanh(F.linear(z.unsqueeze(-1) * 4.0, F.softplus(self.W1), self.b1))   # (..., w)
        h = torch.tanh(F.linear(h, F.softplus(self.W2), self.b2))
        return F.linear(h, F.softplus(self.W3)).squeeze(-1)  # (...,)


class ConstrainedSpeedDensity(nn.Module):
    """Admissible-by-construction V(rho):
        V(rho) = vmax                                                for rho <= rho_c      (free flow)
        V(rho) = vmax * (1 - (h(z) - h(0)) / (h(1) - h(0)))          z = (rho - rho_c) / (rho_max - rho_c)
        V(rho) = 0                                                   for rho >= rho_max    (jam)
    The normalisation pins the endpoints, V(0) = vmax and V(rho_max) = 0, and monotone h makes V non-increasing,
    so 0 <= V <= vmax for every density, seen in training or not. vmax, rho_max (via the jam spacing) and the
    regime change rho_c are learned. learn_regime=False fixes rho_c = 0 (ablation: no free-flow plateau)."""

    def __init__(self, w=16, learn_regime=True, vmax0=12.0, sjam0=10.0, frac_c0=0.3):
        super().__init__()
        self.h = MonotoneMLP(w)
        self.a_vmax = nn.Parameter(torch.tensor(inv_softplus(vmax0)))
        self.a_sjam = nn.Parameter(torch.tensor(inv_softplus(sjam0 - 3.0)))    # s_jam = 3 m + softplus(.)
        self.learn_regime = learn_regime
        self.a_c = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(frac_c0)))), requires_grad=learn_regime)

    def params(self):
        vmax = F.softplus(self.a_vmax)
        rho_max = 1.0 / (3.0 + F.softplus(self.a_sjam))
        rho_c = rho_max * torch.sigmoid(self.a_c) if self.learn_regime else rho_max * 0.0
        return vmax, rho_max, rho_c

    def forward(self, rho):
        vmax, rho_max, rho_c = self.params()
        z = ((rho - rho_c) / (rho_max - rho_c)).clamp(0.0, 1.0)
        zz = torch.stack([torch.zeros_like(rho_max), torch.ones_like(rho_max)])
        h0, h1 = self.h(zz)
        return vmax * (1.0 - (self.h(z) - h0) / (h1 - h0 + 1e-6))


class UnconstrainedSpeedDensity(nn.Module):
    """Baseline: a plain MLP rho -> V. Nothing stops negative speeds, non-zero jam speed or non-monotonicity."""

    def __init__(self, w=32, v0=10.0, warm_start=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 1))
        nn.init.constant_(self.net[-1].bias, v0)
        if warm_start:
            self.warm_start()

    def warm_start(self, steps=300):
        """Cold-started, this MLP collapses to a CONSTANT speed in the Neural ODE (a flat local minimum: when
        cars pass through each other, density carries no gradient). To give the baseline a fair chance it is first
        fitted to the same generic prior the Greenshields baseline starts from, max(0, 12 (1 - rho / 0.15)), on
        rho in [0, 0.2]. Extrapolation beyond that is left free."""
        g = torch.Generator().manual_seed(0)
        opt = torch.optim.Adam(self.parameters(), lr=1e-2)
        for _ in range(steps):
            rho = torch.rand(256, generator=g) * 0.2
            loss = ((self(rho) - (12.0 * (1 - rho / 0.15)).clamp(min=0.0)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def forward(self, rho):
        return self.net((rho / RHO_SCALE).unsqueeze(-1)).squeeze(-1)


class Greenshields(nn.Module):
    """Baseline: classical parametric V = vmax (1 - rho / rho_max), clipped at 0. Admissible but rigid."""

    def __init__(self, vmax0=12.0, sjam0=10.0):
        super().__init__()
        self.a_vmax = nn.Parameter(torch.tensor(inv_softplus(vmax0)))
        self.a_sjam = nn.Parameter(torch.tensor(inv_softplus(sjam0 - 3.0)))

    def params(self):
        return F.softplus(self.a_vmax), 1.0 / (3.0 + F.softplus(self.a_sjam)), torch.tensor(0.0)

    def forward(self, rho):
        vmax, rho_max, _ = self.params()
        return vmax * (1.0 - rho / rho_max).clamp(min=0.0)


class OracleSpeedDensity(nn.Module):
    """Reference only: the TRUE relation of world 'first' (vmax 15 m/s, jam spacing 7 m, headway 1.5 s).
    Not learnable; it shows the error floor left by GPS/timestamp noise, Euler steps and model mismatch."""

    def forward(self, rho):
        s = 1.0 / rho.clamp(min=1e-9)
        return torch.minimum(torch.full_like(s, 15.0), (s - 7.0) / 1.5).clamp(min=0.0)


def build(kind, **kw):
    return dict(pcnode=lambda: ConstrainedSpeedDensity(**kw),
                pcnode_noregime=lambda: ConstrainedSpeedDensity(learn_regime=False, **kw),
                mlp=lambda: UnconstrainedSpeedDensity(),
                greenshields=lambda: Greenshields())[kind]()


def rollout(V, entry, probe, dt, L=125.0, eps=0.75, record=True):
    """First-order follow-the-leader Neural ODE, explicit Euler on the DT grid.

        dx_i/dt = V(rho_i),   rho_i = 1 / (x_{i-1} - x_i)   (local density approximation; x_0 = probe)
        x_i = 0 until its entry timestamp e_i (sub-step accurate activation).

    Returns
        x          (B, N, T) positions at the END of each step (if record)
        exit_soft  (B, N)    differentiable exit time = dt * sum_k sigmoid((L - x_mid_k) / eps)
                             (time spent before the exit camera)
        v_all      (B, N, T) speeds used in each step (if record)
    """
    B, N = entry.shape
    T = probe.shape[1]
    x = torch.zeros(B, N, dtype=probe.dtype)
    xs, vs = [], []
    exit_soft = torch.zeros(B, N, dtype=probe.dtype)
    for k in range(T):
        t = k * dt
        lead = torch.cat([probe[:, k:k + 1], x[:, :-1]], 1)            # (B, N) leader of each follower
        rho = 1.0 / (lead - x).clamp(min=GAP_MIN)                       # (B, N) veh/m
        v = V(rho)                                                      # (B, N) m/s
        frac = ((t + dt - entry) / dt).clamp(0.0, 1.0)                  # share of this step after entry
        x_new = x + dt * frac * v
        exit_soft = exit_soft + dt * torch.sigmoid((L - 0.5 * (x + x_new)) / eps)
        x = x_new
        if record:
            xs.append(x)
            vs.append(v * (frac > 0))
    if record:
        return torch.stack(xs, -1), exit_soft, torch.stack(vs, -1)
    return None, exit_soft, None


@torch.no_grad()
def admissibility(V, vmax_ref=None, rho_jam_true=1 / 7.0, car_len=4.5, n=400):
    """Checks on a density grid covering every physically possible density [0, 1/car_len]."""
    rho = torch.linspace(0.0, 1.0 / car_len, n)
    v = V(rho)
    dv = v[1:] - v[:-1]
    jam = V(torch.tensor([rho_jam_true, 1.0 / car_len]))
    return dict(v_at_0=float(v[0]), v_min=float(v.min()), v_max=float(v.max()),
                v_at_true_jam=float(jam[0]), v_bumper_to_bumper=float(jam[1]),
                frac_increasing=float((dv > 1e-3).float().mean()),
                negative=bool(v.min() < -1e-3), moving_at_jam=bool(jam[1].abs() > 0.1),
                non_monotone=bool((dv > 1e-3).any()),
                admissible=bool(v.min() >= -1e-3 and jam[1].abs() <= 0.1 and not (dv > 1e-3).any()))
```

(sim.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo.)
