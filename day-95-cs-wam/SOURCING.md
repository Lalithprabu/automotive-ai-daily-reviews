# Sourcing & honesty disclosure (Day 95)

**Paper:** *CS-WAM: Conformal Safety-Shielded Latent World-Action Models for Real-Time Out-of-Distribution Autonomous
Driving*, Jianxun Cui, Ping Wu, Tianhao Yang. [arXiv 2612.07204](https://arxiv.org/abs/2612.07204), cs.RO (cross-list
cs.LG), v1 submitted Fri 4 Dec 2026 (4 days before this review). 7 pages, 3 figures, 5 tables. No code link.

## What I read
* The arxiv.org **abstract page** (a stored copy retrieved 2026-12-08 03:04 UTC), via a fetch tool that paraphrases;
  numbers kept exactly.
* **Not read:** the HTML full text and the PDF (the fetch service was rate-limited on arxiv.org/html three times).
  So the world-model architecture, what exactly is predicted (the abstract mentions paired 3D semantic occupancy),
  the score's normalisation, the ACI step size, the KKT formulation details, the definition of "violation", how
  OccStress-nuScenes is built, the four ID/OOD suites and all ablations are unknown to me.

## Paper-sourced (abstract)
* Problem: end-to-end planners and latent world-action models (WAMs) do well open-loop in nominal traffic but lose
  safety under closed-loop OOD shifts (dense traffic, sensor blind spots, actuator degradation). An audit on paired 3D
  semantic occupancy finds learned clearance predictors hallucinate overconfidently when perception degrades;
  iterative QP safety filters have high tail latency and fail under unmodelled OOD dynamics.
* Method: **unclipped online adaptive conformal inference (ACI) over max-over-horizon optimistic residuals**, plus an
  **exact closed-form, box-constrained longitudinal KKT shield computed via batched gradient-free rollouts**.
* Theory: delayed-feedback **O(H / (T γ))** miscoverage bound under arbitrary non-stationary shifts; zero intervention
  during nominal safe cruise; O(H) complexity, no QP solver.
* Results: coverage **89.8-90.5 %** vs **42.5-51.4 %** for static conformal prediction, five seeds, Occ3D-nuScenes and
  OccStress-nuScenes. **2,400 closed-loop MetaDrive episodes**: collisions removed in all four ID/OOD suites; OOD
  collisions **49.0 % -> 0.0 %**, total violations **59.0 % -> 31.0 %**; median latency **1.59 ms (618 Hz)**, P99
  **3.56x** lower than CBF-QP.
* Small inconsistency noticed: 1 / 1.59 ms = 629 Hz, not 618 Hz (618 Hz = 1.618 ms). Possibly a mean vs median
  difference; I could not check the full text.

## My construction (everything else)
* The synthetic world (lead car with random acceleration schedules, cut-ins, hard-brake events, sensor noise and
  radar bias regimes), the 1-D "in-lane gap" target instead of 3D occupancy, the GRU world-action model (59,201
  parameters), the per-step scale σ_k, the comfort-limited IDM ACC as nominal planner, d_min = 2 m, a ∈ [-9, 2] m/s²,
  the violation definition (gap < 2 m or time headway < 0.5 s above 2 m/s), the closed-loop protocol (32 cars x 25
  consecutive 12 s episodes, conformal state carried over), my CBF-QP baseline (one-step discrete CBF with 0.5 s
  headway, λ = 0.3, solved by SciPy SLSQP), γ = 0.005, and the α_t floor.
* **Deviation from the paper:** the paper says *unclipped* ACI. With 2 s delayed, strongly correlated labels my
  unclipped ACI drove α_t below zero often (one cut-in = ~20 misses in a row) and the bound went to its cap 27 % of
  the time on the ID stream with γ = 0.02. I floor α_t at 0.005 when computing the quantile (α_t itself is not
  clipped) and use γ = 0.005.
* "Score re-predicted with the executed actions" (the label for a prediction made at t is computed at t + 2 s by
  re-running the world model with the actions actually taken) is my reading of how an action-conditioned model should
  be calibrated in closed loop; the abstract does not say how the paper does it.
* The KKT shield is my analytic version (constant acceleration over the horizon, with a stopping case); the paper's
  uses batched gradient-free rollouts.

## Not comparable
None of my numbers measure the paper's model, data or simulator. Coverage of a 1-D gap bound on synthetic traffic is
not coverage of 3D occupancy on nuScenes; my collision rates come from a toy longitudinal world with non-reactive
agents.
