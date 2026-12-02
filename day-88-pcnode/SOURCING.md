# Sourcing

**Paper:** Dennis Bogatov Wilkman, Karl Henrik Johansson, Matthieu Barreau, "Physics-Constrained Neural ODEs for
Learning Traffic Dynamics and Trajectories from Road Entry/Exit Times", arXiv 2611.30577 (cs.LG, math.OC),
v1 23 Nov 2026, v2 25 Nov 2026. https://arxiv.org/abs/2611.30577

**What I read:** the arXiv abstract page only (paraphrased here). No PDF, no code (none is linked).

**From the abstract:**
* Task: learn microscopic traffic dynamics and reconstruct vehicle trajectories from camera entry/exit timestamps
  (EET) plus the positions of a probe vehicle leading the platoon.
* Method: Neural ODE + local density approximation -> follow-the-leader model whose speed-density relation is a
  neural network.
* Problem: with sparse data an unconstrained network can learn inadmissible relations (negative speeds, non-zero
  speed on a fully congested road).
* Fix: a normalisation applied to a monotone neural network with a learned regime change enforces the endpoint
  conditions; claimed to guarantee admissibility while still approximating any admissible relation.
* Results: first- and second-order simulations; recovers the first-order relation; mean maximum position errors
  2.50 m (first-order) and 2.51 m (second-order) on a 125 m segment. On real ring-road data the model stays
  admissible while both (unnamed) baselines violate the constraints. Large spread in real data shows the limits of a
  first-order, homogeneous-driver model.

**My construction (everything else):** the simulator (Newell-type triangular relation, probe stop-and-go profiles,
heterogeneous second-order drivers), noise levels, the exact normalisation formula, the monotone MLP, the
regime-change parameterisation, the soft exit-time loss, Euler integration, the baselines (unconstrained MLP with a
warm start, Greenshields), the ablation (no regime change), the sparse-data experiment, all numbers in this repo.
None of it is the authors' code or data. There is no ring-road experiment here.
