# Sourcing (Day 100, 2026-12-13)

**Paper:** BATPriors: Learning Behavior-Aware Trajectory Priors for End-to-End Autonomous Driving.
Haojie Gui, Kai Yang, Yuansheng Lian, Anyou Wang, Ning Deng, Mengchi Cai, Junjie Zhang, Xiaolin Tang, Meng Li, Shen Li.
[arXiv 2612.13257](https://arxiv.org/abs/2612.13257), cs.RO, submitted 8 Dec 2026 (v1). 11 pages, 5 figures, 3 tables.
No code repository listed.

**What I could read:** the abstract and metadata, via the arXiv abstract page (a stored copy from the fetch service),
[readsearch.ai](https://readsearch.ai/paper/arxiv/2612.13257v1) and
[arxivsignals.io](https://arxivsignals.io/papers/2612.13257). The full text (arxiv.org/html) was rate-limited by
the fetch service on two tries, so layer counts, the VLM used, the number of behaviours / candidates, the BEV
sampling pattern, the losses, the baselines and the ablations are **not** from the paper. Every such choice in
this repo is mine and is labelled as such.

**Taken from the abstract (paraphrased):**
* Datasets give one expert trajectory per scene although several manoeuvres can be feasible, so learning one
  behaviour-agnostic policy is ill-posed: regression averages modes, winner-takes-all needs reliable mode
  assignment, and fixed precomputed anchors adapt poorly to the scene.
* BATPriors: learnable behaviour queries, each a combination of lateral and longitudinal manoeuvres, attend to
  hidden representations from multiple layers of a vision-language model; a trajectory decoder produces
  scene-conditioned trajectory priors per behaviour; several candidates per behaviour are refined with local BEV
  features sampled in vehicle-geometry-aware regions at the future poses.
* Results: PDMS 92.7 on NAVSIM v1, EPDMS 89.3 on NAVSIM v2.

**Not from the paper (mine):** the synthetic 3-lane world and stochastic expert, the 3 x 3 behaviour grid, K = 4,
the 4-layer scene transformer that stands in for the VLM, the 6-point footprint sampling, the losses and the
selection rule, the baselines (regression, 36-mode WTA, 36 k-means anchors), the toy PDMS (modelled on NAVSIM's
PDM score: NC, DAC, TTC, comfort, ego progress, but simplified), and all numbers in `results/`.
