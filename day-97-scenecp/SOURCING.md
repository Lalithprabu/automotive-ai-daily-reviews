# Sourcing

**Paper:** "Scene-Level Conformal Guarantees for Bird's-Eye-View Object Detection with Per-Axis Uncertainty Scales",
Mehak Saleem, Eunjeong Hyeon. arXiv [2612.12332](https://arxiv.org/abs/2612.12332) (cs.CV), listed 9 Dec 2026.

**What was readable (10 Dec 2026):** the abstract, via arxivsignals.io and the alphaxiv.org landing page.
arxiv.org/abs was rate-limited by the fetch service twice; the alphaxiv PDF page did not load. No code link was found.

## Paper-sourced (abstract)
* Problem: planners use predicted boxes; underestimated boxes can cause unsafe manoeuvres.
* Standard conformal prediction gives object-level (average) coverage only; failures cluster within scenes because
  objects share conditions (weather, traffic, sensor behaviour).
* The guarantee is moved to the scene: a prescribed fraction of the objects in a new scene lie fully inside their
  expanded BEV boxes. Post hoc.
* Per-axis adaptive uncertainty scaling: separate longitudinal and lateral margins per object.
* Evaluation: 4 detectors, nuScenes and Waymo; baselines object-level CP and hierarchical CP.
* Numbers: +15.6 to +34.8 percentage points of scenes meeting the within-scene target vs the baselines; median area
  ratio -18.8 % to -44 % vs unscaled calibration.

## My construction (not from the paper)
* The synthetic LiDAR world (conditions, shared sensor bias, point model, proposals), the PointNet refiner, and the
  two detector sizes.
* The score (axis excess of the true corners in the predicted frame, divided by per-axis scales), the scale estimator
  (a head trained with a 90 % pinball loss), and the isotropic ablation.
* The scene-level rule (S_j = ceil(beta n_j)-th score per scene, split-conformal quantile over scenes), beta = 0.9,
  alpha = 0.1, the hierarchical baseline (1/n_j-weighted quantile), and the "matched" object-level baseline.
* All numbers in this repo.
* The short name "SceneCP" for folders and files.
