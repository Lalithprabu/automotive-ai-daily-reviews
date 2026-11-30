# Sourcing

**Paper:** "OCTR2A: Real-Time RGB-to-BEV Trajectory Projection and Forecasting at Urban Intersections",
Emanuele Iacobelli, Simone Teglia, Francesco Pro, Claudia Melis Tonti, Irene Amerini.
[arXiv 2611.24352](https://arxiv.org/abs/2611.24352), listed 19 Nov 2026 (cs.AI, cs.CV, cs.LG).

I worked from the **abstract only** (read via arXivSignals). The aggregator shows a "code released" badge but
no repository URL, so I did not see the authors' code.

## Taken from the abstract
* BEV trajectories are reconstructed and predicted using only paired opposite-corner RGB cameras.
* The pipeline is per-view detection → cross-camera matching → transformer BEV projection → GRU forecaster.
* The stages are trained in cascade, mainly with a soft multi-scale spatial-overlap loss.
* The setting is 12 observed and 12 predicted frames at 10 Hz.
* Reported numbers: projection-plus-forecasting ADE/FDE between 0.144/0.140 m and 0.154/0.241 m, real time on
  one consumer GPU. On ground-truth BEV histories, the forecaster beats the strongest prior methods on SIND by 66.7%
  (ADE) and 41.7% (FDE).
* The authors introduce R3ST++, a Blender benchmark built from SIND trajectories, and test transfer to TUMTraf-V2X.

## My construction (not from the paper)
* **World:** the synthetic junction (IDM traffic, signal cycle, cars, vans, cyclists, pedestrians), the camera
  poses and intrinsics, and the detector model (box noise, misses, occlusion drops, class flips). There is no
  Blender rendering, no R3ST++, no SIND and no TUMTraf.
* **Tracking:** a perfect per-view tracker (IDs within a camera are correct).
* **Matching:** Hungarian matching on size-compensated IPM ground points with a 3.5 m gate. When the same object is
  left unmatched in both views it becomes a duplicate track. I score the view-A copy and count the rest.
* **Projector:** the token layout (box, log size and the geometric IPM point of each view), the
  [query | view A | view B] encoder with masking for missing views, and the "IPM prior + residual" head.
* **Loss:** the Gaussian-overlap (Bhattacharyya) form of the overlap loss and its scales (0.25 to 4 m). The paper's
  exact definition is not in the abstract.
* **Forecaster:** the GRU layout, the absolute-position input and the one-shot decoder.
* **Evaluation:** the baselines (raw IPM, size-compensated IPM, constant velocity), the L2/L1 and single-camera
  ablations, 3 seeds, the agent bootstrap and CPU latency.

## Not comparable
My metres are metres in an invented junction with a simulated detector. They do not test the paper's numbers.
They test the mechanisms: whether two opposite views help, whether the overlap loss beats L2/L1, whether cascade
training helps, and whether a learned forecaster beats constant velocity.
