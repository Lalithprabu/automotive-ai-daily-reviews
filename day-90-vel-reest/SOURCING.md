# Sourcing

**Paper:** "Velocity Re-estimation Amplifies Motion Forecasting Errors under Tracking Noise", arXiv 2612.02303v1
(stat.ML / cs.LG), listed 1-2 Dec 2026, accepted to the WACV 2027 Workshops. Authors: Shaoyue Feng, Menglu Wang,
Xinyu Chen, HanQin Cai (author order differs between mirrors; check arXiv before citing).

**What I could read (3 Dec 2026):**
* arxiv.org (abs / html / pdf) rate-limited this whole run, so I never saw the PDF.
* Abstract and metadata: syncai.news, arxivlens.com and aiwiki.equalexperts.ai (they agree).
* The authors' code and results: github.com/fengshaoyue1221-ui/velocity-reestimation-tracking-noise (Apache-2.0,
  built on MTR). The corruption model (`perception_noise.py` in `mtr_full.patch`), the configs, the full-precision
  metrics (`results/metrics_full_precision.csv`), the error-magnitude statistics and the camera-ready control
  summaries (`results/camera_ready/*.txt`).

**Paper numbers quoted in this repo**, all on Waymo Open Motion (MTR, 14,610 validation scenarios, 63,646 targets):
* Abstract: positions clean + velocity/acceleration re-estimated at lambda = 0.5: -28.1 % mAP; positions perturbed,
  velocities clean: -4.0 %. Mixed training: default-severity mAP 0.087 -> 0.163; mean over the selected severities
  0.196 -> 0.230; clean-input 0.277 (= baseline).
* From the repo's metrics CSV (I matched the abstract with it): the default severity is lambda = 1.0, and the "selected
  severities" are lambda 0, 0.25, 0.5, 1.0 (clean-trained 0.2766 / 0.2435 / 0.1754 / 0.0868, mean 0.196; mix-trained
  0.2774 / 0.2611 / 0.2202 / 0.1629, mean 0.230). Always-corrupted training (q = 1) drops clean-input mAP to 0.195.
  The clean-trained no-velocity model gets 0.271 on clean input and 0.074 at lambda 1 (worse than with velocity).
* Camera-ready controls (repo summaries): velocity-feature only -31.6 %, acceleration-feature only -15.8 % at lambda
  0.5; a constant-velocity Kalman filter instead of finite differences helps the clean-trained model (lambda 1:
  -66.2 % -> -56.4 %) but HURTS the mix-trained one (-38.5 % -> -45.1 %).
* The repo's injected-error statistics: vehicles at 10-20 m, lambda 1: mean position error 0.285 m, mean velocity
  error 1.81 m/s.

**My construction (everything else):** synthetic intersections and agents instead of WOMD; MTR-lite (about 0.3 M
parameters, global attention, 6 modes, nearest-anchor assignment) instead of MTR (64 intention points, local
attention, GMM heads, NMS); "mAP-lite" (Waymo thresholds, no trajectory-type buckets); 8 epochs of CPU training;
cyclists absent; the noise model is a vectorised port with the authors' defaults.
