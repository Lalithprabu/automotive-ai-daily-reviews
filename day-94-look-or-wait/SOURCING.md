# Sourcing

* **Paper:** "Look or Wait: Dispersion-Gated Sensor Acquisition for Driving Vision-Language-Action Models",
  Cigdem Kokenoz, Alkim Domeke, Christopher Salas, Long Cheng, Mert D. Pesé, Bing Li.
  arXiv:2612.04672 (cs.CV), submitted 2 Dec 2026, 13 pages, 9 figures. arXiv non-exclusive distribution licence.
  No code link on the arXiv page.
* **What I read:** the arXiv abstract page (live, 7 Dec 2026). I paraphrase it; every number quoted from the paper in
  this repo comes from the abstract: rho = +0.33 on 768 held-out scenes (10B driving VLA, forward camera only);
  camera gain +0.58 m -> +1.49 m across dispersion quartiles; a calibrated threshold on unseen clips turns cameras
  on for 30 % of frames and captures 43 % of the benefit; deferral closes 43 % of the oracle risk-coverage gap;
  one tele camera closes 86 % of the late-horizon gap, two side cameras 34 %; replication with LiDAR on a
  truncated-diffusion planner on NAVSIM, where dispersion beats the planner's own mode-based uncertainty; two
  audits that the signal is information rather than an order-statistics artefact.
* **Not read:** the PDF. Unknown to me: which VLA, the number of samples, the exact dispersion statistic and how the
  halves are used, the error metric, the camera rigs, the calibration procedure, the audits' design. Everything
  in this repo beyond the abstract is my own construction: the synthetic world, sensors, expert, both planners, the
  split-half rule (dispersion on half A, executed plan = medoid of half B), the gate and all metrics.
* "VLA-lite" and "TruncDiff-lite" are my names. There is no language model here: VLA-lite is a 0.43 M-parameter
  autoregressive waypoint-token decoder that mimics how a VLA decodes actions, nothing more.
