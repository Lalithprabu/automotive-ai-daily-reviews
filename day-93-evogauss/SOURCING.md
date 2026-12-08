# Sourcing

**Paper:** "EvoGauss: A Multimodal Structured Gaussian Evolution World Model For Occupancy Forecasting and Planning"
(Kanglin Ning, Xingtao Wang, Wenrui Li, Kaiyuan Dong, Yu Gong, Xiaopeng Fan), arXiv 2612.00716, submitted
1 Dec 2026, CC BY 4.0. No code link was found.

**What I could read:** the abstract and metadata, from the searcharxiv.org mirror (arxiv.org was rate-limited for
the fetch tool during this run). Everything attributed to the paper in this repo comes from that abstract:

* occupancy world models link 3D scene understanding with future prediction and planning;
* two named limitations: incomplete scene initialisation from limited perception, and structural drift during
  prediction because nothing enforces local rigidity;
* EvoGauss reuses semantic Gaussians and encoder features from camera-LiDAR perception, then recurrently evolves
  scene geometry and semantics together with ego-trajectory prediction;
* a local consistency training objective penalises relative-distance changes within reliable source neighbourhoods
  while allowing common translation and rotation;
* Occ3D-nuScenes: 33.54 % mean mIoU and 57.38 % mean IoU over 1/2/3 s under camera-mask evaluation, 9.21 FPS on one
  RTX 4090; state of the art among the compared sensor-input world models.

**Not read:** the PDF. So I do not know the backbone, Gaussian parametrisation (covariances, features), how
"reliable" neighbourhoods are defined, the neighbourhood radius, the loss weights, the occupancy supervision, the
planning head, the baselines' numbers or any ablation. Every one of those choices in this repo is mine.

**My construction:** the synthetic world, the perception stand-in (z-buffer visibility, sensor noise models for
"camera-LiDAR" and "camera-only"), 2D isotropic Gaussians with a fixed sigma, the kNN EdgeConv + GRU evolution, the
splat renderer, the Chamfer term, the reliability rule (same class, opacity > 0.5, < 1.8 m), the ConvGRU baseline,
the tracker + constant-velocity baseline, all metrics and all numbers in results/.
