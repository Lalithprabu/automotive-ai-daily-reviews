# Sourcing

**Paper:** GeoTex: Geometry-as-Texture Encoding and History-Grounded 4D Occupancy Forecasting. Shijun Guo, Yaming
Yang, Haoran Xu, Wei Zhao, Ziyu Guan, Cai Xu, Peixi Peng. arXiv 2611.33693 (cs.CV), listed 26 Nov 2026.

**What I read:** the abstract only, via the arXivSignals mirror (arxiv.org was rate-limited; the HTML full text
was not fetched). The abstract says code is in the supplementary material. I did not use it.

**Taken from the abstract:**
* The problem: 4D occupancy forecasting (how a 3D semantic occupancy scene evolves), for driving world models.
* The critique: existing methods borrow image encoders (height channelization or plane factorization) and do not
  model within-column height patterns and cross-column relations jointly before compression; forecasting
  underuses history and loses the initial observation evidence.
* The mechanisms: joint encoding into compact continuous latents; content-dependent height unfolding and geometric
  interaction in the decoder; a fixed cross-observation relational memory; target-referenced residual updates;
  decoder-only adaptation after prediction training.
* The numbers: average forecasting mIoU +9.79% and IoU +11.91% relative to GenieDrive; parameters 3.47M -> 2.33M;
  larger gains at longer horizons. The abstract names no dataset.

**My construction (not from the paper):** the synthetic street, voxel grid, classes and ego model; every size,
kernel and layer; the slot form of the height unfolding; global cross-attention with ego-shifted positions as the
"relational memory"; ego alignment by grid_sample as my reading of "target-referenced"; the latent-MSE rollout loss;
the class weights; the baseline (a height-channelized AE + plain AR forecaster, a GenieDrive/OccWorld-like stand-in,
NOT GenieDrive itself); the persistence baselines; all results.
