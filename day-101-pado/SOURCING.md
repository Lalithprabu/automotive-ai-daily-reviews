# Sourcing

**Paper:** "PaDO: Bridging Sparse Detection and Dense Occupancy for 3D Panoptic Driving Scene Understanding",
Hanyoung An, Sungwoo Park, Suhyeon Lee, Hongje Seong. [arXiv 2612.16394](https://arxiv.org/abs/2612.16394), cs.CV,
submitted 10 Dec 2026, accepted at AAAI 2027.

**What I read:** the arXiv abstract page (via the fetch service's stored copy) and the arXivSignals summary page. The
PDF (arxiv.org/pdf/2612.16394) was rate-limited by the fetch service twice, so I did **not** read the method section,
tables or ablations. arXivSignals marks the code as released; I did not find or use it.

**From the abstract (paraphrased):**
* Camera-based 3D panoptic occupancy needs dense scene understanding and consistent foreground objects.
* Prior methods either take object cues from the occupancy side or merge detection and occupancy after decoding them
  separately.
* PaDO updates detection and occupancy queries jointly through query-level interaction and feeds their shared
  context back to image features with learnable interaction tokens.
* An occupancy-detection alignment loss reduces the mismatch between object-level and voxel-level supervision.
* Occ3D-nuScenes: 21.8 RayPQ at 24 epochs (24.6 % above the previous best), 23.5 RayPQ at 48 epochs; semantic
  occupancy and 3D detection stay competitive.

**Everything else is mine:** the synthetic world and renderer, the camera rig, the LSS-style lift, the query
initialisation from heatmap peaks, the 16 x 16 occupancy queries, the number and placement of interaction layers and
tokens, the mask-embedding panoptic head, the exact form of the alignment loss, the baselines, metrics (voxel PQ on
camera-visible voxels, not RayPQ) and every number in this repository. None of my numbers are comparable to the
paper's.
