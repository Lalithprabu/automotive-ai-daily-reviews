# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 93 - EvoGauss: forecast occupancy by EVOLVING the scene's Gaussians, and keep every
object rigid. Camera-LiDAR semantic Gaussians -> recurrent evolution (+ ego trajectory) -> rendered occupancy at
1 / 2 / 3 s. SYNTHETIC demo."

**Layout (16:9, dark UI, 1280 x 720, 10 fps, 12.6 s):** two square bird's-eye panels on the left (384 x 384 each,
48 m x 48 m, ego at the centre as a white car with a heading arrow, north = up), a smaller "drift" panel, a live
telemetry graph and a numbers block on the right, a held-out "IoU vs horizon" chart along the bottom.

**Scene:** a two-lane town road with parking lanes, sidewalks, walls with driveways and poles. The ego drives north
at up to 9 m/s towards a signalised four-way intersection 35 m ahead, slows behind a queue at the red light, then
moves off on green. Parked cars line both kerbs; oncoming traffic, cross traffic at the stop lines, a turning car,
pedestrians on the sidewalks and at the crosswalk.

* **Left panel - INPUT:** what perception gives for the last 1 s, as rendered semantic Gaussians (3 frames, older ones
  dimmer). Orange = vehicle, yellow = pedestrian, grey = structure; white dots = the current Gaussians the model will
  evolve. Objects hidden behind parked cars or walls are simply missing.
* **Middle panel - PREDICTION vs GROUND TRUTH:** EvoGauss-lite moves every vehicle and pedestrian Gaussian 3 s ahead:
  a dot trail per Gaussian coloured 0.5 s cyan -> 3.0 s magenta. A dim magenta fill shows the occupancy rendered from
  the 3 s Gaussians (grey for structure). **Ground truth:** thin white outlines of the TRUE footprints at +3 s and
  thin white lines along each moving object's true 3 s path. The predicted ego path is green dots, the true ego
  path white rings. Where magenta dots sit inside a white outline, the forecast was right.
* **Right top - DRIFT:** the same scene, Gaussians at +3 s from the model trained **without** the local-consistency
  loss (orange dots) over the true outlines. Cars visibly stretch along the road and spray dots between lanes.
  Text: "shape drift at +3 s (same-vehicle pairs): EvoGauss-lite 0.16 m / w/o consistency 1.76 m" live, and the
  held-out 0.23 m vs 0.80 m.
* **Right, telemetry:** "occupancy IoU at +2.0 s (%) - live" scrolling over 10 s: magenta EvoGauss-lite, orange
  w/o consistency, grey ConvGRU dense world model, yellow tracker + constant velocity. Averages over this drive:
  75.7 / 70.6 / 59.4 / 63.3.
* **Right, numbers (held-out, 1,000 scenes, mean over 1/2/3 s):** EvoGauss-lite mIoU 53.9 / IoU 74.5; w/o
  consistency 52.9 / 73.4; ConvGRU 46.5 / 62.5; tracker + CV 49.4 / 65.7; camera-only init 25.9 / 36.7.
* **Bottom chart:** held-out IoU vs horizon (0.5 -> 3 s): EvoGauss-lite 77.0 -> 71.9, w/o consistency 77.0 -> 70.1,
  ConvGRU 62.8 -> 62.5, tracker + CV 70.3 -> 61.8, persistence 61.4 -> 61.4. The two Gaussian models separate
  only after ~1.5 s.
* **Footer, always:** "SYNTHETIC 2D world and a 0.1 M-parameter model - a toy of arXiv 2612.00716 (paper:
  camera-LiDAR 3D Gaussians, Occ3D-nuScenes), not the authors' model or data".

**Optional inset for a rendering engine (not in my clip):** one car's 8 Gaussians at t = 0 and t = 3 s side by side,
with the 1.8 m neighbourhood edges drawn as thin lines: with the loss, the lattice translates and rotates through a
turn intact; without it, the edges stretch and the lattice smears along the lane.

**Honesty note for the voice-over:**
* One 10 s drive is an anecdote; the held-out tables are the evidence.
* What reproduces: the rigidity loss cuts shape drift 3.4x (both seeds); evolving Gaussians beats a dense ConvGRU
  world model by 8 mIoU; camera-LiDAR initialisation matters enormously (+28.7 mIoU over camera-only Gaussians).
* What does not: the occupancy gain from the rigidity loss shows on one seed (+2.1 mIoU) and not the other (-0.0).
  Gaussians on moving cars do not stay with their own car (~10 m end-point error vs 2.4 m for a tracker); most of the
  gain over the tracker is cleaning up the static scene, and the tracker wins on pedestrians. With camera-only input
  the Gaussian model falls below the dense model.

**Run it yourself:** `python simulate.py --out assets/evogauss_simulation.gif --mp4 assets/evogauss_simulation.mp4`
(add `--show` to watch it in an OpenCV window).
