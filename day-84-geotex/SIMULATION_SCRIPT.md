# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 84 - GeoTex: forecasting the 3D world around the car. A height-channelized forecaster vs
GeoTex-style (joint column encoding + memory + residuals). SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** each frame is one 0.5 s world step, played at 4 fps. Four 306-px panels on top,
four bird's-eye panels in the middle, three telemetry boxes below.

**Top row (isometric voxel views, camera behind-right-above the ego; the ego is a white outline on the road):**
* **A. INPUT: occupancy observed now (t).** A 32 x 32 x 8 voxel street: grey road, light sidewalks, green terrain,
  tan buildings 3-8 voxels tall, green trees (thin trunk, canopy above EMPTY air), cyan sign gantries (posts plus a
  beam over the road with nothing beneath it), orange cars, red-orange trucks, magenta pedestrians.
* **B. GROUND TRUTH at t + 2.0 s (green frame).** The same street 4 steps later, shifted backward by the ego's travel.
  New buildings enter at the far edge; vehicles move on.
* **C. BASELINE (red frame):** the height-channelized forecaster's voxels at t + 2 s. Footer "mIoU 0.xx". On the
  test set its weakest static class is trees (vegetation IoU 0.59).
* **D. GeoTex-style (blue frame):** the same, from the joint-column autoencoder + relational memory + residuals
  (vegetation IoU 0.76, cars 0.48 vs 0.41).

**Middle row (bird's-eye, forward = up, 6 px per cell):**
* **INPUT BEV:** top-most class per column, yellow tracker boxes with IDs on vehicles, magenta on pedestrians, and
  white 1 s history trails.
* **TRUE paths now -> t+2.0 s:** the true t + 2 s grid with a green polyline per vehicle from its position now to its
  position at t + 2 s (dot at the end), all drawn in the t + 2 s ego frame.
* **BASELINE / GeoTex-style error maps (above ground only):** correct class in its own colour, white = occupied but
  wrong class, RED = false positive, BLUE = missed. Ground is dark.

**INPUT vs GROUND TRUTH vs PREDICTION:** INPUT = panel A + input BEV (the last 3 frames are what the models get, plus
the ego's planned displacement). GROUND TRUTH = panel B + green paths. PREDICTIONS = panels C, D and their error maps.

**Bottom row:**
* **Live graph:** "per-frame semantic mIoU of the forecast 2.0 s ahead", red baseline and blue GeoTex lines drawn left
  to right over the 16 s clip on a 0-1 axis, clip means underneath.
* **Horizon plot:** mIoU at 0.5 ... 3.0 s for the current frame (solid) and the held-out test set (dashed). The blue
  dashed line pulls away from the red one as the horizon grows.
* **Held-out table** (400 synthetic sequences, avg over 0.5-3.0 s; mIoU / IoU / dynamic-class mIoU):

  | Row | mIoU | IoU | dyn |
  |---|---|---|---|
  | ego-warp persistence | 0.678 | 0.846 | 0.163 |
  | baseline: channelized + AR (red) | 0.690 | 0.878 | 0.335 |
  | + GeoTex representation | 0.712 | 0.881 | 0.350 |
  | + residuals | 0.724 | 0.888 | 0.369 |
  | + memory (GeoTex-style, shown, blue) | 0.725 | 0.889 | 0.370 |
  | + decoder adaptation (class-weighted) | 0.699 | 0.851 | 0.362 |
  | ceiling: AE of true future (green) | 1.000 | 1.000 | 1.000 |

* **Footer:** colour legend, then always "SYNTHETIC street and voxels, my re-implementation from the abstract of arXiv
  2611.33693 - not the authors' model, data or benchmark".

**Scenes (32 frames = 16 s each).** Selection rules were fixed before rendering: a pool of 60 streets was scored on
mIoU@2 s over its first 8 frames. GeoTex won 59, lost 1.
1. **RANDOM (seed 84).** Clip mean mIoU@2 s: baseline 0.633, GeoTex 0.678. The baseline wins 0 of 32 frames.
2. **SELECTED median win (seed 3053).** 0.686 vs 0.723. The baseline wins 6 of 32 frames; leave those visible.
3. **SELECTED the only loss (seed 3015).** It lost the first 8 frames narrowly; over the full 16 s GeoTex ends ahead
   (0.677 vs 0.710) and the baseline wins 2 of 32 frames.

**Honesty note for the voice-over:**
* Scene 1 is random; scenes 2 and 3 are selected. The table is the evidence.
* The clip shows GeoTex WITHOUT decoder-only adaptation, because my class-weighted adaptation lowered mIoU 3.6% and
  IoU 4.3%. A plain-CE adaptation, chosen after seeing that, adds +0.5%.
* Ego-warp persistence (shift the last frame by the ego's travel) beats every learned model on trees and gantries.
  The learned models win on moving vehicles.
* Pedestrians are nearly invisible to every model (IoU 0.02-0.14).
* Invented street, 32x32x8 grid, 2 seeds, CPU training.

**Run it yourself:** `python simulate.py --out assets/geotex_simulation.gif --mp4 assets/geotex_simulation.mp4`
