# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 101 - PaDO: detection + occupancy queries that talk to each other". Cyan lines:
"Camera-only 3D panoptic occupancy: 4 RGB cameras -> 64 x 64 x 8 voxels (0.5 m), each car / pedestrian its own
instance. Detection queries and occupancy queries update each other; interaction tokens feed the shared context back
into the image features; an alignment loss ties boxes to voxels." Grey: "cyan = PaDO, orange = separate decoding +
late fusion, green = bottom-up occupancy + centre offsets. Magenta = a predicted instance that matches no single real
object; brown = car/ped voxels with no instance." Orange: "3 test scenes picked by fixed rules, including PaDO's worst
scene. Objects move at constant speed." Footer: "SYNTHETIC street world, toy re-implementation of arXiv 2612.16394
from its abstract - not Occ3D-nuScenes."

**Layout (16:9, dark UI #16181c, 1280 x 720, 10 fps, ~13 s):**
* **Top row - INPUT (4 x 288 x 120 px):** the four 96 x 40 camera images exactly as the network sees them (front,
  left, back, right; 90 deg FOV, 2 m high, pitched 10 deg down), nearest-neighbour upscaled x3, pixel noise visible.
  Overlaid: **ground-truth 3D boxes** as thin white wireframes and **PaDO's predicted 3D boxes** as 2 px cyan
  wireframes, projected with the real camera model. Caption: "INPUT: 4 cameras (all the network sees)".
* **Middle row - four bird's-eye panoptic maps (256 x 256 each, 4 px per 0.5 m voxel, x forward = up, ego = white
  rectangle in the centre):**
  * **GROUND TRUTH:** road dark grey, sidewalk light grey, buildings terracotta, trees green; each car / pedestrian in
    its own colour (golden-ratio hues, never magenta) with a white box outline.
  * **PaDO / SEPARATE + LATE FUSION / BOTTOM-UP:** the same rendering of each model's prediction (top voxel of every
    column). A predicted instance takes the colour of the ground-truth object it overlaps at IoU > 0.5; **magenta** if
    it matches nothing (false positive or two objects fused); **brown** = voxels classified car / pedestrian but left
    without an instance. Predicted boxes outlined (cyan PaDO, orange separate; bottom-up has none). Under each map:
    "PQ things NN   fused N" for the current frame.
* **Bottom-left - MODEL BELIEFS re-rendered (3 x 288 x 120):** the ground-truth volume, PaDO's volume and the bottom-
  up volume ray-cast from the FRONT camera with flat class / instance colours: shows what each model "thinks" the
  camera is looking at.
* **Bottom-right - telemetry (340 x 115):** per-frame PQ on things (0-100) as three growing lines (cyan PaDO, orange
  separate, green bottom-up), labelled "noisy: few objects per frame".
* **Footer:** "Held-out test (1,000 scenes, mean of seeds): PQ (things) x100: PaDO 38.0 | separate 35.5 | bottom-up
  36.8" and "SYNTHETIC world, toy model - not Occ3D-nuScenes numbers".

**Motion:** every car drives along its heading at 3 m/s, pedestrians walk at 1.2 m/s, anything that would enter a
building or close within 6.5 m of the ego car stops. The four cameras re-render every 0.1 s and all three models run
on every frame (no temporal memory).

**Scenes (rules fixed before rendering; 3 s each + 0.8 s hold):**
1. **First test scene with a tight parked pair (gap < 0.8 m) AND a pedestrian group** (test scene 9). Frame-0 PQ on
   things for PaDO: 34. Linger at t = 0.5 s: PaDO 49, separate 41, bottom-up 20 (the bottom-up map shows a parked
   car whose voxels never got an instance - brown).
2. **Random test scene** (numpy rng(101) -> test scene 310). Frame-0 PaDO PQ 84. At t = 2.0 s all three are close
   (PaDO 63, separate 70, bottom-up 61): an ordinary scene where the methods agree.
3. **PaDO's worst test scene** (lowest per-scene PQ among scenes with >= 3 visible objects: test scene 8). Frame-0
   PaDO PQ 0. Two pedestrians behind the ego car become one magenta, car-sized PaDO segment with a car box;
   separate decoding gets part of it right (27). Hold and caption: "PaDO's median test scene scores 42; this one 0."

**Optional insets for a rendering engine (not in my clip):** (a) a bar pair "pedestrian PQ: PaDO 17.5 vs bottom-up
10.6" and "car PQ: 58.6 vs 63.1" to show where the gain is and where it is not; (b) an ablation strip "full 37.6 / no
tokens 33.3 / no interaction 35.3 / no alignment 25.1 (seed 0)".

**Honesty note for the voice-over:**
* Scene 2 is random; scenes 1 and 3 are selected by rule, and scene 3 is PaDO's worst case. The test table is the
  evidence, not the clip.
* Per-frame PQ swings a lot because a frame holds only a few objects.
* All numbers come from my synthetic toy, not Occ3D-nuScenes; the model is rebuilt from the abstract.

**Run it yourself:** `python simulate.py --out assets/pado_simulation.gif --mp4 assets/pado_simulation.mp4` (add
`--show` for an OpenCV window).
