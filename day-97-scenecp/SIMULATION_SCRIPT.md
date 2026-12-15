# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 97 - Scene-level conformal guarantees for BEV object detection (+ per-axis uncertainty
scales). A detector outputs BEV boxes -> conformal calibration grows each box so the TRUE box fits inside. LEFT:
object-level CP (90 % of objects, on average). RIGHT: scene-level CP (90 % of the objects in >= 90 % of scenes)."
Second line in orange: "drive seed 7, fixed before rendering (not selected); calibration fitted on 1,500 separate
scenes". Footer: "SYNTHETIC demo - toy re-implementation of arXiv 2612.12332 from its abstract".

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~12 s):** two bird's-eye panels side by side (left = OBJECT-level CP,
orange frame; right = SCENE-level CP, green frame), a telemetry column on the right with three graphs and a numbers
block, a one-line legend at the bottom.

**Scene (identical in both panels):** the ego car (white triangle) at the bottom centre, driving up a 4-lane road at
10 m/s. Same-direction traffic ahead, oncoming traffic on the left lanes, parked cars on both kerbs, pedestrians and
cyclists on the sidewalks, a few pedestrians crossing. The view covers 2-60 m ahead and +-26 m to the sides. Weather
changes every 3.5 s: **clear -> rain -> fog**. Each weather carries its own persistent sensor bias (extrinsic yaw a few
mrad, range +-10-15 cm), shown in the header.

* **INPUT:** grey dots = the LiDAR returns of each detected object (sensor-facing edges only; sparser and noisier in
  rain and fog, with clutter points).
* **GROUND TRUTH:** thin white rectangle = the TRUE box of each object.
* **MODEL PREDICTION:** thin cyan rectangle = the refined box from the PointNet detector; thick rectangle = the
  EXPANDED ("guaranteed") box: predicted box grown by q x sigma_long along its heading and q x sigma_lat across it.
  Left uses the object-level q (1.22), right the scene-level q (1.76).
* **Misses:** when the white box sticks out of the thick box, the thick box turns red with a translucent red fill and a
  red "MISS" label.
* **Under each panel:** "this frame: 11/12 true boxes inside (92 %)" in green, or in red with "< 90 %" when below
  target; then "q = ... (margin = q x sigma per axis), median area x...".
* **What the viewer should notice:** in clear weather both panels look similar. In rain and fog the left panel often
  has 2-3 red boxes in the same frame (the shared bias hits every object), while the right panel's bigger boxes keep
  the frame at >= 90 %. Trucks get long, thin margins; pedestrians small square ones.
* **Telemetry 1:** "covered fraction of this frame's objects" (0.5-1) with a 0.9 line; orange = object CP, green =
  scene CP; background bands dark = clear, blue = rain, grey = fog.
* **Telemetry 2:** "running share of frames with >= 90 % covered": green stays near 1.0; orange falls to ~0.6.
* **Telemetry 3:** "median box area ratio (expanded / predicted)": orange ~3-4, green ~4-7, thin grey = scene CP
  without per-axis scales (~5.5).
* **Numbers block (held-out, 2,000 scenes, detector L, 3 seeds):** scenes >= 90 %: object CP 59.4 %, scene CP
  90.8 %; median area x: unscaled 5.43 -> per-axis 3.20; cars x5.42 -> x2.65.

**Optional inset for a rendering engine (not in my clip):** one truck, three rectangles: the predicted box, a box grown
by one unscaled margin on every side (square-ish halo), and the per-axis box (long margin front/back, thin margin at
the sides). Caption: "same guarantee, less road blocked".

**Honesty note for the voice-over:**
* The drive is synthetic and was fixed before rendering. In it, 99 of 105 frames meet the 90 % target with scene-level
  CP and 62 with object-level CP (clear 77 %, rain 43 %, fog 57 % of frames for object CP).
* The scene-level boxes are bigger: median area x4.96 vs x3.44 for object-level CP over the drive.
* Frames of one drive are not independent scenes; the guarantee is about scenes drawn like the calibration set.

**Run it yourself:** `python simulate.py --out assets/scenecp_simulation.gif --mp4 assets/scenecp_simulation.mp4`
(add `--show` for an OpenCV window).
