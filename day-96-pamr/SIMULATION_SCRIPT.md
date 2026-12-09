# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 96 - PAMR: Precedence-Aware Mode Repair for multimodal trajectory forecasting. A frozen
K = 6 forecaster predicts 4 s of two cars -> who enters the conflict zone FIRST? -> PAMR re-times modes (monotonic
time warp) and re-selects. SYNTHETIC demo." Second line in orange: "picked as the FIRST of 14 contested test episodes
where the base mode set misses the true order for >= 5 frames (a chosen case; the tables are the evidence)."

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~8.5 s):** two square bird's-eye panels side by side (left = BASE
forecaster, grey frame; right = PAMR, green frame), a telemetry column on the right with three graphs and a numbers
block, a one-line legend at the bottom.

**Scene (held-out test episode #26, identical in both panels):** a four-way junction with a yellow translucent
**conflict zone** (14 x 14 m box). Car **A** (light blue) comes from the south, northbound, and will turn left. Car
**B** (pink) comes from the west, eastbound, going straight. Free-flow arrival gap +0.86 s (A would arrive slightly
earlier). In reality **A yields and B goes first**: A brakes to a stop 1.5 m short of the zone and goes once B has
cleared it.

* **INPUT:** both cars as rotated rectangles, with a dotted 2 s history trail behind each.
* **GROUND TRUTH:** white rings on each car's real future position every 0.5 s for the next 4 s (known in hindsight).
  Rings that bunch up show a car waiting.
* **MODEL PREDICTION:** 6 joint futures. Each future draws BOTH cars' paths in ONE colour that encodes its
  precedence story: **cyan = A enters the zone first, orange = B first, grey = neither within 4 s**. Line width scales
  with the mode's probability; the top-1 future is thick, with filled dots and time labels ("2.3s") where each car
  enters the zone.
* **Left panel (BASE):** at t ≈ 2.7 s all six futures are cyan: every mode says A goes first. Caption in red: "true
  order in the 6 modes: MISSING"; "top-1 says A first (WRONG)".
* **Right panel (PAMR):** the same six, except one low-probability mode is re-drawn **dashed orange**: same paths,
  re-timed so B enters the zone at ~2.9 s while A holds short. A hollow orange dot marks B's zone entry. Captions:
  "true order in the 6 modes: YES" (green), "1 re-timed mode(s) (dashed)"; the top-1 is still cyan, "top-1 says A first
  (WRONG)".
* Once a car enters the zone the forecasts disappear and both panels read "order resolved: B first". The cars keep
  moving: B crosses, A starts its left turn.
* **Right, telemetry 1:** "P(A enters first)", 0-1. Grey = probability mass of the base modes that say A first;
  green = the precedence net (PAMR-Select's context model); white dashed = truth (0, B first). Both start high (wrong)
  and fall to 0 as A visibly brakes; the base modes flip about 1 s before the precedence net.
* **Right, telemetry 2:** "distance to the zone (m, 0 = inside)" for A (blue) and B (pink).
* **Right, telemetry 3:** "speed (m/s)": B steady at ~10 m/s; A decelerating to 0, then pulling away.
* **Right, numbers (held-out, open windows, marginal forecaster, 3 seeds):** order coverage 90.1 -> 99.5 %; order
  collapse 11.1 -> 3.4 %; top-1 order accuracy 67.8 -> 75.4 %; minADE 0.49 -> 0.41 m.
* **Footer, always:** "SYNTHETIC world, 432 k-param MLP: a toy of arXiv 2612.09020".

**Optional inset for a rendering engine (not in my clip):** a "time-warp" strip: x = clock time 0-4 s, y = warped
time tau(t). The base mode is the diagonal; the yielder's warp bends flat (time almost stops while it holds before the
zone), then rises again at slope 1 once the leader has cleared; the leader's warp rises steeper than the diagonal
where its stall is compressed. Caption: "same path, new timing: tau is monotonic, so the car never reverses".

**Honesty note for the voice-over:**
* The scene was **selected** by a fixed rule (first of 14 contested episodes with a >= 5-frame coverage miss). Over its
  34 forecast frames the base set misses the true order in 9 and PAMR in 3; **the top-1 is wrong in 11 frames for
  both**: PAMR repaired coverage, not the decision, because the precedence net was also wrong early on.
* On my JOINT forecaster PAMR changes nothing (coverage was already ~100 %); the clip uses the MARGINAL one.
* Re-timed modes brake harder than the base modes (mean 4.9 vs 2.9 m/s², P95 7.0 vs 4.9).

**Run it yourself:** `python simulate.py --out assets/pamr_simulation.gif --mp4 assets/pamr_simulation.mp4` (add
`--show` for an OpenCV window).
