# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 100 - BATPriors: behaviour-aware trajectory priors for end-to-end planning". Cyan line:
"9 behaviour queries (left/keep/right x accel/cruise/decel) -> multi-layer attention -> scene-conditioned priors ->
4 candidates each -> refined with BEV features sampled at the vehicle's footprint -> pick". Grey line: "white = the ONE
demonstration, cyan = BATPriors, orange = single-trajectory regression, magenta = fixed anchors". Orange line: "3
scenes picked by fixed rules before rendering, including BATPriors' worst test scene". Footer: "SYNTHETIC 3-lane road
world - toy re-implementation of arXiv 2612.13257 from its abstract, not the authors' model or NAVSIM".

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~17 s):**
* **Top-left INPUT (394 x 140):** the 4-channel BEV raster exactly as the network sees it, +y (left) up: grey =
  drivable area (a closed lane is cut out), white = lane lines, red = vehicles now, dark red = vehicles 0.5 s ago
  (their motion cue). Header: "INPUT (what the network sees): BEV raster + ego speed".
* **Top-centre text block:** a 6-line legend of what each line in the BEV means.
* **Centre BEV (880 x 260, 13.75 px per metre, x = -12..52 m forward, y = -9..9 m):** grey road, dashed lane lines,
  a hatched orange "LANE CLOSED" block where applicable, red vehicle boxes moving at constant speed.
  * **GROUND TRUTH:** white dashed polyline = the single expert demonstration (6 waypoints, 0.5 s apart, 3 s).
    Small green X marks = end points of every behaviour the scene generator knows is feasible (the multimodal truth
    the dataset never shows the model).
  * **MODEL PREDICTION:** nine thin polylines, one per behaviour query (greens = left, yellows = keep, purples =
    right; darker = more braking), opacity proportional to the predicted behaviour probability, fading in over the
    first second. Thick cyan = the selected refined plan. Orange = regression baseline; magenta = fixed-anchor
    planner. During the intro, 36 pale-yellow dots = the 6 footprint points (centre, front bumper, 4 corners) at each
    of the 6 future poses of the chosen prior: where the refiner samples the BEV feature map.
  * **Rollout (3.1 s at 0.1 s per frame):** a solid cyan ego box drives the BATPriors plan (heading from its
    velocity), an orange outlined ghost drives the regression plan, other vehicles move. If the toy scorer flags a
    collision or off-road plan, a red banner reads "BATPriors: COLLISION (scored 0)".
* **Bottom-left bars (880 x 196):** for each of the 9 behaviours: a colour swatch, its name (greyed + "(infeasible)"
  if the generator says it cannot be driven), a bar = BATPriors' probability, a white tick = the expert's own choice
  probability (the softmax it sampled the demonstration from), a white box around the demonstrated behaviour and a
  cyan star on the selected one.
* **Right telemetry column (365 px):** (1) toy PDMS of this scene for BATPriors / regression / anchors / demo with
  sub-scores nc, dac, ttc, comf, ep; (2) planned speed vs time (white demo, orange regression, cyan BATPriors), growing
  with the rollout; (3) lateral offset vs time with lane-centre grid lines at -3.5 / 0 / +3.5 m; (4) held-out numbers.

**Scenes (rules fixed before rendering):**
1. **First slow-lead test scene with >= 3 feasible behaviours and expert max probability < 0.6** (test scene 14,
   ego 9.8 m/s, 8 of 9 behaviours feasible). Expert demo: keep-cruise. BATPriors picks keep-cruise (scene PDMS 0.92);
   regression drifts and scores 0.38 (TTC and comfort fail). Linger on the bars: BATPriors puts 0.42 on keep-cruise
   but also 0.18 each on left-accel and right-accel, where the expert had 0.03.
2. **First closure test scene with >= 2 feasible behaviours** (test scene 8, ego lane closed ahead, all 9 behaviours
   feasible within 3 s). Demo keep-accel; BATPriors keep-accel, PDMS 1.00; regression 0.97.
3. **BATPriors' worst test scene** (lowest toy PDMS, first index on ties: test scene 9, stopped vehicle, only
   left-cruise, left-decel and keep-decel feasible). The demo changes lane left. BATPriors picks right-cruise, an
   infeasible behaviour, and collides (PDMS 0); regression follows the demo (1.00). Show the red banner and hold:
   "6 % of BATPriors' test plans score 0 (regression 12 %)".

**Numbers block (4,000 held-out scenes, 2 seeds):** toy PDMS BATPriors 0.876, regression 0.785, anchors 0.831, WTA
0.731; plans ending between lanes 0.0 % vs regression 11.8 %; feasible behaviours covered within 2 m: 100 % vs anchors
99 %; expert demonstration PDMS 0.962.

**Optional inset for a rendering engine (not in my clip):** a "best-of-36 vs selected" bar pair (98.2 vs 87.6) to make
the selection bottleneck visible.

**Honesty note for the voice-over:**
* Scenes were chosen by rule, not by outcome; scene 3 is BATPriors' worst case.
* Open-loop: other vehicles do not react to the ego.
* All numbers are from my synthetic toy, not NAVSIM.

**Run it yourself:** `python simulate.py --out assets/batpriors_simulation.gif --mp4 assets/batpriors_simulation.mp4`
(add `--show` for an OpenCV window).
