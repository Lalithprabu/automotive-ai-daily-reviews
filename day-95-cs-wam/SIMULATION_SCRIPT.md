# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 95 - CS-WAM: a conformal safety shield on a latent world-action model. World model
predicts the gap 2 s ahead -> conformal bound (STATIC vs ONLINE ADAPTIVE) -> closed-form brake shield. Same OOD scene
twice. SYNTHETIC demo." Second line in orange: "picked as the FIRST of 31 random OOD scenes where the static-bound
shield crashes (a chosen failure case; the tables are the evidence)."

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~13.7 s):** two horizontal strips stacked on the left (top = STATIC
bound, orange accents; bottom = ONLINE ADAPTIVE bound, cyan accents), each a bird's-eye road plus a square
"space-time" inset; three live telemetry graphs and a numbers block on the right.

**Scene (one 11 s drive, identical traffic and sensor-noise draws in both strips):** two-lane road, ego (white box) on
the left edge of the strip heading right at ~20 m/s behind a lead car. A car in the adjacent lane **cuts in ~7 m
ahead at t = 1.0 s and brakes at 4 m/s²**; the **lead car brakes at -7.7 m/s² at t = 4.0 s**. Sensors are 2.5x
noisier than in training with a +2.5 m/s radar range-rate bias.

* **Bird's-eye strip (INPUT):** true cars as grey filled boxes; the noisy detections as orange outlines that jitter
  around them. A translucent keep-out zone in the strip's colour starts at the conformal bound on the obstacle's rear
  bumper (0.1 s ahead) and runs to the right edge, with a solid vertical bar at its start. Caption under the road:
  "ego v, true gap, a_nom -> a" (nominal ACC acceleration vs the shield's output). When the ego touches the obstacle
  it turns red and a red "COLLISION" label appears.
* **Space-time inset (PREDICTION vs GROUND TRUTH):** x = distance ahead of the ego's current bumper (0-60 m), y = time
  ahead (0.1 s at the bottom, 2.0 s at the top).
  * **Prediction:** magenta line = the world-action model's predicted position of the obstacle's rear bumper at each
    future step, given the nominal ACC plan.
  * **Conformal bound:** orange (top) or cyan (bottom) line left of the magenta line, = prediction - q_t·σ_k, with
    everything to its right shaded as keep-out.
  * **Ground truth:** white rings every 0.3 s = where the obstacle's rear bumper really was (known in hindsight).
  * **Ego plans:** grey dashed = the nominal ACC plan (+2 m margin), green = the shielded plan. The shield guarantees
    the green line stays left of the bound; whether the white rings stay right of the bound is the coverage question.
  * Caption: "q = ... (bound = prediction - q * sigma_k)".
  * Before the crash (t ≈ 7.8 s) the white rings in the top strip sit LEFT of the orange line: the obstacle is
    closer than the bound promised (a coverage miss, q stuck at 2.19), and the green plan hugs the wrong line. In the
    bottom strip q has climbed (~25 at that moment; typically 10-40 after the cut-in, one-step peak ~79), the cyan
    line sits well left of the magenta prediction and the rings stay right of it (covered).
* **Right, telemetry 1:** "conformal multiplier q_t": orange flat at 2.19, cyan rising after the cut-in. Below it:
  "ACI alpha_t (target 0.10; warm start +0.180)".
* **Right, telemetry 2:** "acceleration (m/s²): nominal ACC vs shield", grey thin = nominal, orange = static shield,
  cyan = adaptive shield, range -9 ... +2.
* **Right, telemetry 3:** "true in-lane gap (m)": both drop from ~40 m to ~6 m at the cut-in; the orange line reaches
  0 at t = 8.4 s; the cyan line bottoms out at 5.2 m and recovers.
* **Right, numbers (held-out, 3 model seeds, synthetic):** OOD coverage static 60.6 % / ACI 89.9 %; OOD collisions
  ACC 36.7 % / static 7.0 % / ACI 1.0 %; OOD violations ACC 60 % -> ACI 18 %; KKT shield P99 146 µs vs CBF-QP
  11,955 µs.
* **Footer, always:** "SYNTHETIC world + 59 k-param world model: a toy of arXiv 2612.07204, not the authors' model or
  data".

**Optional inset for a rendering engine (not in my clip):** a single number line labelled "acceleration (m/s²)" from
-9 to +2. Twenty small red ticks (one per horizon step, each an upper bound u_k) slide along it as the bound moves; a
grey dot (nominal ACC) and a green dot (shield output). The green dot snaps to min(a_nom, leftmost red tick), clipped
at -9: "the whole safety QP, solved by a clip".

**Honesty note for the voice-over:**
* The scene was **selected**: it is the first of 31 random OOD scenes in which the static-bound shield crashes. In the
  held-out tables the static shield crashes in 7.0 % of OOD episodes and the adaptive one in 1.0 %, not 0 %.
* The adaptive bound pays for safety with margin: average q in this clip is 14.4 vs 2.19 (static), and in OOD traffic
  the mean bound margin grows from 1.2 m to 9.4 m, mean speed falls 13.8 -> 12.0 m/s, hard braking (< -4 m/s²) rises
  to 17.5 % of steps.
* Toy artefact visible near the end: agents do not react to each other, so the cut-in car drives through the stopped
  lead car (the two grey boxes overlap). The ego always treats the nearest car in its lane as the obstacle.
* After contact the simulation does not stop; the red ego keeps moving, so post-collision frames are not meaningful.

**Run it yourself:** `python simulate.py --out assets/cswam_simulation.gif --mp4 assets/cswam_simulation.mp4` (add
`--show` for an OpenCV window, `--scripted` for my hand-scripted scene, in which neither shield crashed: min gap
3.78 m static vs 3.82 m adaptive).
