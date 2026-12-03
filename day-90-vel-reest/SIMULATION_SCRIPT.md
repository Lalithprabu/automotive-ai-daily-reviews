# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 90 - Velocity re-estimation amplifies motion-forecasting errors under tracking noise.
0.15 m of position jitter -> ~1 m/s of velocity error -> a clean-trained forecaster falls apart. SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** a bird's-eye view of an intersection on the left (720x600), three telemetry
panels and a table on the right. 10 fps.

**Left, BEV, north-up, ~78 m wide, centred just ahead of the agent being predicted:**
* Lane centrelines as thin grey lines; other road users as grey boxes (the ego car in amber, pedestrians violet),
  drawn where the TRACKER says they are.
* The target as a green box at its tracked position.
* **INPUT:** the tracker's 11 history positions (1.1 s) as small white rings. They wobble around the true path.
* **Clean history:** small solid green dots under the rings (never shown to a model on a real car).
* **GROUND TRUTH:** the true 8 s future as a green dashed line.
* **Velocity at "now":** two 1-second arrows from the box: green = clean velocity, orange = velocity re-estimated by
  finite differences of the white rings. As noise grows, the orange arrow swings and stretches.
* **PREDICTIONS:** two fans of 6 trajectories each, line width = mode probability, a dot at the most likely endpoint:
  * red: MTR-lite trained on clean histories only.
  * blue: the same network trained on a 50/50 mix of clean and corrupted histories (the paper's mitigation).
  * grey: constant-velocity extrapolation of the tracker's state.
* Legend top-left with live minADE per model; bottom-left the condition name; bottom-right "lambda = 0.50".

**Right:**
1. "target speed input |v| (m/s): clean vs re-estimated": green and orange lines over the 1.1 s history.
2. "acceleration input |a| (m/s^2) = diff(v) / 0.1 s": the green line stays near 0-3; the orange one hits 10-30
   (axis clipped at 30). Caption: theory at lambda 1: velocity error sd 0.95 m/s per axis, acceleration 14 m/s^2.
3. "held-out mAP-lite vs lambda (3 seeds)": red (clean-trained) falls off a cliff by lambda 0.25; blue (mix)
   degrades gently; grey (no-velocity model) in between. A white vertical line marks the current lambda.
4. Table "mAP change vs clean input, clean-trained (lambda 0.5)", toy vs paper (WOMD):

| intervention | toy | paper |
|---|---|---|
| positions jittered, velocity clean | −7.6% | −4.0% |
| positions clean, velocity re-estimated | −96.8% | −28.1% |
| full corruption model | −97.0% | −36.6% |

   Under it, in blue: "mix-trained at lambda 1: mAP 0.092 vs clean-trained 0.006 (paper 0.163 vs 0.087)".

**Footer, always:** "SYNTHETIC intersections and tracker noise; my toy re-implementation of arXiv 2612.02303 (paper:
MTR on Waymo Open Motion) - not the authors' model or data".

**Scenes (seed-0 models; selection rules fixed before rendering):**
1. **RANDOM held-out agent (rng 90), severity sweep:** lambda ramps 0 -> 1 over 4 s and holds, with the SAME random
   numbers at every lambda, so the white rings drift further from the green dots and the orange arrow swings
   wider. The red fan fans out into jagged, implausible paths; the blue fan stays on the road. At lambda 1:
   minADE red 10.6 m, blue 6.3 m.
2. **SELECTED BY DATA: the hardest-braking vehicle at "now" that is not turning**, lambda 0.5, four 2-second
   phases: clean input -> "offset only" (positions jittered, velocity clean) -> "velocity only" (positions clean,
   velocity re-estimated) -> full corruption. Here the CLEAN-trained model wins: minADE red 0.46 / 0.25 / 1.51 /
   1.84 m vs blue 0.50 / 0.64 / 8.92 / 10.00 m. Say so on screen.
3. **Six more RANDOM held-out agents at lambda 1** (the paper's default severity), 1.4 s each. minADE red 13.1, 8.8,
   10.9, 7.3, 17.2, 23.6 m; blue 4.5, 2.1, 1.7, 4.3, 1.3, 1.4 m.

**Honesty note for the voice-over:**
* Scene 1 and 3 are random, scene 2 follows a fixed data rule, and in scene 2 the clean-trained model wins.
  The held-out tables are the evidence, not the clip.
* What reproduces: jittering positions with clean velocities costs little (−7.6% mAP at lambda 0.5); re-deriving
  velocity from the same jitter is what breaks the clean-trained model (−96.8%). Mixed training restores most of
  it (lambda 1: minADE 9.4 -> 3.5 m, mAP 0.006 -> 0.092). A Kalman filter helps the clean-trained model a little
  and hurts the mix-trained one, as in the paper's camera-ready control.
* What does not: the size of the effect (toy −96.8% vs paper −28.1%, because synthetic velocities and accelerations
  are exact); which feature does the damage (acceleration here, velocity in the paper); and the clean-input cost of
  mixed training (toy 0.51 -> 0.42 mAP, paper none).
* Synthetic world, MTR-lite (0.3 M parameters, 8 CPU epochs), mAP-lite without trajectory-type buckets.

**Run it yourself:** `python simulate.py --out assets/vel_reest_simulation.gif --mp4 assets/vel_reest_simulation.mp4`
(add `--show` to watch it in an OpenCV window).
