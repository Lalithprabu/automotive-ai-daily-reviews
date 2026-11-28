## Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.6 s):** "Day 85 - ProMo-CoOp: behaviour modes + convex optimisation + traffic rules. A neural
multi-modal regressor (red) vs GMM modes → QP → an STL rule gated by flow matching (blue). SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** each frame is one 0.2 s step, played at 5 fps (real time). A large bird's-eye
junction on the left, two panels top right, telemetry bottom right.

**Left: bird's-eye junction (INPUT + TRUTH + PREDICTIONS, every car):**
* A 4-way junction, two inbound lanes per arm, a yellow centre line and white stop lines. A signal dot on each arm
  (red/green) shows the seconds to the next change. On a red arm, a translucent red "no-go" box lies just beyond the
  stop line.
* Every car within 30 m: a yellow tracker box with its ID and a white 1 s history trail.
* **INPUT:** the history trail (noisy positions) plus the signal state.
* **GROUND TRUTH:** a thick green polyline, where the car really drives over the next 3 s.
* **PREDICTIONS:** 6 red lines (DeepMTP) and 6 blue lines (ProMo-CoOp). Line width = mode probability.
* A car on a red arm whose rule was NOT imposed gets an orange box.

**Top right A: FOCUS car (its own frame, forward = up, 8 px/m):**
* White hollow circles: the 10 noisy history points (the input).
* Faint brown dots: 64 Conditional Flow Matching samples of the future.
* Red lines: the 6 baseline modes. Blue lines: ProMo's QP trajectories. Green: truth.
* When red: a white stop line, a red tint beyond it and the label "STL: G[0,T_green] y <= stop line".
* Header: "P(phi_stop) = 0.xx -> ENFORCED in QP" (blue) or "NOT enforced" (orange). Footer: both top-1 ADEs.
* The focus is the fastest car approaching a red light. A car about to run the red always takes the focus.

**Top right B: STL gate panel:** one row per car facing a red light. A bar shows P(stop-line rule holds | history)
with a white tick at τ = 0.5, then "on/off" (was the rule added to the QP?), then the truth ("stops" in green, "RAN
RED" in red).

**Bottom:**
* **Live graph:** top-1 ADE (m) averaged over the cars in view, red baseline vs blue ProMo, drawn left to right over
  the 12 s scene, with scene means.
* **Held-out table** (8,000 synthetic windows, 3 seeds; minADE6 / top-1 ADE / illegal top-1):

  | Row | minADE6 | top-1 | illegal* |
  |---|---|---|---|
  | constant velocity | 2.42 | 2.42 | 36.4% |
  | DeepMTP (baseline, red) | 0.17 | 0.40 | 0.1% |
  | CFM, 6 samples | 0.25 | 0.54 | 0.3% |
  | ProMo: GMM + QP | 0.24 | 0.42 | 0.1% |
  | + STL always | 0.26 | 0.45 | 0.0% |
  | + STL, CFM gate (shown, blue) | 0.24 | 0.43 | 0.0% |

  *top-1 trajectory crosses the line on red although the car actually stopped. Footnote: "runners' top-1 ADE: always
  7.9 m, gated 1.1 m".
* **Footer:** colour legend, then always "SYNTHETIC intersection, my re-implementation from the abstract of arXiv
  2611.28720 - not the authors' model, data or benchmark".

**Scenes (60 frames = 12 s each).** Selection rules were fixed before rendering:
1. **RANDOM time window** (rng seed 85). Mean top-1 ADE: baseline 0.38 m, ProMo 0.43 m. The baseline wins 45 of 60
   frames.
2. **SELECTED: the first red-light runner** (car #67, eastern arm). At first the gate gives it P(φ) ≈ 0.8 and
   imposes the stop, so the blue forecast stops while the car does not. Within about half a second, P(φ) drops to
   0.05 and then 0.00, the rule is switched off and every model predicts it running through. Scene means 0.35 vs 0.41 m.
3. **SELECTED: the median of 12 random windows** (by ProMo − baseline). 0.35 vs 0.41 m. The baseline wins all 12
   pool windows.

**Honesty note for the voice-over:**
* Scene 1 is random; scenes 2 and 3 are selected. The table is the evidence.
* The paper's "beats state-of-the-art" claim did not reproduce here: the neural regressor is more accurate (minADE6
  0.17 vs 0.24 m). ProMo beats CFM sampling and is better on runners' top-1 error.
* What does reproduce: the flow-matching gate separates stoppers (P 0.997) from runners (P 0.12). That lets the rule
  cut illegal predictions (4.5% → 1.0% with 1,000 training windows) without destroying runner forecasts. Always
  enforcing it gives runners a 7.9 m error.
* Invented junction, one rule, perfect signal timing, 3 seeds, CPU training.

**Run it yourself:** `python simulate.py --out assets/promocoop_simulation.gif --mp4 assets/promocoop_simulation.mp4`
