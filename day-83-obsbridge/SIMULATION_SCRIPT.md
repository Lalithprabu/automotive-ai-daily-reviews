## Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.6 s):** "Day 83 - ObsBridge: forecasting pedestrians from a broken history. A clean-trained
forecaster vs an agent-wise curriculum plus a residual geometry adapter. SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** each frame is one 0.4 s step, played at 5 fps. Three 416-px panels sit on top
and two telemetry boxes below.

**Top row:**
* **A. INPUT: ego camera + tracker.** A forward-facing camera view with a horizon at 42% height and a dark green ground
  plane. Pedestrians are grey silhouettes, scaled by distance and drawn far to near.
  * Each detected pedestrian gets a thin coloured tracker box with an ID ("#9"). The box is slightly offset from the
    silhouette because monocular depth noise grows with distance (σ = 0.05 + 0.03·r m).
  * A pedestrian hidden behind a closer one keeps its grey silhouette, with dashed red edges and the label "occluded".
  * An identity-switch detection is labelled "#9 ID-SWITCH" in red.
* **A′. Visibility strip** (under A): one row per tracked pedestrian and 8 squares for the last 8 steps. A filled
  square means detected, a hollow one means missed. A red "heavy" tag marks pedestrians seen in ≤4 of 8 steps or
  missing at the current step.
* **B. BASELINE (red frame):** bird's-eye view, 16 x 16 m, ego triangle at the bottom, faint 90° field-of-view wedge.
  * Per pedestrian, the hollow white circles are the raw detections (gaps where it was missed). The thin white line
    is the recovered history from the frozen estimator, and the dark green line is the true past.
  * The bright green line is the TRUE future, 12 steps (4.8 s).
  * 20 thin red lines are sampled futures. One thick red line is the best of the 20, the one minADE scores.
  * Footer: "minADE@20 x.xx m".
* **C. ObsBridge-style (blue frame):** the same view and the same recovered history, but blue samples from the model
  trained with the curriculum and adapter.

**Bottom row:**
* **D. Live graph:** "per-frame minADE@20 (m), mean over tracked pedestrians". The red baseline and blue ObsBridge
  lines are drawn left to right over the 16 s clip on a 0 to 1.2 m axis, with the running clip means below.
* **E. Held-out table** ("2,000 synthetic scenes, 9,856 pedestrians, 3 seeds"). Columns are minADE@20 / minFDE@20 /
  heavy-agent FDE:

  | Row | minADE@20 | minFDE@20 | heavy FDE |
  |---|---|---|---|
  | ORACLE, clean history (green) | 0.506 | 0.858 | 0.869 |
  | baseline, clean-trained (red) | 1.169 | 1.493 | 1.693 |
  | trained on estimated history | 0.898 | 1.189 | 1.295 |
  | + agent-wise curriculum | 0.899 | 1.188 | 1.297 |
  | + geometry adapter, no curriculum | 0.878 | 1.173 | 1.268 |
  | ObsBridge-style (blue) | 0.878 | 1.171 | 1.269 |

  Footnote: "all rows except ORACLE see the frozen estimator's recovered history".
* **Bottom strip:** the legend, then always: "SYNTHETIC pedestrians and camera, my re-implementation from the
  abstract of arXiv 2611.32447 - not the authors' model, data or EgoTraj-TBD".

**INPUT vs GROUND TRUTH vs PREDICTION:**
* INPUT is panel A plus the hollow detection circles in B and C. The white line is the estimator's repair of that
  input.
* GROUND TRUTH is the bright green future and the dark green past.
* PREDICTIONS are the 20 red and blue samples, with the thick best-of-20.
* The world moves on every frame: the ego walks forward at 0.4 to 1.4 m/s, pedestrians avoid each other and the ego,
  turn, stop, and re-enter with new IDs after leaving the view.

**Scenes (40 frames = 16 s each).** The rules were fixed before rendering. A pool of 99 scenes was scored over its
first 8 frames, and ObsBridge won all 99.
1. **RANDOM (seed 83).** Clip mean minADE: baseline 0.97 m, ObsBridge 0.87 m. The baseline is better on 14 of 40
   frames, so leave those moments visible.
2. **SELECTED win (seed 2068).** The median of the 99 wins: 1.09 vs 0.86 m. Around t = 4.8 s a single pedestrian (#2)
   is tracked, and the baseline's best sample is closer (0.51 vs 0.81 m). Freeze there for one beat: ObsBridge spreads
   its samples wider, and sometimes that costs it.
3. **SELECTED smallest advantage (seed 2061).** There was no losing scene to show, so this is the pool scene with the
   smallest ObsBridge advantage over the first 8 frames. Over the full 16 s ObsBridge ends up well ahead (0.81 vs
   0.63 m), but the baseline wins 8 of 40 frames.

**Honesty note for the voice-over:**
* Scene 1 is random, and scenes 2 and 3 are selected. The table is the evidence.
* Most of the 25% gain comes from training on estimated histories at all (−23%). The geometry adapter adds 2.3%, and
  the gradual curriculum adds nothing measurable in this toy (+0.1%, CI −0.2…+0.4%).
* At the level of single pedestrians the baseline still wins 32% of the time.
* The clean-history oracle (0.51 m) shows how much corruption still costs: 0.37 m.
* The camera, crowds and corruption are invented. The model is 2D with no image features, trained for 12k CPU steps
  with 3 seeds.

**Run it yourself:** `python simulate.py --out assets/obsbridge_simulation.gif --mp4 assets/obsbridge_simulation.mp4`
