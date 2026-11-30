## Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 86 - OCTR2A: two roadside cameras -> bird's-eye trajectories -> 1.2 s forecasts.
Ground-plane projection + constant velocity (red) vs transformer projector + cascade GRU (blue). SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** each frame is one 0.1 s step, played at 10 fps (real time). Two camera views
stacked on the left, a large bird's-eye view in the centre, telemetry on the right.

**Left: the INPUT, two camera views (448x252 each):**
* Camera A sits on an 8 m pole at the south-west corner and camera B at the north-east corner. Both look down at
  the centre of a 4-way junction: grey asphalt, a yellow centre line, white stop lines, zebra crosswalks 10 m out,
  grass at the edges.
* Road users are flat-shaded 3-D boxes: cars (steel blue), vans (sand), cyclists (amber) and pedestrians
  (lilac).
* Every detection gets a thin yellow 2-D box labelled with its cross-camera ID (e.g. "#117"). An "A" or "B"
  suffix means only that camera matched it.
* A pair matched to the WRONG object gets a red box labelled "#ID WRONG". A duplicate track (the same object left
  unmatched in both views) is labelled "dup".
* Caption under each view: "INPUT: camera A (SW corner, 8 m pole) - N detections".

**Centre: bird's-eye view (460x460, 7.4 px/m), GROUND TRUTH vs PREDICTIONS:**
* Road layout, signal dots (red/green) on each approach, both camera icons with grey field-of-view lines.
* **GROUND TRUTH:** grey filled footprints (true 3-D box outlines from above) and a thick green polyline showing
  where each agent really goes over the next 1.2 s.
* **BASELINE (red):** a red X at each agent's IPM point (box bottom projected onto the ground, shifted by a typical
  half-length, averaged over cameras). A thin red line is its constant-velocity forecast.
* **OCTR2A (blue):** a blue dot at the transformer's BEV estimate, a faint blue trail of its last 1.2 s
  (the reconstructed history) and a thick blue 1.2 s forecast.
* A wrongly matched agent's X turns bright red.

**Right: telemetry (330 px wide):**
* **Live graph 1:** BEV projection error now (m, mean over agents in view), red IPM vs blue OCTR2A, with the scene
  means.
* **Live graph 2:** 1.2 s forecast ADE (m), red IPM + CV vs blue OCTR2A.
* **Held-out table** (92.5k agent-frames, 16k windows, 3 seeds):

  | Row | mean | median |
  |---|---|---|
  | IPM + size comp., A+B (red) | 0.57 | 0.36 |
  | transformer, L2 loss | 0.32 | 0.20 |
  | transformer, L1 loss | 0.32 | 0.20 |
  | OCTR2A, overlap loss (blue) | 0.32 | 0.19 |

  | 1.2 s forecast | ADE | FDE |
  |---|---|---|
  | CV on IPM tracks (red) | 0.89 | 1.33 |
  | CV on true tracks | 0.19 | 0.46 |
  | GRU on true tracks | 0.06 | 0.17 |
  | OCTR2A, cascade (blue) | 0.33 | 0.58 |
* Latency line: "CPU latency/frame: match 1.3 ms, projector 2.1 ms, GRU 1.8 ms -> 5.3 ms for 21 agents (1 thread)".
* **Footer, always:** "SYNTHETIC junction and cameras, my re-implementation from the abstract of arXiv 2611.24352
  - not the authors' model, R3ST++, SIND or TUMTraf data".

**Scenes (80 frames = 8 s each).** Selection rules were fixed before rendering:
1. **RANDOM moment** (rng seed 86). Scene means: projection 0.56 m (IPM) vs 0.30 m (OCTR2A); forecast ADE 0.82 vs
   0.30 m. 11 wrong matches in 958 tracked pairs.
2. **SELECTED: the busiest 8 s** (most agents in view). Projection 0.54 vs 0.30 m; forecast 0.82 vs 0.31 m.
   90 wrong matches in 2,005 pairs.
3. **SELECTED: the median of 9 random windows** (by OCTR2A − baseline forecast ADE). Projection 0.56 vs 0.31 m;
   forecast 0.92 vs 0.31 m. OCTR2A wins all 8 distinct pool windows.

**Honesty note for the voice-over:**
* Scene 1 is random; scenes 2 and 3 are selected. The table is the evidence.
* What reproduces: a learned projector beats geometric projection by 44%. Cascade training is what makes the
  forecaster work on real (imperfect) tracks: trained on perfect tracks, it scores 4.6 m.
* What does not: the soft multi-scale overlap loss ties L2/L1. The second camera adds coverage (76% -> 94%), not
  accuracy where camera A already sees the object.
* Invented junction, simulated detector, perfect per-camera tracking, 3 seeds, CPU training.

**Run it yourself:** `python simulate.py --out assets/octr2a_simulation.gif --mp4 assets/octr2a_simulation.mp4`
