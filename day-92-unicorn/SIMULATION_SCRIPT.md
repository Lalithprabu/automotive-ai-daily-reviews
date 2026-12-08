# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 92 - UniCORN: forecast the next 2 s of 4D occupancy AND answer questions about it. One
model, camera-only history, text-guided token selection -> shared 'LLM' -> answers + occupancy refinement.
SYNTHETIC demo."

**Layout (16:9, dark UI, 1280 x 720, 10 fps, 12.6 s):** two square bird's-eye panels on the left (384 x 384 each,
48 m x 48 m, ego at the centre as a white car with a heading arrow, north = up), a question panel and a live
telemetry graph on the right, a held-out "IoU vs horizon" chart along the bottom.

**Scene:** a two-lane town road with parking lanes, sidewalks and building blocks; the ego drives north at 6 m/s
(22 km/h) towards a four-way intersection 30 m ahead. Parked cars line both kerbs; oncoming cars, a turning car,
cross traffic braking at the stop line, pedestrians on the sidewalks and one at the crosswalk.

* **Left panel - INPUT:** what the cameras give after lifting to bird's-eye view, the last 1.5 s (4 keyframes,
  older ones dimmer). Orange = vehicle evidence, yellow = pedestrian, grey = structure, dark grey = seen-free
  road, **black = never observed** (shadows behind parked cars and buildings). Surfaces are smeared along the
  viewing ray (camera depth uncertainty). Parked and moving cars look the same here.
* **Middle panel - PREDICTION vs GROUND TRUTH:** the model's forecast of movable objects at +0.5 / +1.0 / +1.5 /
  +2.0 s as a colour ramp (cyan -> blue -> violet -> magenta) under the current occupancy (white); predicted flow
  as small green arrows on moving objects; static structure in grey. **Ground truth:** thin white outlines of the
  true footprints at +2.0 s and thin white lines along each moving object's true 2 s path. Where magenta sits
  inside a white outline, the forecast was right.
* **Right panel - REASONING:** the question of the current 2.5 s slot in plain words, generated from the
  simulator's future and asked using history only, e.g. "In 2.0 s, will there be a pedestrian in the right near
  zone?". Answer bars (green = the true answer, magenta = others), a verdict line ("truth: no  model: no  CORRECT"
  in green or "WRONG" in red), and a 12 x 12 token map: the 36 of 144 bird's-eye tokens the semantic-guided
  interaction kept for this question (magenta), the asked zone outlined in green, the ego as a small white square.
* **Right, telemetry:** "GMO IoU at +2.0 s (%) - live" scrolling over 10 s: magenta UniCORN-lite (joint),
  grey OCFNet-lite (occupancy-only, no LLM path), orange persistence of the observed frame. In this drive the
  averages are 43.3 / 45.2 / 6.9: the joint model is a little behind the occupancy-only one. Show it.
* **Bottom chart:** held-out GMO IoU vs horizon (0 -> 2 s, 1,500 scenes): grey OCFNet-lite 72.7 -> 49.5,
  magenta UniCORN-lite 66.9 -> 45.7, teal current-frame-only 60.8 -> 40.7.
* **Footer, always:** "SYNTHETIC town and a 0.3 M-parameter model - a toy of arXiv 2612.05416 (paper: 7B VLM,
  nuScenes / OpenOccupancy / DriveReason-4D), not the authors' model or data".

**Question slots (seed 92, fixed before rendering):**
1. t = 0.0 s, TE: "In 2.0 s, will there be a pedestrian in the right near zone?" truth no, model **no** (0.93).
2. t = 2.5 s, SE: "The vehicle now in the rear near zone: moving or stopped in 1.0 s?" truth moving, model
   **stopped** (0.83). Wrong: highlight it.
3. t = 5.0 s, TC: "The vehicle now in the front-left far zone: closer to us in 0.5 s than now?" truth no, model
   **no** (0.93).
4. t = 7.5 s, Behavior: "The vehicle now in the rear-left near zone, next 2 s?" truth turn, model **straight**
   (0.49, turn 0.33). Wrong.

**Honesty note for the voice-over:**
* Four questions are anecdotes; the held-out tables are the evidence (~79 % accuracy on ~4,500 TE / SE / TC test questions vs
  57 % for a blind majority answer).
* What reproduces: one network does both tasks from history alone; history is worth +5.8 future IoU; training
  the two tasks together improves behaviour answers (+2.3 / +4.5 points, two seeds).
* What does not: at equal loss weights the joint model forecasts worse than an occupancy-only one (-4.9 IoU, both
  seeds); down-weighting the QA loss to 0.25 cuts that to -1.7 (one seed). The token selection barely favours the
  asked zone (10.5 % vs 8.4 % chance). The LLM path adds nothing to occupancy on its own.
* In the paper, UniCORN leads on average future IoU (29.21) but not at 2 s (26.94 vs 28.60 for Drive-OccWorld).

**Run it yourself:** `python simulate.py --out assets/unicorn_simulation.gif --mp4 assets/unicorn_simulation.mp4`
(add `--show` to watch it in an OpenCV window).
