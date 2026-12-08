# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.3 s):** "Day 91 - GLANCE-LT: will this pedestrian cross 2-4 s from now? Geometry (box + speed) vs a
cue-prompted, LoRA-adapted vision-language model, and their fusion. SYNTHETIC demo."

**Layout (16:9, dark UI, 1280 x 720, 15 fps):** a front-camera view on the left (800 x 450), an 8-frame "contact
sheet" strip under it, three telemetry panels and a results table on the right.

**Left, front camera (1920 x 1080 virtual sensor, 1.4 m high):** a straight road with a kerb on the right, a pavement,
building facades above the horizon. Sometimes a zebra crosswalk, a traffic light on a pole at the kerb, and a second
pedestrian stepping off the same kerb 1.5 m further ahead.
* **INPUT:** the target pedestrian in a thin RED BOX (as in the paper's prompt), the box's foot point over the last
  0.53 s as small yellow dots. Head drawn so its orientation reads: face/nose on the road side = "head turned to
  the road", full hair = facing away.
* **GROUND TRUTH:** a caption at the bottom, green "truth: steps onto the road at t = 0" or red "truth: does not
  cross", and a top-left clock "time to event: +4.00 s" counting down to +0.30 s.
* **PREDICTION overlay:** three horizontal gauges beside the box, updated every frame from the last 0.53 s:
  grey "TrEP" (box + ego speed Transformer), blue "VLM" (cue-prompted VLM-lite), green "fused"
  (beta x VLM + (1 - beta) x TrEP, beta and threshold from the held-out protocol for the nearest horizon).

**Under the camera:** the 8 crops (48 x 48, rendered at native resolution, so far pedestrians are blurry) that the
VLM-lite reads, as a film strip.

**Right:**
1. "P(cross) vs time to event": grey, blue and green curves growing from 5 s to 0.3 s; the 2-4 s band shaded (the
   question the models were trained on); a green horizontal line = the fused decision threshold.
2. "Prompt checklist": the paper's 7 cues as rows (head turned to the road, waiting at the kerb, moving towards the
   road, at a crosswalk, light red for the car, someone else crossing, ego car slowing down). For each, a blue bar =
   what the frozen cue token reads through its pretraining probe, and a dot = the simulator's truth (green = true).
   Under it the ego-speed sentence, e.g. "ego decelerated 22 -> 19 km/h".
3. "ego speed (km/h)" over the same timeline.
4. Table "held-out F1 (2000 synthetic pedestrians; paper PIE in brackets)" at 4 / 3 / 2 / 1 s:
   TrEP-lite 0.74 (0.62) / 0.75 (0.68) / 0.74 (0.72) / 0.50 (0.75);
   VLM only 0.80 (0.55) / 0.80 (0.58) / 0.81 (0.63) / 0.83 (0.60);
   VLM + TrEP 0.80 (0.66) / 0.82 (0.73) / 0.82 (0.74) / 0.83 (0.78).

**Footer, always:** "SYNTHETIC pedestrians and a 0.24 M-parameter 'VLM-lite' - a toy of arXiv 2611.37512 (paper:
Qwen2.5-VL-32B + LoRA on PIE), not the authors' model or data".

**Scenes (fresh pedestrians from the generator, seed 91; rules fixed before rendering):**
1. **The first crosser** (a "walker" who starts planning 4.3 s before the event, then turns towards the road ~1.5 s
   before). P(cross) at 4 / 3 / 2 / 1 s: TrEP 0.73 / 0.86 / **0.01** / **0.01**, VLM 0.50 / 0.75 / 0.84 / 0.76,
   fused 0.58 / 0.80 / 0.60 / 0.76. Show the grey curve dropping to zero the moment the pedestrian starts walking
   towards the road: the 2-4 s box model learned "moving towards the road = not a crosser".
2. **The first non-crosser** (walking along the pavement). TrEP 0.75 / 0.74 / 0.68 / 0.29, VLM 0.81 / 0.16 / 0.57 /
   0.80, fused 0.78 / 0.42 / 0.60 / 0.80: everyone is wrong at some horizon. Say so.
3. **The first "fake planner"** (stands at the kerb looking at the road, never crosses): the cue story's failure
   case. VLM 0.20 at 4 s rising to 0.58-0.59 at 3-2 s; fused 0.30 / 0.61 / 0.59 / 0.49.

**Honesty note for the voice-over:**
* Three single pedestrians are anecdotes, not evidence; the held-out tables are the evidence.
* What reproduces: a model that reads the pixels beats box + speed at 2-4 s (AUC 0.913 vs 0.820 at 4 s), and a late
  fusion adds a little on top (F1 0.796 -> 0.803 at 4 s, 0.805 -> 0.822 at 3 s).
* What does not: the cue-guided prompt adds little here (+0.006 AUC at 4 s, CI -0.001..+0.014) and nothing after
  fusion; with all 4,000 training pedestrians, the same network trained from scratch matches the pretrained one.
  With 400 pedestrians the pretrained, LoRA-adapted one wins (see README).
* In the paper the VLM alone is WORSE than TrEP (F1 0.55 vs 0.62 at 4 s) and the gain comes from fusion. My world
  makes the cues easy to see (frozen probes read them at 97-100 %), which flatters the visual model.

**Run it yourself:** `python simulate.py --out assets/glance_simulation.gif --mp4 assets/glance_simulation.mp4`
(add `--show` to watch it in an OpenCV window).
