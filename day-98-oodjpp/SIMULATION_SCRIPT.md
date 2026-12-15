# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 98 - OOD-aware joint prediction & planning (contrastive + reconstruction filtering). One
network predicts the other cars AND plans the ego; a filter rejects candidates that look unlike real driving. TOP:
trained on real data, executes its most likely mode. BOTTOM: + counterfactual cut-ins + filter + contingency brake."
Orange line: "3 episodes picked by fixed rules before rendering (not by outcome)". Footer: "SYNTHETIC demo - toy
re-implementation of arXiv 2612.15629 from its abstract".

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~29 s):** two stacked bird's-eye strips of a 2-lane highway (top =
BASELINE, orange frame; bottom = FULL, green frame), camera locked on the ego (22 m behind to 78 m ahead), lateral
scale exaggerated x1.8. A telemetry column on the right with three graphs and a numbers block; a legend line at the
bottom.

**Cars:** ego = light-blue box in the lower lane; lead = orange box ahead in the same lane; neighbour = pink box in the
upper lane that may cut in.

* **INPUT:** grey dots = the last 2 s of positions of all three cars (what the network sees).
* **GROUND TRUTH:** white dashed line = where the lead and neighbour REALLY go in the next 3 s; a white vertical bar
  = the lead's true position 3 s ahead.
* **MODEL PREDICTION:** thin cyan lines = the 6 predicted joint modes for the lead and neighbour (brighter = more
  likely), a cyan dot = each mode's lead position 3 s ahead; thick green line = the ego plan actually executed.
  In the FULL panel the plan turns **red** with the banner "CONTINGENCY: no candidate passed the filter -> brake
  -6 m/s^2" when the filter rejects all 6 candidates.
* **Collision:** "COLLISION" in red and the panel frame flashes red.

**Scenes (rules fixed before rendering):**
1. **Adversarial cut-in** (set `adv`, first episode in index order where the neighbour cuts in on the baseline:
   episode 1). The neighbour is a Stackelberg follower: it watches the ego's announced plan and starts a 1.0-1.6 s
   cut-in when it predicts a gap of 0-5 m. Baseline: the neighbour cuts in, closest gap 0.9 m, no crash. Full: the
   ego slows earlier (~20 m/s vs ~26 m/s), the neighbour never finds its gap; one contingency replan.
2. **OOD emergency brake** (set `ood_brake`, episode 0). The lead brakes at -6 to -8 m/s², never seen in training.
   Watch the cyan dots stay far ahead of the white bar: neither model predicts the brake. The filter fires on 4
   replans but too late. **Both crash.**
3. **OOD fast, benign** (set `ood_fast`, episode 0, 32-36 m/s). Nothing dangerous happens; neither panel brakes. (In the
   full test set the filter brakes needlessly in 43 % of these episodes at least once.)

* **Telemetry 1:** ego speed: orange baseline, green full, thin grey privileged expert.
* **Telemetry 2:** gap to the car ahead in lane (m), red line at 0.
* **Telemetry 3:** FULL only: reconstruction error of the most likely candidate / its threshold (log10), dark-red
  bands = contingency active.
* **Numbers block (held-out, 4 sets x 500 episodes, 3 seeds):** success baseline 81.9 % -> full 81.2 %; OOD brake
  31.7 % -> 44.8 %; adversarial 95.8 % -> 91.7 %; benign fast 100.0 % -> 89.1 %.

**Optional inset for a rendering engine (not in my clip):** a 2x2 grid "trained on real / + counterfactuals" x
"no filter / filter", each cell a success bar for the four test sets, to show that the counterfactuals fix the
adversarial set and the filter trades benign-scene success for emergency-brake success.

**Honesty note for the voice-over:**
* Scenes 2 and 3 are episode 0 of their sets; scene 1 is the first episode with a cut-in. None was chosen by outcome.
* The clip's emergency brake ends in a crash for both planners; that is typical (53-68 % crash in that set).
* The FULL variant is not better overall in my toy (81.2 % vs 84.1 % for counterfactuals without the filter).

**Run it yourself:** `python simulate.py --out assets/oodjpp_simulation.gif --mp4 assets/oodjpp_simulation.mp4`
(add `--show` for an OpenCV window).
