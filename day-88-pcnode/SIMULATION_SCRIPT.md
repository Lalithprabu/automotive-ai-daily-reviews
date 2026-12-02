# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 88 - PC-NODE: every car's path from two camera timestamps + one probe car.
Physics-constrained Neural ODE (blue) vs unconstrained MLP Neural ODE (red) vs truth (green). SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** each frame is 0.4 s of traffic, played at 10 fps (4x real time). Road strips
on top, the time-space diagram and the learned speed-density curves in the middle, the results table on the right,
a live error graph at the bottom.

**Top: three road strips (one lane, -30 m to 160 m, 6 px/m), same moment:**
* Two vertical camera lines across all strips: "CAM entry" at 0 m and "CAM exit" at 125 m. A line flashes white
  for 0.3 s whenever a camera logs a timestamp.
* The probe car (yellow) leads the platoon in every strip; a small yellow dot above it marks its latest 1 Hz GPS fix.
* **"GROUND TRUTH (hidden)":** solid green 4.5 m cars.
* **"PC-NODE":** solid blue cars, with dark-green outlines showing where the true cars are. Blue sits on the
  outlines; in the densest queues it keeps slightly larger gaps than the truth (it learned a 9.4 m jam spacing).
* **"unconstrained MLP":** solid red cars over the same outlines. In free flow red runs ahead of the outlines (it
  learned 17 m/s instead of 15). A magenta X marks any car closer than 4.5 m to its leader (rare in world A).

**Middle-left: the time-space diagram (position 0-140 m vs time), drawn live up to a moving cursor:**
* **INPUTS:** short white ticks on the 0 m line (entry timestamps) and on the 125 m line (exit timestamps), yellow
  dots along the probe's path (GPS).
* **GROUND TRUTH:** thin green lines, one per car. Where the probe stops downstream, the lines flatten into a queue
  that spills back through the section.
* **PREDICTIONS:** blue lines (PC-NODE) and red lines (MLP), starting at each white entry tick. Blue lies on green
  through the stops; red drifts by a few metres in the free-flow stretches.

**Middle: "learned speed-density relation V(rho)":** speed (−4 to 18 m/s) vs density (0-0.24 veh/m). A purple band
below 0 is labelled "V < 0: inadmissible"; a vertical line at 1/4.5 veh/m is labelled "bumper to bumper".
Curves: green truth (flat at 15 m/s up to 0.034, then curving down to 0 at 0.143), blue PC-NODE (flat at 14.8, then
down, reaching exactly 0 at 0.106 and staying there), red MLP (starts at 16.8, follows the truth, then dips just
below zero past 0.17), grey Greenshields (a straight line). Each car's current operating point is a dot on its
curve (blue/red), sliding as the queue forms and clears.

**Right: held-out table (64 test episodes x 24 cars x 3 seeds), mean max position error in the section (m):**

| V(rho) | A (1st-order) | B (2nd-order, mixed) | C (2nd-order) | admissible (of 3) |
|---|---|---|---|---|
| true V* (floor) | 2.9 | 16.4 | 10.9 | - |
| Greenshields | 25.5 | 24.1 | - | 3 / 3 / - |
| unconstrained MLP | 5.5 | 11.0 | 12.5 | 0 / 2 / 2 |
| PC-NODE, no regime change | 3.1 | 10.2 | - | 3 / 3 / - |
| PC-NODE | 3.0 | 10.0 | 10.7 | 3 / 3 / 3 |

Under it: "paper (abstract): 2.50 m (1st) / 2.51 m (2nd)" and "only 6 training episodes (World A): MLP 6.38 m
(0/3 adm.), PC-NODE 3.20 m (3/3)". Below: this episode's error for both models, and a key for the inputs.

**Bottom graph:** "mean |position error| of the cars inside the section right now (m)", blue vs red, 0-10 m.

**Footer, always:** "SYNTHETIC road, drivers and sensors; my re-implementation from the abstract of arXiv
2611.30577 - not the authors' model, data or ring-road experiment".

**Scenes (World A, seed-0 models; selection rules fixed before rendering):**
1. **RANDOM test episode** (rng seed 88 -> episode 32, 68 s). Episode MMPE: PC-NODE 3.17 m, MLP 4.32 m.
2. **SELECTED by traffic, not by result: the episode with the most queued vehicle-steps** (gap < 10 m inside the
   section; episode 13, 78 s). Here the MLP wins: 3.03 m vs PC-NODE 3.65 m.
3. **TYPICAL: the median episode by PC-NODE error** (episode 10, 76 s). PC-NODE 2.97 m, MLP 3.70 m.

**Honesty note for the voice-over:**
* Scene 1 is random; scenes 2 and 3 follow fixed rules; in scene 2 the baseline wins. The table is the evidence.
* What reproduces: trajectories from timestamps alone (2.99 m, at the 2.93 m floor); admissibility by
  construction (12/12 runs); the unconstrained net is inadmissible in world A (0/3) and degrades more with sparse
  data; the learned regime change helps a little (−0.12 m, −0.32 m with 6 episodes).
* What does not: the 2.51 m second-order result (mine: 10.0-10.7 m; first-order models cannot follow ~1 s driver
  lag in hard stop-and-go, even with the true relation); the jam end of the relation (9.4 m vs 7 m, the data never
  get that dense). The MLP's violations are small and off-data; its real cost is a too-high free-flow speed.
* Synthetic one-lane road, perfect camera matching, Euler steps, 3 seeds, CPU training.

**Run it yourself:** `python simulate.py --out assets/pcnode_simulation.gif --mp4 assets/pcnode_simulation.mp4`
(add `--show` to watch it live in an OpenCV window; `--world second` renders world B).
