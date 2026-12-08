# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 94 - Look or Wait: let the planner's own SAMPLING DISPERSION decide when to switch on
more cameras. Front camera only -> 16 trajectory samples -> split-half dispersion > threshold? LOOK (tele + side
cameras) : act. SYNTHETIC demo."

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~18.6 s):** a tall bird's-eye panel on the left (90 m wide x 150 m deep,
ego near the bottom as a white car heading up), two tall "plan" panels in the middle (24 m x 53 m, same scale), a
status banner, two live telemetry graphs and a numbers block on the right.

**Scene (one continuous 16 s drive):** a straight two-lane road (ego lane + a same-direction left lane, plus an
oncoming lane). The ego cruises at ~11 m/s.
* **0-6 s, blocked lane change:** the route asks for a LEFT lane change, but a platoon of three cars is overtaking in
  the left lane from behind at 16 m/s. They are behind and beside the ego, outside the front camera.
* **4-11 s, junction:** a cross road 95 m ahead; two cars approach from the RIGHT at 12 m/s, outside the front
  camera's 35 deg until late. The expert slows and holds at the stop line, then goes.
* **11-16 s, far obstacle:** a stopped car in the ego lane, first beyond the front camera's 45 m (tele range only),
  then inside it.

* **Left panel - INPUT / SENSORS:** the front camera's footprint always drawn as an orange wedge (+-35 deg, 45 m).
  The tele wedge (+-12 deg, 120 m) and the two side-camera sectors (30-170 deg, 40 m) appear in green only on frames
  where the gate fires, otherwise as dashed grey outlines. TRUE agents are thin white outlines; agents the front
  camera detects are filled orange; agents the extra cameras add (only when ON) are filled green. A thin white line
  from the ego is the expert's true 3 s plan.
* **Middle-left panel - FRONT ONLY (PREDICTION):** 16 sampled 3 s ego trajectories from the front camera alone. Half A
  (8 samples, cyan) is used ONLY to measure dispersion; half B (8 samples, magenta) supplies the executed plan, its
  medoid, drawn thick. **Ground truth:** the expert's true plan as a white line with 6 rings (0.5 s ... 3.0 s).
  During the lane-change phase the magenta samples split into "stay" and "merge left"; at the junction they split
  into "stop" and "go".
* **Middle-right panel - AFTER LOOK:** the same planner with front + tele + both side cameras, 16 samples (dim green),
  the executed medoid in thick green, the same white ground truth. Its border lights up green only when the gate
  fired; otherwise it is labelled "not needed: cameras stay off". Where the front-only fan was wide, this fan is
  tight and sits on the white rings.
* **Right, banner:** "LOOK: cameras ON" (green) or "front only: confident, act" (grey).
* **Right, telemetry 1:** "split-half dispersion (m), front only", a cyan line scrolling over 16 s, a red horizontal
  threshold at 1.08 m (calibrated on validation for a 30 % camera-on rate), green shading on every frame where the
  cameras were on.
* **Right, telemetry 2:** "plan error ADE (m)": magenta = front only, green = gated (front-only plan unless the gate
  fired). Clip averages: 1.99 m front only vs 1.39 m gated, cameras on 28 % of frames (50 % during the lane-change
  phase, 42 % at the junction, 0 % near the far stopped car).
* **Right, numbers (held-out, 4,000 scenes, autoregressive planner, 2 seeds):** rho(dispersion, error) +0.43 vs own
  token entropy +0.39; camera gain by dispersion quartile +0.06 / +0.10 / +0.25 / +1.19 m; 29 % camera-on captures
  78 % of the all-camera benefit; deferral closes 64 % of the oracle risk-coverage gap; 3 s gap closed by tele 10 %,
  by sides 80 %.
* **Footer, always:** "SYNTHETIC world + 0.43 M-parameter planner: a toy of arXiv 2612.04672, not the authors' model
  or data".

**Optional inset for a rendering engine (not in my clip):** split the 16 samples visibly into two decks of 8 cards
(A and B). Deck A fans out, and a ruler measures its spread; deck B collapses to one highlighted card (the medoid)
that the car drives. When deck A's spread passes the red line, two side cameras and a tele camera "power up" on the
car with a short delay bar labelled "boot + sync latency (not modelled)".

**Honesty note for the voice-over:**
* One 16 s drive is an anecdote; the held-out tables are the evidence.
* What reproduces: dispersion predicts plan error (rho 0.43 / 0.55 for the two planners vs the paper's 0.33); the
  camera gain concentrates in the top dispersion quartile; gating 29 % of frames captures 78 % of the benefit (paper:
  43 % at 30 %); dispersion beats the diffusion planner's mode-based uncertainty (+0.14 rho).
* What does not: the camera dose-response is reversed (tele closes 10-16 % of the 3 s gap here vs 86 % in the paper;
  side cameras 80 %+ vs 34 %), because my world's hidden hazards are mostly lateral. Against the autoregressive
  planner's own token entropy the margin is small (+0.04 rho). The gate flickers frame to frame. In the clip the far
  stopped car never triggers it.

**Run it yourself:** `python simulate.py --out assets/lookorwait_simulation.gif --mp4 assets/lookorwait_simulation.mp4`
(add `--show` to watch it in an OpenCV window).
