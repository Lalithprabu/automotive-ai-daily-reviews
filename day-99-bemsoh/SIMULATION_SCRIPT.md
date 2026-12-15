# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 99 - BEM-SOH: battery state of health WITH an honest error bar. Multi-scale conv ->
bidirectional Mamba -> attention pooling -> evidential head -> isotonic calibration." Grey line: "input: one partial
charge window (V, I, T, Ah). Cyan = BEM-SOH with its calibrated 90 % band. Orange = LSTM, no band." Orange line:
"2 cells picked by fixed rules before rendering: median-error test cell, and shift-set cell 0". Footer: "SYNTHETIC
LFP fleet - toy re-implementation of arXiv 2612.17076 from its abstract, not the authors' model or data".

**Layout (16:9, dark UI, 1280 x 720, 10 fps, ~24 s):** top-left INPUT panel (880 x 230), bottom-left SOH panel
(880 x 340), right telemetry column (365 px) with three graphs and a numbers block; a legend line at the bottom.
Each frame is ONE new measurement as the cell ages (every 6th cycle, ~90 frames per cell).

* **INPUT (what the model sees):** the current partial CC charge window: white = cell voltage vs charged Ah
  (0-0.5 Ah, 3.05-3.45 V); yellow = smoothed dV/dAh drawn low in the panel, whose two bumps are the graphite staging
  steps (they slide left as capacity fades). Header: start SOC, C-rate of the segment, sensor noise (mV), temperature
  rise. Under the axis, a 32-cell heat strip = BEM-SOH's attention over its encoder steps (bright = looked at).
* **GROUND TRUTH:** white line in the SOH panel = the cell's true SOH up to the current cycle; red line = end of life
  (80 %).
* **MODEL PREDICTION:** cyan dots = BEM-SOH estimates; filled cyan = CALIBRATED 90 % band; thin dashed dark-cyan =
  RAW evidential band; orange dots = LSTM (point estimate only). The newest estimate is circled; a readout prints
  truth, BEM-SOH [interval] and LSTM, plus "inside band" (green) or "OUTSIDE band" (red).

**Cells (rules fixed before rendering):**
1. **In-distribution test cell** = the median-error cell (BEM-SOH seed 0) of the 48 test cells: cell 178, 3.0C fast
   charge, 27 degC, end of life at cycle 1,213. BEM-SOH MAE 1.01 % vs LSTM 1.84 %; calibrated band covers 93 % of
   its windows at 4.3 SOH points wide. Watch the band widen on windows with a low start SOC (the second graphite
   step falls outside the window).
2. **Shift cell** = shift-set cell 0: 7.4C fast charge at 8 degC (colder and faster than any training cell), end of
   life at cycle 601. BEM-SOH is badly wrong (MAE 11.5 %) and its band widens to ~13.8 points but covers only 14 % of
   windows; the LSTM stays at 3.1 %. Linger here: "the error bar grew, but not enough".

* **Telemetry 1:** |error| over the life, cyan BEM-SOH vs orange LSTM (axis rescales per cell).
* **Telemetry 2:** BEM-SOH std: yellow aleatoric, magenta epistemic (both jump ~3x on the shift cell).
* **Telemetry 3:** running 90 % coverage: dashed raw band vs cyan calibrated band, grey dashed line at the nominal
  0.9.
* **Numbers block (held-out, 48 test cells, 3 seeds):** MAE BEM-SOH 1.16 % vs LSTM 1.60 %; 90 % band raw 87 % cover,
  4.42 wide; calibrated 86 % cover, 4.41 wide; shift cells MAE 6.98 %, calibrated cover 44 %.

**Optional inset for a rendering engine (not in my clip):** a reliability diagram (nominal vs observed coverage at
50-95 %) for raw and calibrated bands, test vs shift, to show that calibration is a no-op in distribution and cannot
rescue the shifted cells.

**Honesty note for the voice-over:**
* Both cells were chosen by rule, not by outcome. The shift cell is index 0 of its set and happens to be one of the
  worse ones (set mean MAE 6.98 %).
* The paper's 77 % interval narrowing did not reproduce: my raw evidential bands were not too wide to begin with.
* All numbers are from my synthetic toy, not the MIT-Stanford data.

**Run it yourself:** `python simulate.py --out assets/bemsoh_simulation.gif --mp4 assets/bemsoh_simulation.mp4`
(add `--show` for an OpenCV window).
