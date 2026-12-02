# Simulation Script / Prompt (for an image/video AI or rendering engine)

**Title card (1.5 s):** "Day 89 - ECM-iTGRU: forecasting battery temperature 10 / 100 / 300 s ahead. Physics states
(ECM + EKF) -> iTransformer + GRU -> online LoRA on an aged cell it never saw. SYNTHETIC demo."

**Layout (16:9, dark UI, 1280x720):** each frame is one forecast origin (20 s of cell time between frames, played
at 10 fps, so 200x real time). The cell on the left, the temperature forecast top right, the current strip under
it, the running error and the results table at the bottom.

**Left: "the cell (aged, never seen in training)":**
* A cylindrical cell, its body filled with an inferno colour map of the MEASURED surface temperature (5-50 °C),
  a positive terminal on top, "ambient 28.9 C" above it.
* Inside, a circle coloured by the TRUE core temperature, with a green outline and the label "core: truth,
  hidden". The core runs 1-3 °C hotter than the surface under load. No model sees it.
* Beside it, a live readout: "I +4.36 A discharge" (cyan) and "2nd-order ECM + hysteresis, EKF estimates": SOC
  0.164 (green "true 0.226" next to it: the EKF uses nominal capacity, the cell has faded), V1, V2, hysteresis h,
  estimated heat q in W, each with a thin blue bar.
* Under it, a caption: the EKF and the grey physics model use NOMINAL parameters; the cell is aged; the LoRA
  adapters learn the difference from temperatures already measured.

**Top right: "surface temperature (degC): past 600 s | forecast 300 s":**
* x axis −600 to +300 s, a vertical "now" line, and a slightly lighter background over the forecast half.
* **INPUT:** the measured surface temperature, white, thick, up to "now".
* **GROUND TRUTH:** the true future surface temperature, green dashed, labelled "revealed later".
* **PREDICTIONS**, all starting at the last measured point:
  * blue: ECM-iTGRU + online LoRA, with diamond markers at +10, +100 and +300 s and live tags
    ("+10s err +0.01", "+100s err +0.16", "+300s err +0.47").
  * red: the same iTransformer + GRU on raw signals only, no adaptation.
  * grey: physics only, the nominal ECM + two-node thermal model rolled forward with the known load. On this aged
    cell it under-predicts the heating, because nominal resistance is too low.
* When the load drops, all three bend down. Blue and red follow green; grey falls early and too far.

**Middle right: "current (A): measured | known load plan":** yellow measured current to "now", then the planned
current for the next 300 s as a dimmer dashed line (the forecasters are given this plan). Terminal voltage in
purple, with the live value at the top right.

**Bottom left: "running RMSE of the 300 s forecast, truth revealed (degC)":** a curve per model, updated only for
origins whose 300 s truth has been revealed: blue, red, grey, with the final values printed below. Inside the
panel, in blue: "LoRA updates on observed temps: 26 |dW| 1.04 (rank 4, base frozen)", counting up once per minute.

**Bottom right: held-out table (10 aged test cells x 2 one-hour profiles, 3 seeds), RMSE vs true surface temp:**

| model | 10 s | 100 s | 300 s |
|---|---|---|---|
| persistence | 0.074 | 0.641 | 1.571 |
| physics only (nominal) | 0.025 | 0.225 | 0.525 |
| iTr+GRU raw, offline | 0.017 | 0.113 | 0.315 |
| ECM-iTGRU offline | 0.020 | 0.132 | 0.338 |
| ECM-iTGRU + LoRA | 0.017 | 0.100 | 0.285 |

Under it, in grey: "paper (real cells): LCO 0.049 / 0.170 / 0.587, NMC 0.0065 / 0.104 / 0.256".

**Footer, always:** "SYNTHETIC cells, loads and sensors; my re-implementation from the abstract of arXiv
2611.41213 - not the authors' model or data".

**Scenes (LCO-like cells, seed-0 models; selection rules fixed before rendering):**
1. **RANDOM aged test cell, first hour** (rng seed 89 -> cell 8, profile 16). The adapters start at zero, so the
   first minutes show the offline model. 300 s RMSE over the hour: LoRA 0.39 °C, raw net 0.57, physics 0.89.
2. **SELECTED by data, not by result: the largest temperature swing in the test set**, excluding scene 1's
   profile (cell 8 again, its second hour, profile 17; the adapters carry over from scene 1). Here the raw-signal
   net wins: 0.31 vs 0.34 °C (physics 0.90).

**Honesty note for the voice-over:**
* Scene 1 is random, scene 2 follows a fixed data rule, and in scene 2 the baseline wins. The table is the evidence.
* What reproduces: physics-state features help (−23% at 300 s on healthy cells, both chemistries); online LoRA
  on 2.7% of the weights helps on aged cells (NMC 0.41 → 0.29 °C; LCO 0.34 → 0.29, CI touches zero at 300 s).
* What does not: on aged cells the ECM/EKF features hurt the offline model, and raw signals + LoRA beat the full
  method on NMC (0.24 vs 0.29 °C). The iTransformer + GRU fusion did not beat a GRU alone. The forecasts rely on
  a known 5-minute load plan (without it: 0.9-1.2 °C at 300 s). On healthy NMC cells pure physics won at 300 s.
* Synthetic cells, loads and sensors; abstract only; my design choices throughout.

**Run it yourself:** `python simulate.py --out assets/ecm_itgru_simulation.gif --mp4 assets/ecm_itgru_simulation.mp4`
(add `--show` to watch it live in an OpenCV window; `--chem nmc` for the NMC-like cells).
