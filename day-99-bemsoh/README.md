# Day 99 - BEM-SOH: battery state of health with evidential uncertainty (bidirectional Mamba)

A toy re-implementation of **"Accurate Battery Health Estimation with Uncertainty Awareness"** (Amira Bellali,
Mamadou Keita, Abdessamad AitElCadi, Mohamed Amine Boudia, Smail Niar, Hamza Ouarnoughi),
[arXiv 2612.17076](https://arxiv.org/abs/2612.17076), listed 10-11 Dec 2026. Rebuilt from the **abstract only**: the
full text and tables were not readable from here and no code was found. The data is a **synthetic LFP/graphite
fast-charge fleet** (not MIT-Stanford). Everything trains on 2 CPUs in about 40 minutes. See [SOURCING.md](SOURCING.md).

![simulation](assets/bemsoh_simulation.gif)

![architecture](assets/architecture.png)

![results](assets/results_tiles.png)

## What the paper claims (abstract)
* SOH estimation for EV lithium-ion batteries has three gaps: little validation on heterogeneous data, capturing both
  local patterns and long-term degradation, and no reliable uncertainty.
* **BEM-SOH:** multi-scale convolutions + a **bidirectional Mamba** encoder + **attention pooling** + an **evidential
  regression head** that gives aleatoric and epistemic uncertainty; **post-hoc isotonic calibration** of the intervals.
* MIT-Stanford dataset: **MAE 0.0917 %, R^2 0.9986**; calibration **narrows intervals by 77 % at PICP 0.9109**;
  **1.12 M parameters**, millisecond batched inference.

## Folder structure
```
day-99-bemsoh/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt / run_all.sh
├── bemsoh/
│   ├── cells.py      # synthetic LFP fleet: aging (SEI sqrt + LAM linear + plating knee), resistance growth,
│   │                 # graphite-step OCV, partial-charge windows [V, I, T, Ah] x 128, cell-wise heterogeneity
│   └── models.py     # PyTorch core: MultiScaleStem, SelectiveSSM (Mamba-style), BiMambaBlock, AttentionPool,
│                     # EvidentialHead (NIG), BEMSOH, LSTM/CNN baselines, NIG loss, IsotonicCalibrator
├── train.py          # --run data | --run model --variant V --seed N
├── evaluate.py       # all variants x 3 seeds -> results/summary.json, results/RESULTS.md
├── simulate.py       # OpenCV "AI in action": BMS SOH estimates + bands over a cell's life, 2 rule-picked cells
├── make_diagram.py   # assets/architecture.png, assets/results_tiles.png
├── tests/test_bemsoh.py       # 10 tests
├── results/          # summary.json, RESULTS.md, clip.json, logs/, ckpt/ (18 checkpoints)
└── assets/           # bemsoh_simulation.gif / .mp4, still_*.png, architecture.png, results_tiles.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~5 s) -> 18 models (2 queues, ~40 min) -> evaluation (~2.5 min) -> clip -> diagrams -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **Fleet:** 224 cells (1.1 Ah LFP/graphite class). Each has a fast-charge protocol (1.5-6C), an ambient temperature
  (25-35 degC) and its own manufacturing spread. Aging = SEI growth (sqrt n, faster when hot) + loss of active
  material (linear, faster at high C-rate) + a plating knee that starts once LAM passes a cell-specific threshold.
  Lifetimes (to 80 % SOH) 570-2,900 cycles. Resistance grows with fade (cell-specific slope) and with cold.
* **Measurement (model input):** every 6th cycle, a 0.5 Ah constant-current charge segment from a random start SOC
  (3-22 %) at a random 0.5-2C, 128 samples of [voltage, current, temperature, charged Ah] with 0.5-6 mV voltage noise.
  SOH is readable from the positions of two graphite staging steps along the Ah axis plus the ohmic offset. A low
  start SOC can push the second step past the end of the window: those windows are genuinely less informative.
* **Splits (by cell):** train 128 / val 24 (checkpoint choice) / calibration 24 (isotonic fit) / test 48. Plus a
  **shift** set of 24 cells at 8-15 degC and 6.5-8C protocols, never seen in training.
* **BEM-SOH (48 k params, not 1.12 M):** three parallel Conv1d (k = 3, 9, 27) -> stride-4 mix (128 -> 32 steps) ->
  2 bidirectional Mamba blocks (selective SSM, d = 36, expand 2, state 4, pure PyTorch scan) -> attention pooling ->
  NIG head. Loss: NIG NLL + 0.01 * |y - gamma| * (2 nu + alpha). Predictive Student-t with 2 alpha d.o.f.
* **Calibration:** isotonic regression of the PIT values on the 24 calibration cells (Kuleshov et al. 2018);
  nominal 90 % central intervals read off the recalibrated CDF.
* **Variants (3 seeds each):** LSTM (MSE, the "old way"), multi-scale CNN (MSE), BEM encoder + MSE head, BEM encoder +
  Gaussian NLL head, uni-directional Mamba + evidential, and the full BEM-SOH. 10 epochs x 16k windows, AdamW,
  one-cycle LR 2e-3.

## Results (mean over 3 seeds; full tables in [results/RESULTS.md](results/RESULTS.md))

| variant | params | test MAE (SOH %) | per seed | R^2 | 90 % PICP raw / calibrated | band width raw / calibrated | shift MAE |
|---|---|---|---|---|---|---|---|
| LSTM (MSE) | 55 k | 1.599 | 1.719 / 1.474 / 1.605 | 0.827 | - | - | **1.956** |
| Multi-scale CNN (MSE) | 28 k | 1.244 | 1.300 / 1.239 / 1.193 | 0.897 | - | - | 6.115 |
| BEM encoder + MSE head | 48 k | **1.123** | 1.109 / 1.124 / 1.137 | 0.917 | - | - | 4.727 |
| BEM encoder + Gaussian head | 48 k | 1.127 | 1.103 / 1.151 / 1.126 | 0.916 | 0.860 / 0.863 | 4.21 / 4.27 | 4.321 |
| Uni-directional Mamba + evidential | 29 k | 1.168 | 1.165 / 1.176 / 1.161 | 0.909 | 0.864 / 0.868 | 4.40 / 4.46 | 5.740 |
| **BEM-SOH (bi-Mamba + evidential)** | 48 k | 1.157 | 1.149 / 1.156 / 1.167 | 0.911 | 0.868 / 0.865 | 4.42 / 4.41 | 6.980 |

* **Accuracy:** BEM-SOH beats the LSTM by 28 % (1.16 vs 1.60 % MAE; P95 error 2.95 vs 4.11 points) and the CNN by
  7 %. The evidential head costs a little (MSE head 1.12 %). Bidirectional vs uni-directional: 1.157 vs 1.168, within
  seed spread.
* **What the uncertainty learned:** aleatoric std tracks the **start SOC** (Spearman -0.64: low start SOC = the second
  step falls outside the window) and **not the sensor noise** (0.02; the error barely depends on noise either:
  1.11 / 1.16 / 1.20 % by noise tercile). Std vs |error| Spearman 0.20; the more confident half of windows has MAE
  0.99 % vs 1.32 % for the other half.
* **Calibration:** a no-op here. Raw 90 % bands covered 86.8 % at 4.42 points; isotonic left 86.5 % at 4.41. The
  paper's 77 % narrowing implies raw bands that were far too wide; mine (and the Gaussian head's) were not.
  The 24 calibration cells did not bring test coverage up to 90 % either (cell-level error correlation).
* **Shift (cold + 6.5-8C):** BEM-SOH MAE 6.98 %, calibrated coverage 44 % at 12.2 points wide. Epistemic std rose
  3.2x (median 0.94 -> 3.00) and ranks errors better there (Spearman 0.52), but the band did not grow enough. Every
  convolutional / SSM variant collapsed (4.3-7.0 %); the **LSTM held 1.96 %**.
* **Latency (1 CPU thread):** BEM-SOH 2.1 ms for one window, 553 ms for a batch of 1,024 (0.54 ms per window).
  LSTM 0.12 ms per window batched, CNN 0.06 ms. Timings moved by ~20 % between runs on this shared VM.
* **Clip** (rules fixed before rendering): median-error test cell 178 (3.0C, 27 degC): BEM-SOH 1.01 % vs LSTM 1.84 %,
  calibrated band covers 93 %; shift cell 0 (7.4C, 8 degC): BEM-SOH 11.5 % vs LSTM 3.1 %, band 13.8 points wide but
  covers only 14 %.

| Claim (abstract) | This toy |
|---|---|
| Multi-scale conv + bi-Mamba + attention gives accurate SOH | **Yes vs LSTM / CNN** (-28 % / -7 % MAE). Bidirectionality itself: no measurable gain |
| Evidential head gives aleatoric + epistemic uncertainty | **Partly:** aleatoric found the uninformative windows; epistemic rose 3.2x under shift but not enough to cover |
| Isotonic calibration narrows intervals 77 % at PICP 0.91 | **Not reproduced:** raw bands were not too wide; calibration changed width by 0 % |
| MAE 0.0917 %, R^2 0.9986 | **Not comparable** (synthetic data, partial windows). Abstract does not state the split; worth checking cell-wise |

### Reading it honestly
* **Evidential uncertainty is only as good as the training distribution.** In distribution it is roughly calibrated
  out of the box; under shift the network is confidently wrong. A plain LSTM generalised far better to cold, fast
  cells here, probably because its last hidden state leans on the voltage level and ohmic jump rather than learned
  step-shape filters; I did not test that further.
* **Calibration cannot fix shift.** Isotonic recalibration is fitted on in-distribution cells and maps levels
  monotonically; it moved shift coverage from 45 % to 44 %.
* **The aleatoric/epistemic split is blurry:** both stds move together (median 0.91 / 0.94 in test), a known weakness
  of NIG heads where epistemic = aleatoric / nu.
* **Toy limits:** synthetic cells with hand-made degradation physics, one window type, 48 k parameters, 10 epochs,
  abstract-only rebuild. The input format of the paper (per-cycle features vs raw within-cycle signals) is unknown.

## Core module (`bemsoh/models.py`)
See [bemsoh/models.py](bemsoh/models.py): every tensor shape is commented through the forward pass.
