# Results (synthetic 4D occupancy world; test: 1500 held-out scenes)

Mean over seeds (n in brackets). IoU in %, accumulated over all scenes. avg IoUf = mean of 0.5/1.0/1.5/2.0 s.

## Occupancy forecasting

| method | GMO IoUc | GMO IoUf (2 s) | GMO avg IoUf | GSO IoUc | GSO IoUf | mean IoUc | mean IoUf | flow EPE |
|---|---|---|---|---|---|---|---|---|
| Persistence (observed) (1) | 11.32 | 7.36 | **8.28** | 3.34 | 3.34 | 7.33 | 5.35 | 0.000 |
| Persistence (oracle current GT) (1) | 100.00 | 53.02 | **60.24** | 100.00 | 100.00 | 100.00 | 76.51 | 0.000 |
| OCFNet-lite (no LLM) (1) | 72.74 | 49.48 | **56.92** | 74.68 | 74.66 | 73.71 | 62.07 | 0.434 |
| UniCORN-lite (full) (2) | 66.91 | 45.69 | **51.94** | 71.73 | 71.75 | 69.32 | 58.72 | 0.568 |
| UniCORN-lite, QA loss x0.25 (1) | 70.13 | 48.08 | **55.11** | 73.50 | 73.54 | 71.82 | 60.81 | 0.468 |
| Current frame only (no 4D) (1) | 60.84 | 40.69 | **46.31** | 65.24 | 65.24 | 63.04 | 52.97 | 0.702 |
| w/o Interaction (2) | 68.12 | 46.69 | **53.24** | 72.42 | 72.46 | 70.27 | 59.57 | 0.518 |
| Occ.-only (2) | 72.27 | 49.52 | **56.83** | 75.09 | 75.05 | 73.68 | 62.28 | 0.425 |

GMO IoU per horizon (0 / 0.5 / 1.0 / 1.5 / 2.0 s):

* Persistence (observed): 11.3 / 9.7 / 8.4 / 7.7 / 7.4
* Persistence (oracle current GT): 100.0 / 72.4 / 60.1 / 55.4 / 53.0
* OCFNet-lite (no LLM): 72.7 / 65.5 / 59.2 / 53.5 / 49.5
* UniCORN-lite (full): 66.9 / 60.2 / 53.4 / 48.5 / 45.7
* UniCORN-lite, QA loss x0.25: 70.1 / 63.3 / 57.2 / 51.8 / 48.1
* Current frame only (no 4D): 60.8 / 53.8 / 47.5 / 43.3 / 40.7
* w/o Interaction: 68.1 / 61.2 / 55.0 / 50.0 / 46.7
* Occ.-only: 72.3 / 65.3 / 59.0 / 53.5 / 49.5

*Paper (project page), inflated GMO, IoUc / IoUf / avg IoUf:* OpenOccupancy-C 12.17 / 11.45 / 11.74; PowerBEV-3D 23.08 / 21.25 / 21.86; BEVDet4D 31.60 / 27.87 / 26.87; OCFNet 31.30 / 26.82 / 27.98; Drive-OccWorld* 29.40 / 28.60 / 28.70; UniCORN 34.33 / 26.94 / 29.21

## Future-oriented QA (toy DriveReason-4D)

| method | TE | SE | TC | All | Behavior |
|---|---|---|---|---|---|
| Majority answer per type (blind) (1) | 50.47 | 54.65 | 64.88 | **56.66** | 53.61 |
| UniCORN-lite (full) (2) | 78.10 | 82.21 | 76.09 | **78.80** | 76.50 |
| UniCORN-lite, QA loss x0.25 (1) | 78.33 | 84.21 | 76.92 | **79.82** | 79.59 |
| Current frame only (no 4D) (1) | 78.27 | 83.28 | 73.71 | **78.42** | 76.53 |
| w/o Interaction (2) | 77.67 | 82.91 | 74.11 | **78.23** | 77.21 |
| QA-only (2) | 78.33 | 81.17 | 73.14 | **77.55** | 73.10 |

Questions per type: TE 1500, SE 1495, TC 1495, BEH 1470

*Paper (DriveReason-4D), TE / SE / TC / All / Behavior:* Qwen2.5-VL-7B 30.81/37.74/29.64/33.68/52.12; Qwen2.5-VL-32B 65.13/53.41/55.00/58.40/53.54; DriveLM (7B) 59.42/18.08/61.07/41.49/25.98; UniCORN (7B) 71.06/64.39/64.86/67.16/64.25

## Ablation in the paper's format

| configuration | avg future GMO IoU | QA All | Behavior |
|---|---|---|---|
| Occ.-only | 56.83 *(paper 28.9)* | - *(paper -)* | - *(paper -)* |
| QA-only | - *(paper -)* | 77.55 *(paper 58.74)* | 73.10 *(paper 60.87)* |
| w/o Interaction | 53.24 *(paper 28.72)* | 78.23 *(paper 57.56)* | 77.21 *(paper 53.21)* |
| Full model | 51.94 *(paper 29.21)* | 78.80 *(paper 67.16)* | 76.50 *(paper 64.25)* |
| w/o CoT | not reproduced (no language rationales in the toy) | | |

## Paired bootstrap (same-seed model pairs, 1000 resamples of scenes, 95 % CI)

* avg future GMO IoU: full - Occ.-only (seed 0): -4.96 (-5.20..-4.72)
* avg future GMO IoU: full - w/o Interaction (seed 0): -0.71 (-0.87..-0.55)
* avg future GMO IoU: full - OCFNet-lite (no LLM) (seed 0): -4.79 (-5.02..-4.55)
* avg future GMO IoU: full - Current frame only (no 4D) (seed 0): +5.82 (+5.52..+6.12)
* QA All: full - QA-only (seed 0): +2.00 (+1.14..+2.96)
* QA BEH: full - QA-only (seed 0): +2.31 (+0.75..+3.74)
* QA All: full - w/o Interaction (seed 0): +2.12 (+1.18..+3.10)
* QA BEH: full - w/o Interaction (seed 0): -0.54 (-2.18..+1.08)
* QA All: full - Current frame only (no 4D) (seed 0): +0.67 (-0.20..+1.51)
* QA BEH: full - Current frame only (no 4D) (seed 0): -0.27 (-1.83..+1.16)
* avg future GMO IoU: full - Occ.-only (seed 1): -4.82 (-5.05..-4.59)
* avg future GMO IoU: full - w/o Interaction (seed 1): -1.91 (-2.08..-1.74)
* QA All: full - QA-only (seed 1): +0.49 (-0.45..+1.33)
* QA BEH: full - QA-only (seed 1): +4.49 (+2.91..+6.15)
* QA All: full - w/o Interaction (seed 1): -0.98 (-1.82..-0.18)
* QA BEH: full - w/o Interaction (seed 1): -0.88 (-2.31..+0.48)

## What the semantic-guided interaction selects

Fraction of the k = 36 selected BEV tokens that overlap the zone named in the question, vs the zone's share of all 144 tokens:

* UniCORN-lite (full): selected 10.5 % vs chance 8.4 %; selected 8.0 % vs chance 8.4 %
* Current frame only (no 4D): selected 10.2 % vs chance 8.4 %
* QA-only: selected 9.0 % vs chance 8.4 %; selected 10.4 % vs chance 8.4 %

Full model (seed 0) avg future GMO IoU by scene type: intersection 44.62, straight road 65.34

## Parameters

| checkpoint | parameters |
|---|---|
| base_s0 | 312,258 |
| full_s0 | 312,258 |
| full_s1 | 312,258 |
| fullqa025_s0 | 312,258 |
| nohist_s0 | 312,258 |
| nointer_s0 | 290,946 |
| nointer_s1 | 290,946 |
| occonly_s0 | 312,258 |
| occonly_s1 | 312,258 |
| qaonly_s0 | 312,258 |
| qaonly_s1 | 312,258 |
