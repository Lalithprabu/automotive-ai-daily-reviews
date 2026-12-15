# Results (toy PaDO, synthetic 4-camera street scenes)

Test: 1,000 held-out scenes (348 with a tight parked pair, 547 with a pedestrian group). Metrics on camera-
visible voxels, x100. PQ_th = mean PQ over car + pedestrian; PQ = mean over all 6 classes; mAP = BEV centre-
distance AP at 0.5 / 1 / 2 m. Fused = predicted segments holding >= 25 % of two or more real objects, per
100 real objects. Agreement = predicted thing voxels inside a kept predicted box of the same class.

| variant | seeds | params | PQ_th | per seed | PQ car | PQ ped | SQ_th | RQ_th | PQ (all) | mIoU | mAP | fused /100 | agreement | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Bottom-up: occupancy + centre heatmap + offsets (Panoptic-FlashOcc style) | 2 | 405 k | 36.8 | 36.7 / 37.0 | 63.1 | 10.6 | 80.6 | 46.6 | 50.4 | 61.9 | 61.6 | 3.52 | - | 24 |
| Separate decoding, late fusion (queries read O, O never reads D) | 2 | 567 k | 35.5 | 34.8 / 36.1 | 59.4 | 11.5 | 81.5 | 44.1 | 48.4 | 60.1 | 70.5 | 2.56 | 65.6 | 37 |
| PaDO heads + alignment, no query interaction, no tokens | 1 | 610 k | 35.3 | 35.3 | 56.6 | 14.0 | 79.7 | 45.4 | 45.4 | 58.8 | 69.2 | 2.99 | 76.9 | 29 |
| PaDO without interaction tokens | 1 | 711 k | 33.3 | 33.3 | 53.3 | 13.3 | 78.4 | 43.9 | 43.8 | 57.9 | 69.6 | 2.80 | 75.2 | 32 |
| PaDO without the alignment loss | 1 | 790 k | 25.1 | 25.1 | 42.1 | 8.1 | 72.8 | 36.1 | 45.3 | 59.5 | 68.9 | 5.72 | 57.3 | 49 |
| PaDO (joint queries + interaction tokens + alignment loss) | 2 | 790 k | 38.0 | 37.6 / 38.4 | 58.6 | 17.5 | 81.5 | 48.0 | 49.3 | 60.7 | 70.7 | 2.58 | 78.0 | 59 |

## Slices (PQ_th x100)

| variant | all | tight parked pair | pedestrian group | fused /100 (tight) |
|---|---|---|---|---|
| Bottom-up: occupancy + centre heatmap + offsets (Panoptic-FlashOcc style) | 36.8 | 35.9 | 36.9 | 3.61 |
| Separate decoding, late fusion (queries read O, O never reads D) | 35.5 | 34.5 | 35.5 | 2.53 |
| PaDO heads + alignment, no query interaction, no tokens | 35.3 | 34.8 | 34.4 | 3.20 |
| PaDO without interaction tokens | 33.3 | 32.5 | 32.8 | 3.06 |
| PaDO without the alignment loss | 25.1 | 24.4 | 25.3 | 5.50 |
| PaDO (joint queries + interaction tokens + alignment loss) | 38.0 | 37.6 | 37.6 | 3.11 |

## Per-class IoU (x100)

| variant | road | sidewalk | building | vegetation | car | pedestrian |
|---|---|---|---|---|---|---|
| Bottom-up: occupancy + centre heatmap + offsets (Panoptic-FlashOcc style) | 98.3 | 97.4 | 50.9 | 29.2 | 69.3 | 26.0 |
| Separate decoding, late fusion (queries read O, O never reads D) | 97.9 | 96.7 | 48.0 | 28.6 | 62.8 | 26.4 |
| PaDO heads + alignment, no query interaction, no tokens | 97.2 | 95.6 | 42.2 | 28.6 | 68.0 | 21.1 |
| PaDO without interaction tokens | 96.9 | 95.1 | 39.1 | 29.6 | 65.7 | 20.7 |
| PaDO without the alignment loss | 97.8 | 96.5 | 48.5 | 32.8 | 56.2 | 25.2 |
| PaDO (joint queries + interaction tokens + alignment loss) | 98.0 | 96.8 | 47.8 | 31.8 | 69.0 | 20.9 |
