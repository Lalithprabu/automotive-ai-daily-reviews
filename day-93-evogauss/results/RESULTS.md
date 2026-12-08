# Results (synthetic BEV world; test: 1,000 held-out scenes)

IoU / mIoU in %, accumulated over scenes, mean over 1 / 2 / 3 s. Mean over seeds (n in brackets).

| method | perception | mIoU | IoU | vehicle | pedestrian | structure | ego L2 1/2/3 s (m) | EPE@3s dyn / moving (m) | drift (m) | scatter % |
|---|---|---|---|---|---|---|---|---|---|---|
| Persistence of perceived Gaussians | fusion | **44.15** | 61.28 | 51.27 | 4.84 | 76.33 | 0.35/1.18/2.45 | 5.89 / 19.00 | 0.000 | 27.7 |
| Tracker + constant velocity (Gaussians) | fusion | **49.35** | 65.67 | 62.69 | 14.06 | 71.30 | 0.35/1.18/2.45 | 0.91 / 2.40 | 0.000 | 12.4 |
| Persistence of perceived Gaussians | camera | **21.24** | 30.12 | 34.33 | 2.54 | 26.84 | 0.35/1.18/2.45 | 5.85 / 12.97 | 0.000 | 27.3 |
| Tracker + constant velocity (Gaussians) | camera | **10.69** | 15.66 | 18.34 | 1.72 | 12.00 | 0.35/1.18/2.45 | 5.92 / 9.08 | 0.000 | 68.0 |
| Oracle: TRUE current occupancy, frozen | - | **56.33** | 77.77 | 63.88 | 5.11 | 100.00 | - | - | - | - |
| ConvGRU dense world model (1) | camera-LiDAR | **46.48** | 62.47 | 51.00 | 6.05 | 82.38 | 0.22/0.76/1.65 | - | - | - |
| ConvGRU, camera-only perception (1) | camera | **36.54** | 49.23 | 40.53 | 4.70 | 64.39 | 0.18/0.48/1.05 | - | - | - |
| w/o local consistency (2) | camera-LiDAR | **52.92** | 73.44 | 64.27 | 6.23 | 88.25 | 0.20/0.67/1.46 | 3.69 / 10.40 | 0.801 | 24.6 |
| EvoGauss-lite (camera-LiDAR init) (2) | camera-LiDAR | **53.95** | 74.53 | 64.65 | 5.95 | 91.23 | 0.19/0.66/1.44 | 3.47 / 10.26 | 0.233 | 22.8 |
| EvoGauss-lite, camera-only init (1) | camera | **25.86** | 36.69 | 47.12 | 3.29 | 27.17 | 0.24/0.79/1.68 | 3.42 / 7.27 | 0.210 | 22.1 |

Per run:

* cam_s0: mIoU 25.86, IoU 36.69, drift 0.210, EPE moving 7.27 (best epoch 5, val IoU 36.27, 101,333 params, CPU batch-1 20 ms)
* dense_cam_s0: mIoU 36.54, IoU 49.23 (best epoch 5, val IoU 48.92, 190,181 params, CPU batch-1 22 ms)
* dense_s0: mIoU 46.48, IoU 62.47 (best epoch 2, val IoU 62.26, 190,181 params, CPU batch-1 23 ms)
* full_s0: mIoU 54.59, IoU 75.96, drift 0.248, EPE moving 10.24 (best epoch 5, val IoU 75.32, 101,333 params, CPU batch-1 23 ms)
* full_s1: mIoU 53.30, IoU 73.11, drift 0.217, EPE moving 10.28 (best epoch 5, val IoU 72.49, 101,333 params, CPU batch-1 24 ms)
* nolc_s0: mIoU 52.49, IoU 73.21, drift 0.809, EPE moving 10.40 (best epoch 5, val IoU 72.78, 101,333 params, CPU batch-1 24 ms)
* nolc_s1: mIoU 53.34, IoU 73.68, drift 0.792, EPE moving 10.41 (best epoch 5, val IoU 73.04, 101,333 params, CPU batch-1 25 ms)

IoU per horizon (0.5 ... 3.0 s):

* persist_fusion: IoU 65.3 / 61.4 / 60.6 / 61.0 / 62.1 / 61.4; mIoU 53.5 / 45.2 / 43.9 / 43.8 / 44.1 / 43.4
* cv_fusion: IoU 73.7 / 70.3 / 67.4 / 64.9 / 63.1 / 61.8; mIoU 63.7 / 55.8 / 51.1 / 48.0 / 45.8 / 44.2
* oracle_fusion: IoU 83.3 / 78.1 / 77.1 / 77.5 / 78.7 / 77.7; mIoU 67.6 / 57.5 / 56.2 / 56.0 / 56.4 / 55.5
* dense_s0: IoU 66.9 / 62.8 / 61.8 / 62.2 / 63.3 / 62.5; mIoU 53.4 / 48.0 / 46.3 / 45.9 / 46.2 / 45.5
* nolc_s0: IoU 77.7 / 76.3 / 74.8 / 73.0 / 71.6 / 70.4; mIoU 62.1 / 55.7 / 53.6 / 52.1 / 50.8 / 49.7
* full_s0: IoU 79.0 / 78.1 / 77.4 / 76.2 / 74.9 / 73.5; mIoU 63.1 / 57.1 / 55.5 / 54.5 / 53.4 / 52.2
* cam_s0: IoU 38.0 / 37.5 / 37.2 / 36.7 / 36.3 / 35.9; mIoU 30.1 / 27.4 / 26.3 / 25.6 / 25.1 / 24.7
* dense_cam_s0: IoU 50.9 / 49.3 / 48.8 / 49.2 / 49.7 / 49.2; mIoU 39.9 / 37.7 / 36.6 / 36.2 / 36.2 / 35.8

*Paper (abstract):* EvoGauss 33.54 % mean mIoU and 57.38 % mean IoU over 1/2/3 s on Occ3D-nuScenes (camera mask), 9.21 FPS on one RTX 4090.

## Paired bootstrap (1,000 scene resamples, 95 % CI)

* miou: full_s0 - nolc_s0: +2.09 (+1.93..+2.24)
* iou: full_s0 - nolc_s0: +2.75 (+2.54..+2.92)
* miou: full_s1 - nolc_s1: -0.04 (-0.22..+0.15)
* iou: full_s1 - nolc_s1: -0.57 (-0.78..-0.36)
* miou: full_s0 - dense_s0: +8.11 (+7.87..+8.38)
* iou: full_s0 - dense_s0: +13.49 (+13.20..+13.80)
* miou: full_s0 - cam_s0: +28.73 (+28.46..+29.00)
* iou: full_s0 - cam_s0: +39.27 (+38.88..+39.67)
* miou: cam_s0 - dense_cam_s0: -10.68 (-10.93..-10.44)
* iou: cam_s0 - dense_cam_s0: -12.55 (-12.88..-12.22)
* miou: dense_s0 - dense_cam_s0: +9.93 (+9.71..+10.15)
* iou: dense_s0 - dense_cam_s0: +13.24 (+12.97..+13.51)
* miou: full_s0 - cv_fusion: +5.24 (+4.95..+5.55)
* iou: full_s0 - cv_fusion: +10.29 (+9.98..+10.59)
* miou: full_s1 - cv_fusion: +3.95 (+3.64..+4.28)
* iou: full_s1 - cv_fusion: +7.44 (+7.10..+7.75)
