# Results (toy OOD-aware joint prediction and planning, closed loop)

4 scenario sets x 500 episodes (8 s of model control each), seeds [0, 1, 2]; mean over seeds. Success = no collision, no unnecessary stop (expert never stopped), progress >= 80 % of the expert's.

## Overall (mean of the 4 sets)

| variant | success | (per seed) | collision | unnecessary stop | too slow |
|---|---|---|---|---|---|
| real only, top-1 | 81.9 % | 82.3, 81.8, 81.5 | 18.1 % | 0.1 % | 0.0 % |
| real only + both filters | 82.3 % | 82.7, 83.3, 80.8 | 10.9 % | 5.8 % | 4.6 % |
| real + CF, top-1 | 84.1 % | 84.2, 83.0, 85.2 | 15.2 % | 0.2 % | 0.6 % |
| real + CF + contrastive filter | 84.1 % | 84.3, 82.8, 85.2 | 15.2 % | 0.2 % | 0.6 % |
| real + CF + reconstruction filter | 81.9 % | 85.5, 74.4, 85.9 | 13.3 % | 2.8 % | 3.8 % |
| real + CF + both filters (full) | 81.2 % | 84.9, 74.0, 84.8 | 13.2 % | 3.0 % | 4.5 % |

## Set `id` (expert: 0.0 % collisions, 0.0 % stops, cut-ins in 25 % of episodes)

| variant | success | collision | collision, cut-in episodes | unnecessary stop | too slow | replans on contingency | episodes with contingency | median progress / expert | min gap P5 (m) |
|---|---|---|---|---|---|---|---|---|---|
| real only, top-1 | 100.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 1.00 | 11.40 |
| real only + both filters | 99.8 % | 0.0 % | 0.0 % | 0.0 % | 0.2 % | 2.0 % | 14.4 % | 1.00 | 11.64 |
| real + CF, top-1 | 100.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 1.00 | 11.43 |
| real + CF + contrastive filter | 100.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 1.00 | 11.46 |
| real + CF + reconstruction filter | 99.9 % | 0.0 % | 0.0 % | 0.0 % | 0.1 % | 0.7 % | 5.1 % | 1.00 | 11.54 |
| real + CF + both filters (full) | 99.1 % | 0.0 % | 0.0 % | 0.1 % | 0.9 % | 1.0 % | 6.7 % | 1.00 | 11.54 |

## Set `adv` (expert: 0.0 % collisions, 0.0 % stops, cut-ins in 40 % of episodes)

| variant | success | collision | collision, cut-in episodes | unnecessary stop | too slow | replans on contingency | episodes with contingency | median progress / expert | min gap P5 (m) |
|---|---|---|---|---|---|---|---|---|---|
| real only, top-1 | 95.8 % | 4.2 % | 10.7 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 1.00 | 0.21 |
| real only + both filters | 84.3 % | 0.0 % | 0.0 % | 15.7 % | 9.6 % | 18.1 % | 40.6 % | 1.00 | 1.76 |
| real + CF, top-1 | 99.7 % | 0.0 % | 0.0 % | 0.0 % | 0.3 % | 0.0 % | 0.0 % | 1.00 | 1.80 |
| real + CF + contrastive filter | 99.7 % | 0.0 % | 0.0 % | 0.0 % | 0.3 % | 0.0 % | 0.0 % | 1.00 | 1.80 |
| real + CF + reconstruction filter | 92.1 % | 0.0 % | 0.0 % | 7.8 % | 5.4 % | 11.2 % | 40.5 % | 1.00 | 1.84 |
| real + CF + both filters (full) | 91.7 % | 0.0 % | 0.0 % | 8.2 % | 5.5 % | 11.3 % | 41.3 % | 1.00 | 1.84 |

## Set `ood_brake` (expert: 0.0 % collisions, 4.2 % stops, cut-ins in 25 % of episodes)

| variant | success | collision | collision, cut-in episodes | unnecessary stop | too slow | replans on contingency | episodes with contingency | median progress / expert | min gap P5 (m) |
|---|---|---|---|---|---|---|---|---|---|
| real only, top-1 | 31.7 % | 68.3 % | 49.2 % | 0.4 % | 0.0 % | 0.0 % | 0.0 % | 1.09 | -29.94 |
| real only + both filters | 52.2 % | 43.5 % | 10.8 % | 6.7 % | 1.5 % | 31.5 % | 95.0 % | 1.02 | -18.92 |
| real + CF, top-1 | 38.8 % | 60.9 % | 29.7 % | 0.7 % | 0.0 % | 0.0 % | 0.0 % | 1.07 | -30.20 |
| real + CF + contrastive filter | 38.7 % | 60.9 % | 30.3 % | 0.8 % | 0.0 % | 0.2 % | 2.4 % | 1.07 | -30.19 |
| real + CF + reconstruction filter | 44.5 % | 53.1 % | 10.6 % | 3.1 % | 0.6 % | 19.5 % | 79.2 % | 1.05 | -23.25 |
| real + CF + both filters (full) | 44.8 % | 52.8 % | 10.5 % | 3.2 % | 0.6 % | 19.8 % | 79.3 % | 1.05 | -23.22 |

## Set `ood_fast` (expert: 0.0 % collisions, 0.0 % stops, cut-ins in 34 % of episodes)

| variant | success | collision | collision, cut-in episodes | unnecessary stop | too slow | replans on contingency | episodes with contingency | median progress / expert | min gap P5 (m) |
|---|---|---|---|---|---|---|---|---|---|
| real only, top-1 | 100.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 1.00 | 18.77 |
| real only + both filters | 92.8 % | 0.0 % | 0.0 % | 0.9 % | 7.2 % | 9.9 % | 34.9 % | 0.99 | 20.12 |
| real + CF, top-1 | 98.1 % | 0.0 % | 0.0 % | 0.0 % | 1.9 % | 0.0 % | 0.0 % | 1.00 | 18.66 |
| real + CF + contrastive filter | 98.1 % | 0.0 % | 0.0 % | 0.0 % | 1.9 % | 0.0 % | 0.0 % | 1.00 | 18.96 |
| real + CF + reconstruction filter | 91.1 % | 0.0 % | 0.0 % | 0.3 % | 8.9 % | 8.6 % | 33.0 % | 0.98 | 19.62 |
| real + CF + both filters (full) | 89.1 % | 0.0 % | 0.0 % | 0.5 % | 10.9 % | 10.0 % | 42.5 % | 0.98 | 20.26 |

## Open-loop validation (mean over seeds, metres)

| family | windows | min joint ADE | top-1 joint ADE | top-1 ego ADE | top-1 first-accel error (m/s^2) |
|---|---|---|---|---|---|
| real | val_real | 0.111 | 0.191 | 0.127 | 0.074 |
| real | val_cf | 0.370 | 0.504 | 1.153 | 0.613 |
| aug | val_real | 0.103 | 0.192 | 0.142 | 0.079 |
| aug | val_cf | 0.104 | 0.257 | 0.410 | 0.097 |

Gated planner latency (predictor + both scorers, one scene, 1 CPU thread): 1.01 ms. Params: predictor 421,846, contrastive 233,856, anchor AE 35,720.
