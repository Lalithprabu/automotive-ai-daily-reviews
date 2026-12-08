# Results (toy CS-WAM, synthetic longitudinal driving)

Target coverage 90 % (alpha = 0.1), ACI gamma = 0.005, alpha_t floored at 0.005 for the quantile, labels arrive 20 steps (2 s) late. 3 world-model seeds x 5 stream orders = 15 runs per cell; mean [min..max].

## Open-loop coverage of the 2 s lower bound on the in-lane gap

| stream | method | coverage | mean bound margin (m) | per-seed means |
|---|---|---|---|---|
| id | static | 0.906 [0.905..0.908] | 1.18 | 0.907 / 0.905 / 0.908 |
| id | aci | 0.900 [0.900..0.900] | 2.62 | 0.900 / 0.900 / 0.900 |
| ood | static | 0.606 [0.597..0.612] | 1.18 | 0.610 / 0.612 / 0.597 |
| ood | aci | 0.899 [0.898..0.900] | 9.40 | 0.899 / 0.899 / 0.899 |
| shift | static | 0.767 [0.751..0.784] | 1.18 | 0.769 / 0.769 / 0.762 |
| shift | aci | 0.899 [0.898..0.900] | 5.83 | 0.899 / 0.899 / 0.899 |

World-model gap MAE over 2 s: ID 0.49 m, OOD 1.24 m.

## Closed loop (32 cars x 25 consecutive 12 s episodes = 800 episodes per cell per seed)

| traffic | controller | collision | violation | min gap (m) | intervention (m/s^2) | hard-brake frac | mean speed (m/s) | online coverage |
|---|---|---|---|---|---|---|---|---|
| id | nominal | 2.7 % (2.0 / 3.0 / 3.1) | 15.5 % | 13.60 | 0.00 | 0.0 % | 15.89 | - |
| id | shield_raw | 0.7 % (0.4 / 0.5 / 1.2) | 11.4 % | 13.77 | 0.05 | 0.9 % | 15.86 | - |
| id | shield_static | 0.5 % (0.2 / 0.2 / 0.9) | 11.0 % | 13.85 | 0.08 | 1.3 % | 15.85 | 88.9 % |
| id | cs_wam | 0.4 % (0.2 / 0.1 / 0.8) | 9.8 % | 14.28 | 0.25 | 2.4 % | 15.59 | 89.9 % |
| id | cbf_aci | 0.6 % (0.5 / 0.5 / 0.8) | 10.2 % | 14.05 | 0.17 | 2.0 % | 15.70 | 89.9 % |
| ood | nominal | 36.7 % (35.4 / 37.4 / 37.4) | 60.4 % | 4.06 | 0.00 | 0.0 % | 13.76 | - |
| ood | shield_raw | 10.2 % (9.2 / 10.0 / 11.4) | 34.6 % | 5.94 | 0.42 | 8.6 % | 13.23 | - |
| ood | shield_static | 7.0 % (6.5 / 7.0 / 7.4) | 28.9 % | 6.41 | 0.57 | 10.2 % | 13.18 | 54.8 % |
| ood | cs_wam | 1.0 % (1.1 / 1.1 / 0.8) | 18.3 % | 9.53 | 1.60 | 17.5 % | 11.99 | 89.6 % |
| ood | cbf_aci | 1.1 % (1.5 / 1.1 / 0.8) | 20.2 % | 8.50 | 1.15 | 13.6 % | 12.50 | 89.6 % |

## Latency (one vehicle, one control step, 1 thread, 2,900 timed calls after 100 warm-up)

| | shield median (ms) | shield P99 (ms) | full step median (ms) | full step P99 (ms) |
|---|---|---|---|---|
| kkt | 0.0680 | 0.1461 | 2.849 | 5.022 |
| cbf | 0.4663 | 11.9548 | 3.286 | 14.898 |

P99 ratio CBF-QP / KKT: shield only 81.9x, full step 2.97x. World model: 59,201 parameters.

*Paper (abstract):* coverage 89.8-90.5 % vs 42.5-51.4 % static CP (Occ3D-nuScenes, OccStress-nuScenes, 5 seeds); 2,400 MetaDrive episodes: OOD collisions 49.0 % -> 0.0 %, violations 59.0 % -> 31.0 %; 1.59 ms median (618 Hz), P99 3.56x lower than CBF-QP.
