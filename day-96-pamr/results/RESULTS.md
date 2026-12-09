# Results (toy PAMR, synthetic unprotected intersection)

Two frozen K = 6 base-predictor families (JOINT: one MLP emits 6 joint 2-agent modes, winner-take-all; MARGINAL: 6 modes per agent, joint = the 6 most likely pairs), 3 seeds each. PAMR setting chosen on VAL per seed by a pre-declared rule (max top-1 order accuracy with minADE <= +1 % and top-1 ADE <= +3 %). TEST: 1,600 episodes, 16,904 windows. Mean over seeds [min..max]; percentages for the diagnostics.

# Family: JOINT

## joint: All test windows (n = 16904)

| variant | minADE | minFDE | top1_ADE | coverage | collapse | bad_winner | top1_order_acc |
|---|---|---|---|---|---|---|---|
| base | 0.281 [0.279..0.282] | 0.625 [0.623..0.629] | 0.674 [0.663..0.693] | 100.0 % [100.0 %..100.0 %] | 15.5 % [15.1 %..16.0 %] | 6.2 % [6.1 %..6.3 %] | 93.8 % [93.6 %..93.8 %] |
| select_only | 0.281 | 0.625 | 0.674 | 100.0 % | 15.5 % | 6.2 % | 93.8 % |
| warp_only | 0.281 | 0.625 | 0.674 | 100.0 % | 15.5 % | 6.2 % | 93.8 % |
| pamr | 0.281 [0.279..0.282] | 0.625 [0.623..0.629] | 0.674 [0.663..0.693] | 100.0 % [100.0 %..100.0 %] | 15.5 % [15.1 %..16.0 %] | 6.2 % [6.1 %..6.3 %] | 93.8 % [93.6 %..93.8 %] |

## joint: Contested scenes (|free-flow arrival gap| < 1 s) (n = 8995)

| variant | minADE | minFDE | top1_ADE | coverage | collapse | bad_winner | top1_order_acc |
|---|---|---|---|---|---|---|---|
| base | 0.240 [0.235..0.249] | 0.502 [0.487..0.527] | 0.852 [0.841..0.874] | 100.0 % [99.9 %..100.0 %] | 11.8 % [11.1 %..12.3 %] | 10.9 % [10.8 %..11.1 %] | 89.1 % [88.8 %..89.2 %] |
| select_only | 0.240 | 0.502 | 0.852 | 100.0 % | 11.8 % | 10.9 % | 89.1 % |
| warp_only | 0.240 | 0.502 | 0.852 | 100.0 % | 11.8 % | 10.9 % | 89.1 % |
| pamr | 0.240 [0.235..0.249] | 0.502 [0.487..0.527] | 0.852 [0.841..0.874] | 100.0 % [99.9 %..100.0 %] | 11.8 % [11.1 %..12.3 %] | 10.9 % [10.8 %..11.1 %] | 89.1 % [88.8 %..89.2 %] |

## joint: Open windows (precedence net max prob < 0.9) (n = 3583)

| variant | minADE | minFDE | top1_ADE | coverage | collapse | bad_winner | top1_order_acc |
|---|---|---|---|---|---|---|---|
| base | 0.318 [0.306..0.339] | 0.535 [0.488..0.618] | 1.729 [1.701..1.783] | 99.9 % [99.8 %..99.9 %] | 0.4 % [0.4 %..0.5 %] | 27.1 % [26.8 %..27.8 %] | 72.8 % [72.0 %..73.2 %] |
| select_only | 0.318 | 0.535 | 1.729 | 99.9 % | 0.4 % | 27.1 % | 72.8 % |
| warp_only | 0.318 | 0.535 | 1.729 | 99.9 % | 0.4 % | 27.1 % | 72.8 % |
| pamr | 0.318 [0.306..0.339] | 0.535 [0.488..0.618] | 1.729 [1.701..1.783] | 99.9 % [99.8 %..99.9 %] | 0.4 % [0.4 %..0.4 %] | 27.1 % [26.8 %..27.8 %] | 72.8 % [72.0 %..73.2 %] |

## joint: warped modes kept by PAMR

* scenes with >= 1 warped mode: 0.0 %; top-1 is a warped mode: 0.0 %
* peak braking of kept warped modes: mean 4.43 m/s^2, P95 4.56 m/s^2 (cap 8); the base model's own modes: mean 4.92, P95 9.12 m/s^2
* chosen settings (lam, w, p_min) per seed: (0.0, 0.0, 0.2), (0.0, 0.0, 0.2), (0.0, 0.0, 0.3)
* precedence net top-1 accuracy (test): 93.4 %; open windows: 21.1 % of test

## joint: latency (CPU, 1 thread, PAMR post-hoc stage only)

* one scene: median 17.3 ms, P99 26.5 ms; batched: 0.432 ms/scene

# Family: MARGINAL

## marginal: All test windows (n = 16904)

| variant | minADE | minFDE | top1_ADE | coverage | collapse | bad_winner | top1_order_acc |
|---|---|---|---|---|---|---|---|
| base | 0.259 [0.255..0.262] | 0.627 [0.620..0.633] | 0.636 [0.631..0.643] | 97.6 % [97.4 %..97.7 %] | 57.7 % [51.6 %..63.9 %] | 4.9 % [4.7 %..5.0 %] | 92.8 % [92.6 %..93.1 %] |
| select_only | 0.259 | 0.627 | 0.640 | 97.6 % | 57.7 % | 3.3 % | 94.4 % |
| warp_only | 0.242 | 0.561 | 0.636 | 99.5 % | 56.1 % | 6.8 % | 92.8 % |
| pamr | 0.242 [0.238..0.248] | 0.561 [0.553..0.574] | 0.640 [0.637..0.643] | 99.5 % [99.5 %..99.6 %] | 56.1 % [50.3 %..61.9 %] | 5.2 % [5.1 %..5.3 %] | 94.4 % [94.3 %..94.5 %] |

## marginal: Contested scenes (|free-flow arrival gap| < 1 s) (n = 8995)

| variant | minADE | minFDE | top1_ADE | coverage | collapse | bad_winner | top1_order_acc |
|---|---|---|---|---|---|---|---|
| base | 0.289 [0.284..0.297] | 0.731 [0.723..0.747] | 0.782 [0.777..0.791] | 95.8 % [95.6 %..96.1 %] | 39.3 % [35.0 %..45.8 %] | 8.7 % [8.4 %..8.9 %] | 87.5 % [87.1 %..88.0 %] |
| select_only | 0.289 | 0.731 | 0.792 | 95.8 % | 39.3 % | 5.9 % | 90.2 % |
| warp_only | 0.258 | 0.609 | 0.782 | 99.3 % | 37.1 % | 11.9 % | 87.5 % |
| pamr | 0.258 [0.252..0.262] | 0.609 [0.598..0.615] | 0.792 [0.790..0.795] | 99.3 % [99.3 %..99.4 %] | 37.1 % [33.3 %..43.0 %] | 9.2 % [9.1 %..9.4 %] | 90.2 % [90.0 %..90.3 %] |

## marginal: Open windows (precedence net max prob < 0.9) (n = 3532)

| variant | minADE | minFDE | top1_ADE | coverage | collapse | bad_winner | top1_order_acc |
|---|---|---|---|---|---|---|---|
| base | 0.487 [0.469..0.510] | 1.227 [1.165..1.291] | 1.574 [1.545..1.606] | 90.1 % [89.6 %..90.7 %] | 11.1 % [9.7 %..12.7 %] | 24.8 % [23.4 %..25.6 %] | 67.8 % [66.6 %..69.4 %] |
| select_only | 0.487 | 1.227 | 1.592 | 90.1 % | 11.1 % | 16.3 % | 75.4 % |
| warp_only | 0.409 | 0.916 | 1.574 | 99.5 % | 3.4 % | 31.9 % | 67.8 % |
| pamr | 0.409 [0.404..0.417] | 0.916 [0.888..0.955] | 1.593 [1.573..1.606] | 99.5 % [99.4 %..99.7 %] | 3.4 % [3.2 %..3.5 %] | 24.2 % [23.9 %..24.6 %] | 75.4 % [75.0 %..75.8 %] |

## marginal: warped modes kept by PAMR

* scenes with >= 1 warped mode: 11.3 %; top-1 is a warped mode: 0.0 %
* peak braking of kept warped modes: mean 4.93 m/s^2, P95 7.03 m/s^2 (cap 8); the base model's own modes: mean 2.93, P95 4.87 m/s^2
* chosen settings (lam, w, p_min) per seed: (0.5, 2.0, 0.1), (0.5, 2.0, 0.1), (0.5, 2.0, 0.1)
* precedence net top-1 accuracy (test): 93.5 %; open windows: 21.0 % of test

## marginal: latency (CPU, 1 thread, PAMR post-hoc stage only)

* one scene: median 17.8 ms, P99 29.9 ms; batched: 0.465 ms/scene

