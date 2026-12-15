# Results (toy BEM-SOH, synthetic LFP fast-charge fleet)

Test: 48 held-out cells (9852 windows). Shift: 24 cells at 8-15 degC / 6.5-8C, never in training (2473 windows). Isotonic calibration fitted on 24 separate cells (4734 windows). Mean over seeds 0, 1, 2. SOH in %.

## Accuracy (test)

| variant | params | MAE | (per seed) | RMSE | R^2 | P95 abs err |
|---|---|---|---|---|---|---|
| LSTM (MSE) | 55,425 | 1.599 | 1.719, 1.474, 1.605 | 2.045 | 0.8270 | 4.109 |
| Multi-scale CNN (MSE) | 28,117 | 1.244 | 1.300, 1.239, 1.193 | 1.582 | 0.8965 | 3.167 |
| BEM encoder + point head (MSE) | 48,062 | 1.123 | 1.109, 1.124, 1.137 | 1.417 | 0.9171 | 2.812 |
| BEM encoder + Gaussian NLL head | 48,099 | 1.127 | 1.103, 1.151, 1.126 | 1.430 | 0.9156 | 2.849 |
| Uni-directional Mamba + evidential | 29,219 | 1.168 | 1.165, 1.176, 1.161 | 1.487 | 0.9087 | 2.973 |
| BEM-SOH (bi-Mamba + evidential) | 48,173 | 1.157 | 1.149, 1.156, 1.167 | 1.473 | 0.9105 | 2.946 |

## Uncertainty (test, nominal 90 % intervals)

| variant | NLL | PICP raw | MPIW raw | PICP calibrated | MPIW calibrated | width change | Spearman(std, abs err) | MAE confident half / uncertain half |
|---|---|---|---|---|---|---|---|---|
| BEM encoder + Gaussian NLL head | 1.756 | 0.860 | 4.21 | 0.863 | 4.27 | +2 % | 0.18 | 0.990 / 1.263 |
| Uni-directional Mamba + evidential | 1.797 | 0.864 | 4.40 | 0.868 | 4.46 | +1 % | 0.22 | 0.987 / 1.348 |
| BEM-SOH (bi-Mamba + evidential) | 1.789 | 0.868 | 4.42 | 0.865 | 4.41 | ~0 % | 0.20 | 0.994 / 1.320 |

## Evidential split (test vs shift)

| variant | split | median aleatoric std | median epistemic std | Spearman(aleatoric, sensor noise) | Spearman(aleatoric, start SOC) | Spearman(epistemic, abs err) |
|---|---|---|---|---|---|---|
| Uni-directional Mamba + evidential | test | 0.908 | 0.931 | 0.02 | -0.69 | 0.22 |
| Uni-directional Mamba + evidential | shift | 3.182 | 3.533 | -0.01 | -0.23 | 0.33 |
| BEM-SOH (bi-Mamba + evidential) | test | 0.906 | 0.941 | 0.02 | -0.64 | 0.20 |
| BEM-SOH (bi-Mamba + evidential) | shift | 2.480 | 3.005 | -0.03 | -0.21 | 0.52 |

## Shift set (8-15 degC ambient, 6.5-8C protocols)

| variant | MAE | PICP raw | PICP calibrated | MPIW calibrated |
|---|---|---|---|---|
| LSTM (MSE) | 1.956 | - | - | - |
| Multi-scale CNN (MSE) | 6.115 | - | - | - |
| BEM encoder + point head (MSE) | 4.727 | - | - | - |
| BEM encoder + Gaussian NLL head | 4.321 | 0.557 | 0.549 | 9.06 |
| Uni-directional Mamba + evidential | 5.740 | 0.704 | 0.680 | 14.73 |
| BEM-SOH (bi-Mamba + evidential) | 6.980 | 0.451 | 0.438 | 12.23 |

## Error by sensor-noise tercile (test, seed mean)

Voltage-noise tercile edges (mV): [0.5, 1.15, 2.6, 6.0]

| variant | low | mid | high |
|---|---|---|---|
| LSTM (MSE) | 1.550 | 1.588 | 1.661 |
| BEM-SOH (bi-Mamba + evidential) | 1.111 | 1.157 | 1.204 |

## Latency (1 CPU thread, seed-0 weights)

| variant | single window (ms) | batch of 1024 (ms) | per window, batched (ms) |
|---|---|---|---|
| LSTM (MSE) | 0.51 | 125 | 0.122 |
| Multi-scale CNN (MSE) | 0.23 | 60 | 0.058 |
| BEM encoder + point head (MSE) | 2.64 | 553 | 0.540 |
| BEM encoder + Gaussian NLL head | 2.13 | 548 | 0.535 |
| Uni-directional Mamba + evidential | 1.32 | 292 | 0.285 |
| BEM-SOH (bi-Mamba + evidential) | 2.10 | 553 | 0.540 |
