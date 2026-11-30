# Results (synthetic junction, held-out simulation, 10 Hz, 12 observed -> 12 predicted frames)

Test: 501 agents, 92531 observed agent-frames (49.7% seen by both cameras), 16119 forecasting windows. Cross-camera mismatch rate: 4.9% of frames (9.9% of paired frames); 8900 duplicate single-view tracks (same object unmatched in both views) not scored. Learned models: mean over seeds 0-2. CIs: 95%, agent bootstrap.

## Stage 1 - BEV projection error (m) per agent-frame

| Method | mean | median | p90 | both views | one view | mismatched pair | car | van | cyclist | ped |
|---|---|---|---|---|---|---|---|---|---|---|
| IPM, mean of both cameras | 1.047 | 0.554 | 2.655 | 0.383 | 1.704 | 0.852 | 1.898 | 2.505 | 0.731 | 0.342 |
| IPM + class-size compensation, mean of both cameras | 0.572 | 0.355 | 1.279 | 0.318 | 0.824 | 0.853 | 0.850 | 1.022 | 0.479 | 0.341 |
| Transformer, L2 loss | 0.317 | 0.204 | 0.682 | 0.228 | 0.405 | 0.627 | 0.426 | 0.473 | 0.312 | 0.220 |
| Transformer, L1 loss | 0.321 | 0.198 | 0.675 | 0.235 | 0.406 | 0.750 | 0.429 | 0.474 | 0.316 | 0.225 |
| Transformer, overlap loss (OCTR2A) | 0.319 | 0.194 | 0.663 | 0.226 | 0.411 | 0.708 | 0.436 | 0.464 | 0.313 | 0.217 |

| Comparison (overlap-loss transformer = b) | a | b | b - a | 95% CI |
|---|---|---|---|---|
| overlap vs ipm_fusion (mean) | 1.047 | 0.319 | -0.728 | -0.794 .. -0.662 |
| overlap vs ipm_fusion (median) | 0.554 | 0.195 | -0.359 | - |
| overlap vs ipm_comp (mean) | 0.572 | 0.319 | -0.253 | -0.270 .. -0.237 |
| overlap vs ipm_comp (median) | 0.355 | 0.195 | -0.161 | - |
| overlap vs proj_l2 (mean) | 0.317 | 0.319 | +0.002 | -0.001 .. +0.005 |
| overlap vs proj_l2 (median) | 0.203 | 0.195 | -0.009 | - |
| overlap vs proj_l1 (mean) | 0.321 | 0.319 | -0.002 | -0.004 .. +0.000 |
| overlap vs proj_l1 (median) | 0.199 | 0.195 | -0.005 | - |

## One camera vs the opposite-corner pair

Coverage (share of in-scene agent-frames with a BEV estimate): camera A alone 75.8%, pair 94.0%.

On the 74670 agent-frames camera A detects:

| Method | camera A only | A + B | 
|---|---|---|
| IPM + size compensation, mean | 0.625 | 0.519 |
| Transformer, overlap loss, mean | 0.291 | 0.296 |
| Transformer, overlap loss, median | 0.190 | 0.180 |
| Transformer, overlap loss, p90 | 0.562 | 0.599 |

Pair - single (transformer mean): +0.005 m, 95% CI -0.000 .. +0.011. Camera-A-only seeds: 0.290, 0.301, 0.282.

## Stage 2 - forecasting, 1.2 s ahead (m)

| History source | Forecaster | recon ADE (obs) | ADE | FDE | miss > 2 m |
|---|---|---|---|---|---|
| ground truth | constant velocity (4-frame fit) | 0.000 | 0.191 | 0.459 | 4.5% |
| ground truth | GRU | 0.000 | 0.064 | 0.173 | 1.7% |
| IPM fusion | constant velocity (12-frame fit) | 0.983 | 1.351 | 1.801 | 32.8% |
| IPM + size compensation | constant velocity (12-frame fit) | 0.533 | 0.887 | 1.330 | 20.2% |
| IPM fusion | GRU (cascade) | 0.983 | 1.057 | 1.363 | 25.0% |
| OCTR2A projector | constant velocity (12-frame fit) | 0.289 | 0.635 | 1.062 | 15.3% |
| OCTR2A projector | GRU trained on GT histories | 0.289 | 4.623 | 9.747 | 86.2% |
| OCTR2A projector | GRU, cascade-trained (OCTR2A) | 0.289 | 0.327 | 0.575 | 7.1% |

| Comparison | a | b | relative | 95% CI (b - a) |
|---|---|---|---|---|
| gru_gt_on_gt vs cv_gt | 0.191 | 0.064 | -66.6% | -0.140 .. -0.115 |
| gru_casc_on_proj vs cv_proj | 0.635 | 0.327 | -48.5% | -0.330 .. -0.284 |
| gru_casc_on_proj vs gru_gt_on_proj | 4.623 | 0.327 | -92.9% | -4.562 .. -4.011 |
| gru_casc_on_proj vs cv_ipm | 1.351 | 0.327 | -75.8% | -1.109 .. -0.937 |
| gru_casc_on_proj vs cv_ipmc | 0.887 | 0.327 | -63.1% | -0.595 .. -0.525 |
| gru_casc_on_proj vs gru_casc_on_ipm | 1.057 | 0.327 | -69.0% | -0.807 .. -0.653 |

### ADE by class

| | car | van | cyclist | ped |
|---|---|---|---|---|
| cv_gt | 0.323 | 0.387 | 0.159 | 0.073 |
| gru_gt_on_gt | 0.066 | 0.084 | 0.052 | 0.063 |
| cv_proj | 0.948 | 1.012 | 0.584 | 0.360 |
| gru_casc_on_proj | 0.439 | 0.517 | 0.317 | 0.220 |

## Latency (CPU, 1 thread)

Typical frame (21.1 agents): matching + tokens 1.35 ms, projector 2.05 ms, forecaster 1.81 ms, total 5.25 ms (median). 60 agents, both networks: 6.89 ms. Detection itself is simulated and not timed.

## Per seed

| run | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| proj_overlap mean error | 0.308 | 0.319 | 0.330 |
| proj_overlap median error | 0.187 | 0.191 | 0.203 |
| proj_l2 mean error | 0.311 | 0.322 | 0.318 |
| proj_l2 median error | 0.200 | 0.209 | 0.203 |
| proj_l1 mean error | 0.321 | 0.319 | 0.323 |
| proj_l1 median error | 0.198 | 0.195 | 0.202 |
| gru_gt_on_gt ADE | 0.064 | 0.063 | 0.064 |
| gru_gt_on_proj ADE | 4.261 | 4.727 | 4.881 |
| gru_casc_on_proj ADE | 0.323 | 0.326 | 0.333 |
