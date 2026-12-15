# Results (toy BATPriors, synthetic 3-lane road scenes)

Test: 4000 held-out scenes (1655 'multimodal': the expert's most likely behaviour had < 70 % probability). Mean 4.84 feasible behaviours per scene. Mean over seeds [0, 1]. Toy PDMS on a 0-1 scale (x100 to compare with NAVSIM's format).

## Reference rows

| plan | PDMS | NC | DAC | TTC | C | EP |
|---|---|---|---|---|---|---|
| expert (demonstration) | 0.9624 | 1.000 | 1.000 | 1.000 | 1.000 | 0.910 |
| constant velocity | 0.6331 | 0.782 | 0.943 | 0.691 | 1.000 | 0.848 |
| best feasible oracle behaviour | 1.0000 | - | - | - | - | - |

## Planning quality of the selected plan

| variant | params | PDMS | per seed | NC | DAC | TTC | C | EP | PDMS multimodal | PDMS unimodal |
|---|---|---|---|---|---|---|---|---|---|---|
| Single-trajectory regression (L1) | 294 k | 0.7846 | 0.8130 / 0.7561 | 0.919 | 0.963 | 0.845 | 0.716 | 0.917 | 0.7967 | 0.7761 |
| Winner-takes-all, 36 free modes | 296 k | 0.7306 | 0.8508 / 0.6104 | 0.866 | 0.957 | 0.776 | 0.688 | 0.929 | 0.7766 | 0.6981 |
| Fixed anchors (36 k-means) + offsets | 297 k | 0.8312 | 0.8598 / 0.8025 | 0.926 | 0.987 | 0.886 | 0.783 | 0.916 | 0.8959 | 0.7855 |
| BATPriors, priors only (no refinement) | 300 k | 0.8719 | 0.8576 / 0.8863 | 0.967 | 0.992 | 0.936 | 0.669 | 0.945 | 0.9108 | 0.8445 |
| BATPriors, refinement at pose centre only | 378 k | 0.8603 | 0.8665 / 0.8541 | 0.933 | 0.991 | 0.904 | 0.797 | 0.947 | 0.9193 | 0.8187 |
| BATPriors, queries see last encoder layer only | 388 k | 0.9065 | 0.9022 / 0.9108 | 0.980 | 0.994 | 0.955 | 0.784 | 0.943 | 0.9357 | 0.8859 |
| BATPriors (multi-layer queries + geometry-aware refinement) | 388 k | 0.8756 | 0.8700 / 0.8811 | 0.940 | 0.996 | 0.911 | 0.824 | 0.946 | 0.9326 | 0.8353 |
| BATPriors + PDMS-distilled scorer (my extension) | 463 k | 0.8914 | 0.8811 / 0.9017 | 0.984 | 0.994 | 0.959 | 0.803 | 0.889 | 0.9170 | 0.8733 |

## Multimodality

| variant | ADE (m) | FDE (m) | behaviour match | straddle (all / multimodal) | minADE (m) | coverage@2m (all / multimodal) | best-of-candidates PDMS (seed 0) |
|---|---|---|---|---|---|---|---|
| Single-trajectory regression (L1) | 1.696 | 3.835 | 0.441 | 0.118 / 0.088 | 1.696 | 0.379 / 0.353 | 0.8130 |
| Winner-takes-all, 36 free modes | 1.990 | 4.507 | 0.401 | 0.103 / 0.084 | 0.595 | 0.969 / 0.948 | 0.9635 |
| Fixed anchors (36 k-means) + offsets | 2.058 | 4.694 | 0.429 | 0.000 / 0.000 | 0.395 | 0.995 / 0.994 | 0.9860 |
| BATPriors, priors only (no refinement) | 1.789 | 4.056 | 0.524 | 0.000 / 0.000 | 0.484 | 0.996 / 0.998 | 0.9720 |
| BATPriors, refinement at pose centre only | 1.985 | 4.507 | 0.500 | 0.000 / 0.000 | 0.363 | 0.998 / 1.000 | 0.9857 |
| BATPriors, queries see last encoder layer only | 1.788 | 4.069 | 0.536 | 0.000 / 0.000 | 0.395 | 0.997 / 0.999 | 0.9771 |
| BATPriors (multi-layer queries + geometry-aware refinement) | 1.901 | 4.309 | 0.504 | 0.000 / 0.000 | 0.365 | 0.999 / 1.000 | 0.9816 |
| BATPriors + PDMS-distilled scorer (my extension) | 2.207 | 5.028 | 0.454 | 0.000 / 0.000 | 0.365 | 0.999 / 1.000 | 0.9816 |

## BATPriors behaviour queries

| variant | fidelity (top candidate of behaviour b is labelled b, feasible b) | behaviour-prob total variation to expert | prob mass on infeasible behaviours |
|---|---|---|---|
| BATPriors, priors only (no refinement) | 1.000 | 0.387 | 0.120 |
| BATPriors, refinement at pose centre only | 0.995 | 0.411 | 0.148 |
| BATPriors, queries see last encoder layer only | 1.000 | 0.381 | 0.110 |
| BATPriors (multi-layer queries + geometry-aware refinement) | 0.999 | 0.411 | 0.151 |

Fidelity per behaviour (BATPriors full): left-accel 1.00, left-cruise 1.00, left-decel 1.00, keep-accel 0.99, keep-cruise 1.00, keep-decel 1.00, right-accel 1.00, right-cruise 1.00, right-decel 1.00

## PDMS by scene type

| variant | free | slow_lead | stopped | closure |
|---|---|---|---|---|
| Single-trajectory regression (L1) | 0.9654 | 0.7116 | 0.5743 | 0.6995 |
| Winner-takes-all, 36 free modes | 0.9684 | 0.5951 | 0.4978 | 0.6648 |
| Fixed anchors (36 k-means) + offsets | 0.9342 | 0.7700 | 0.7309 | 0.8072 |
| BATPriors, priors only (no refinement) | 0.9511 | 0.8316 | 0.7946 | 0.8397 |
| BATPriors, refinement at pose centre only | 0.9555 | 0.8013 | 0.7447 | 0.8632 |
| BATPriors, queries see last encoder layer only | 0.9663 | 0.8685 | 0.8306 | 0.9133 |
| BATPriors (multi-layer queries + geometry-aware refinement) | 0.9759 | 0.8188 | 0.7554 | 0.8659 |
| BATPriors + PDMS-distilled scorer (my extension) | 0.9771 | 0.8398 | 0.8035 | 0.8768 |

## Latency (1 CPU thread, seed means)

| variant | single scene (ms) | batch of 256 (ms) |
|---|---|---|
| Single-trajectory regression (L1) | 2.8 | 290 |
| Winner-takes-all, 36 free modes | 3.8 | 460 |
| Fixed anchors (36 k-means) + offsets | 3.5 | 485 |
| BATPriors, priors only (no refinement) | 3.5 | 408 |
| BATPriors, refinement at pose centre only | 5.5 | 477 |
| BATPriors, queries see last encoder layer only | 3.9 | 377 |
| BATPriors (multi-layer queries + geometry-aware refinement) | 5.2 | 474 |
| BATPriors + PDMS-distilled scorer (my extension) | 3.9 | 531 |
