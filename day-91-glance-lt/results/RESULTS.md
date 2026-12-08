# Results (synthetic PIE-like crossings; test: 2000 pedestrians x TTE 1/2/3/4 s)

Protocol of the paper (supplementary C.1): per TTE, threshold (and fusion beta) tuned on a stratified half, scored on the other half, mean over 20 splits; then mean over seeds (n in brackets).

## Main table

| method | 4 s AUC / F1 / Acc | 3 s AUC / F1 / Acc | 2 s AUC / F1 / Acc | 1 s AUC / F1 / Acc |
|---|---|---|---|---|
| TrEP-lite (box + speed) (3) | 0.820 / 0.737 / 0.720 | 0.838 / 0.752 / 0.739 | 0.823 / 0.735 / 0.723 | 0.594 / 0.497 / 0.535 |
| PVIM-lite (box + speed + pose) (3) | 0.823 / 0.720 / 0.700 | 0.854 / 0.746 / 0.746 | 0.862 / 0.753 / 0.771 | 0.645 / 0.524 / 0.574 |
| Scratch (same net, no pretraining) (1) | 0.924 / 0.806 / 0.830 | 0.926 / 0.807 / 0.836 | 0.937 / 0.829 / 0.849 | 0.934 / 0.829 / 0.842 |
| GLANCE-lite, no cues (3) | 0.910 / 0.790 / 0.810 | 0.920 / 0.804 / 0.822 | 0.925 / 0.807 / 0.824 | 0.939 / 0.835 / 0.850 |
| GLANCE-lite (VLM only) (3) | 0.913 / 0.796 / 0.815 | 0.926 / 0.805 / 0.830 | 0.933 / 0.813 / 0.832 | 0.930 / 0.829 / 0.847 |
| GLANCE-lite (VLM + TrEP) | 0.915 / 0.803 / 0.824 | 0.932 / 0.822 / 0.844 | 0.937 / 0.821 / 0.840 | 0.930 / 0.828 / 0.846 |
| GLANCE-lite (VLM + PVIM) | 0.913 / 0.795 / 0.817 | 0.929 / 0.822 / 0.847 | 0.937 / 0.825 / 0.846 | 0.930 / 0.828 / 0.846 |
| GLANCE-lite no cues + TrEP | 0.919 / 0.806 / 0.830 | 0.933 / 0.819 / 0.841 | 0.932 / 0.818 / 0.838 | 0.937 / 0.834 / 0.850 |
| TrEP + PVIM (no VLM) | 0.831 / 0.735 / 0.723 | 0.860 / 0.760 / 0.757 | 0.863 / 0.753 / 0.767 | 0.632 / 0.531 / 0.573 |

*Paper, PIE set03 (Table S4):*

| method | 4 s AUC / F1 / Acc | 3 s AUC / F1 / Acc | 2 s AUC / F1 / Acc | 1 s AUC / F1 / Acc |
|---|---|---|---|---|
| *TrEP (retrained)* | 0.83 / 0.62 / 0.78 | 0.87 / 0.68 / 0.81 | 0.88 / 0.72 / 0.84 | 0.87 / 0.75 / 0.87 |
| *PVIM (retrained)* | 0.82 / 0.64 / 0.77 | 0.84 / 0.66 / 0.78 | 0.88 / 0.74 / 0.84 | 0.89 / 0.73 / 0.84 |
| *ViCross (retrained)* | 0.58 / 0.32 / 0.67 | 0.58 / 0.31 / 0.67 | 0.61 / 0.40 / 0.71 | 0.62 / 0.39 / 0.69 |
| *GLANCE-LT (VLM only)* | 0.78 / 0.55 / 0.77 | 0.83 / 0.58 / 0.80 | 0.86 / 0.63 / 0.81 | 0.85 / 0.60 / 0.80 |
| *GLANCE-LT (VLM + PVIM)* | 0.83 / 0.64 / 0.78 | 0.86 / 0.70 / 0.82 | 0.89 / 0.74 / 0.85 | 0.90 / 0.75 / 0.86 |
| *GLANCE-LT (VLM + TrEP)* | 0.84 / 0.66 / 0.81 | 0.89 / 0.73 / 0.84 | 0.89 / 0.74 / 0.85 | 0.88 / 0.78 / 0.87 |

Seed spread (sd of the per-seed means, F1): TrEP-lite (box + speed): 0.001, 0.005, 0.004, 0.012; PVIM-lite (box + speed + pose): 0.002, 0.007, 0.002, 0.034; Scratch (same net, no pretraining): 0.000, 0.000, 0.000, 0.000; GLANCE-lite, no cues: 0.003, 0.002, 0.006, 0.011; GLANCE-lite (VLM only): 0.013, 0.006, 0.007, 0.007

Mean fusion beta chosen per TTE: GLANCE-lite (VLM + TrEP): 0.63, 0.54, 0.70, 0.99; GLANCE-lite (VLM + PVIM): 0.74, 0.64, 0.68, 1.00; GLANCE-lite no cues + TrEP: 0.56, 0.53, 0.64, 0.98; TrEP + PVIM (no VLM): 0.70, 0.64, 0.29, 0.35

## Low-label: 10 % of the training pedestrians (400 of 4,000; 1,600 windows)

| method | 4 s AUC / F1 / Acc | 3 s AUC / F1 / Acc | 2 s AUC / F1 / Acc | 1 s AUC / F1 / Acc |
|---|---|---|---|---|
| TrEP-lite (2) | 0.744 / 0.686 / 0.640 | 0.762 / 0.704 / 0.663 | 0.723 / 0.676 / 0.645 | 0.588 / 0.607 / 0.553 |
| Scratch (2) | 0.849 / 0.736 / 0.742 | 0.863 / 0.737 / 0.747 | 0.882 / 0.755 / 0.771 | 0.879 / 0.739 / 0.766 |
| GLANCE-lite, no cues (2) | 0.836 / 0.726 / 0.729 | 0.848 / 0.725 / 0.739 | 0.872 / 0.744 / 0.757 | 0.895 / 0.769 / 0.780 |
| GLANCE-lite (VLM only) (2) | 0.880 / 0.757 / 0.766 | 0.885 / 0.754 / 0.769 | 0.888 / 0.754 / 0.777 | 0.899 / 0.773 / 0.800 |
| GLANCE-lite (VLM + TrEP) (2) | 0.879 / 0.761 / 0.773 | 0.883 / 0.759 / 0.778 | 0.885 / 0.756 / 0.777 | 0.896 / 0.773 / 0.800 |

## Cue leave-one-out, GLANCE-lite (VLM only), seed 0

| prompt | 4 s F1 / AUC | 3 s F1 / AUC | 2 s F1 / AUC | 1 s F1 / AUC |
|---|---|---|---|---|
| All cues | 0.807 / 0.919 | 0.802 / 0.927 | 0.805 / 0.931 | 0.819 / 0.920 |
| Without head | 0.804 / 0.922 | 0.813 / 0.931 | 0.802 / 0.926 | 0.791 / 0.902 |
| Without waiting | 0.793 / 0.915 | 0.801 / 0.926 | 0.819 / 0.934 | 0.833 / 0.942 |
| Without movement | 0.804 / 0.921 | 0.803 / 0.929 | 0.803 / 0.926 | 0.805 / 0.912 |
| Without place | 0.803 / 0.921 | 0.804 / 0.929 | 0.817 / 0.932 | 0.823 / 0.932 |
| Without light | 0.813 / 0.922 | 0.815 / 0.932 | 0.811 / 0.930 | 0.805 / 0.911 |
| Without others | 0.797 / 0.919 | 0.804 / 0.929 | 0.812 / 0.932 | 0.839 / 0.935 |
| Without ego | 0.813 / 0.920 | 0.809 / 0.928 | 0.814 / 0.928 | 0.814 / 0.909 |
| No cues | 0.792 / 0.912 | 0.801 / 0.920 | 0.800 / 0.918 | 0.820 / 0.930 |

## Cue leave-one-out after fusion with TrEP-lite (seed 0)

| prompt | 4 s F1 / AUC | 3 s F1 / AUC | 2 s F1 / AUC | 1 s F1 / AUC |
|---|---|---|---|---|
| All cues | 0.800 / 0.918 | 0.822 / 0.930 | 0.814 / 0.932 | 0.819 / 0.920 |
| Without head | 0.808 / 0.924 | 0.823 / 0.935 | 0.809 / 0.927 | 0.791 / 0.900 |
| Without waiting | 0.804 / 0.920 | 0.813 / 0.931 | 0.822 / 0.935 | 0.832 / 0.941 |
| Without movement | 0.807 / 0.922 | 0.814 / 0.932 | 0.805 / 0.929 | 0.805 / 0.911 |
| Without place | 0.806 / 0.923 | 0.817 / 0.931 | 0.829 / 0.935 | 0.823 / 0.930 |
| Without light | 0.813 / 0.925 | 0.825 / 0.934 | 0.813 / 0.932 | 0.804 / 0.911 |
| Without others | 0.801 / 0.921 | 0.818 / 0.932 | 0.816 / 0.933 | 0.839 / 0.935 |
| Without ego | 0.814 / 0.925 | 0.826 / 0.935 | 0.824 / 0.933 | 0.814 / 0.909 |
| No cues | 0.808 / 0.920 | 0.822 / 0.931 | 0.812 / 0.926 | 0.819 / 0.929 |

## Paired bootstrap of AUC differences (seed 0, 1000 resamples of pedestrians, 95 % CI)

* VLM only - TrEP: 4 s +0.094 (+0.078..+0.111); 3 s +0.090 (+0.074..+0.106); 2 s +0.111 (+0.093..+0.128); 1 s +0.329 (+0.306..+0.355)
* cues - no cues (VLM only): 4 s +0.006 (-0.001..+0.014); 3 s +0.008 (+0.000..+0.015); 2 s +0.013 (+0.005..+0.021); 1 s -0.010 (-0.018..-0.002)
* VLM only - scratch: 4 s -0.005 (-0.013..+0.002); 3 s +0.001 (-0.006..+0.009); 2 s -0.005 (-0.012..+0.001); 1 s -0.012 (-0.020..-0.004)

## Cue statistics of the synthetic data, 4 s before the event (fraction of windows)

| cue | crossers | non-crossers | paper (PIE) |
|---|---|---|---|
| head_road | 0.647 | 0.433 | 73 % / 37 % |
| standing | 0.267 | 0.623 | 34 % / 64 % |
| moving_out | 0.000 | 0.018 | 38 % / 30 % |
| waiting | 0.267 | 0.235 | - |
| at_cw | 0.357 | 0.130 | - |
| light | 0.263 | 0.148 | - |
| other | 0.173 | 0.054 | - |

## What the frozen concepts know (pretraining probes on the test windows)

| probe | accuracy | majority class |
|---|---|---|
| head_0 (head_road) | 1.000 | 0.566 |
| waiting_1 (waiting) | 0.997 | 0.723 |
| waiting_2 (standing) | 0.997 | 0.503 |
| movement_3 (moving_out) | 0.993 | 0.945 |
| place_4 (at_cw) | 0.974 | 0.694 |
| light_5 (light) | 0.980 | 0.774 |
| others_6 (other) | 0.975 | 0.869 |
| ego_7 (ego) | 1.000 | 0.781 |
| answer_8 (on_road) | 1.000 | 1.000 |

## Parameters (seed-0 checkpoints)

| model | trainable | total |
|---|---|---|
| glance_all_f10_s0 | 13,377 | 235,845 |
| glance_all_s0 | 13,377 | 235,845 |
| glance_noego_s0 | 13,377 | 235,845 |
| glance_nohead_s0 | 13,377 | 235,845 |
| glance_nolight_s0 | 13,377 | 235,845 |
| glance_nomovement_s0 | 13,377 | 235,845 |
| glance_none_f10_s0 | 13,377 | 235,845 |
| glance_none_s0 | 13,377 | 235,845 |
| glance_noothers_s0 | 13,377 | 235,845 |
| glance_noplace_s0 | 13,377 | 235,845 |
| glance_nowaiting_s0 | 13,377 | 235,845 |
| pvim_s0 | 106,433 | 106,433 |
| scratch_f10_s0 | 222,533 | 222,533 |
| scratch_s0 | 222,533 | 222,533 |
| trep_f10_s0 | 105,665 | 105,665 |
| trep_s0 | 105,665 | 105,665 |

Test windows per TTE: {'4.0': {'windows': 2000, 'crossers': 834}, '3.0': {'windows': 2000, 'crossers': 834}, '2.0': {'windows': 2000, 'crossers': 834}, '1.0': {'windows': 2000, 'crossers': 834}}
