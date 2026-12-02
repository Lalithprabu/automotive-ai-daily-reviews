# Results (synthetic cells; 10 AGED held-out cells x 2 one-hour profiles per chemistry; origins every 10 s)

RMSE of the surface-temperature forecast against the true surface temperature (degC). Neural rows: mean (sd) over 3 seeds; 'without load plan' 1 seed.


## LCO-like cells

| Model | 10 s | 100 s | 300 s |
|---|---|---|---|
| Persistence (Ts stays put) | 0.0737 | 0.6408 | 1.5711 |
| Physics only: nominal ECM + 2-node thermal, rolled forward | 0.0246 | 0.2245 | 0.5246 |
| iTransformer only (+ECM/EKF features) | 0.0202 (0.0008) | 0.2007 (0.0029) | 0.5650 (0.0098) |
| GRU only (+ECM/EKF features) | 0.0204 (0.0013) | 0.1137 (0.0041) | 0.3160 (0.0119) |
| iTransformer+GRU, raw signals only (no ECM/EKF) | 0.0170 (0.0005) | 0.1129 (0.0033) | 0.3154 (0.0044) |
| iTransformer+GRU, raw signals + online LoRA | 0.0162 (0.0004) | 0.1045 (0.0020) | 0.3205 (0.0094) |
| ECM-iTGRU (iTransformer+GRU+ECM/EKF), offline | 0.0204 (0.0005) | 0.1321 (0.0060) | 0.3378 (0.0192) |
| **ECM-iTGRU + online LoRA (full method)** | 0.0166 (0.0001) | 0.1002 (0.0025) | 0.2850 (0.0111) |
| ECM-iTGRU offline, WITHOUT the future load plan | 0.0259 (0.0000) | 0.4069 (0.0000) | 1.2394 (0.0000) |

## NMC-like cells

| Model | 10 s | 100 s | 300 s |
|---|---|---|---|
| Persistence (Ts stays put) | 0.0577 | 0.5083 | 1.2392 |
| Physics only: nominal ECM + 2-node thermal, rolled forward | 0.0202 | 0.2209 | 0.5014 |
| iTransformer only (+ECM/EKF features) | 0.0177 (0.0005) | 0.1834 (0.0036) | 0.5035 (0.0115) |
| GRU only (+ECM/EKF features) | 0.0229 (0.0021) | 0.1404 (0.0118) | 0.3502 (0.0276) |
| iTransformer+GRU, raw signals only (no ECM/EKF) | 0.0145 (0.0004) | 0.0973 (0.0012) | 0.2663 (0.0079) |
| iTransformer+GRU, raw signals + online LoRA | 0.0138 (0.0006) | 0.0838 (0.0039) | 0.2429 (0.0067) |
| ECM-iTGRU (iTransformer+GRU+ECM/EKF), offline | 0.0233 (0.0019) | 0.1677 (0.0063) | 0.4096 (0.0058) |
| **ECM-iTGRU + online LoRA (full method)** | 0.0163 (0.0007) | 0.1109 (0.0023) | 0.2930 (0.0067) |
| ECM-iTGRU offline, WITHOUT the future load plan | 0.0272 (0.0000) | 0.2977 (0.0000) | 0.9113 (0.0000) |

Paper (abstract, real LCO / NMC cells): 10 s 0.0491 / 0.0065, 100 s 0.1703 / 0.1037, 300 s 0.5867 / 0.2556 degC.


## Paired RMSE differences, 95% bootstrap CI over the 10 test cells (seed-averaged squared errors)

| comparison | delta (degC) | CI |
|---|---|---|
| lco|full|ecm|load|lora - persistence|10s | -0.0572 | -0.0668..-0.0474 |
| lco|full|ecm|load|lora - persistence|100s | -0.5405 | -0.6429..-0.4393 |
| lco|full|ecm|load|lora - persistence|300s | -1.2859 | -1.6004..-0.9829 |
| lco|full|ecm|load|lora - physics (nominal ECM+thermal)|10s | -0.0081 | -0.0096..-0.0065 |
| lco|full|ecm|load|lora - physics (nominal ECM+thermal)|100s | -0.1243 | -0.1865..-0.0547 |
| lco|full|ecm|load|lora - physics (nominal ECM+thermal)|300s | -0.2394 | -0.3685..-0.0730 |
| lco|full|ecm|load|lora - full|ecm|load|offline|10s | -0.0039 | -0.0077..-0.0006 |
| lco|full|ecm|load|lora - full|ecm|load|offline|100s | -0.0320 | -0.0618..-0.0058 |
| lco|full|ecm|load|lora - full|ecm|load|offline|300s | -0.0532 | -0.1212..+0.0074 |
| lco|full|ecm|load|lora - full|raw|load|offline|10s | -0.0004 | -0.0025..+0.0022 |
| lco|full|ecm|load|lora - full|raw|load|offline|100s | -0.0127 | -0.0215..-0.0047 |
| lco|full|ecm|load|lora - full|raw|load|offline|300s | -0.0302 | -0.0611..-0.0043 |
| lco|full|ecm|load|lora - gru|ecm|load|offline|10s | -0.0039 | -0.0087..+0.0002 |
| lco|full|ecm|load|lora - gru|ecm|load|offline|100s | -0.0135 | -0.0395..+0.0104 |
| lco|full|ecm|load|lora - gru|ecm|load|offline|300s | -0.0310 | -0.0911..+0.0203 |
| lco|full|ecm|load|lora - itr|ecm|load|offline|10s | -0.0037 | -0.0057..-0.0012 |
| lco|full|ecm|load|lora - itr|ecm|load|offline|100s | -0.1005 | -0.1152..-0.0861 |
| lco|full|ecm|load|lora - itr|ecm|load|offline|300s | -0.2799 | -0.3247..-0.2283 |
| lco|full|ecm|load|lora - full|ecm|none|offline|10s | -0.0094 | -0.0144..-0.0054 |
| lco|full|ecm|load|lora - full|ecm|none|offline|100s | -0.3067 | -0.3399..-0.2656 |
| lco|full|ecm|load|lora - full|ecm|none|offline|300s | -0.9542 | -1.1387..-0.7564 |
| lco|full|ecm|load|lora - full|raw|load|lora|10s | +0.0003 | -0.0017..+0.0032 |
| lco|full|ecm|load|lora - full|raw|load|lora|100s | -0.0043 | -0.0175..+0.0141 |
| lco|full|ecm|load|lora - full|raw|load|lora|300s | -0.0354 | -0.0821..+0.0052 |
| lco|full|ecm|load|offline - full|raw|load|offline|10s | +0.0034 | -0.0015..+0.0096 |
| lco|full|ecm|load|offline - full|raw|load|offline|100s | +0.0194 | -0.0106..+0.0563 |
| lco|full|ecm|load|offline - full|raw|load|offline|300s | +0.0229 | -0.0433..+0.1073 |
| lco|full|ecm|load|offline - gru|ecm|load|offline|10s | -0.0000 | -0.0012..+0.0011 |
| lco|full|ecm|load|offline - gru|ecm|load|offline|100s | +0.0185 | +0.0109..+0.0252 |
| lco|full|ecm|load|offline - gru|ecm|load|offline|300s | +0.0221 | +0.0078..+0.0336 |
| lco|full|ecm|load|offline - itr|ecm|load|offline|10s | +0.0002 | -0.0049..+0.0062 |
| lco|full|ecm|load|offline - itr|ecm|load|offline|100s | -0.0685 | -0.1072..-0.0270 |
| lco|full|ecm|load|offline - itr|ecm|load|offline|300s | -0.2267 | -0.3164..-0.1166 |
| lco|full|raw|load|lora - full|raw|load|offline|10s | -0.0008 | -0.0014..-0.0001 |
| lco|full|raw|load|lora - full|raw|load|offline|100s | -0.0084 | -0.0200..+0.0021 |
| lco|full|raw|load|lora - full|raw|load|offline|300s | +0.0052 | -0.0218..+0.0295 |
| nmc|full|ecm|load|lora - persistence|10s | -0.0414 | -0.0492..-0.0343 |
| nmc|full|ecm|load|lora - persistence|100s | -0.3974 | -0.4609..-0.3373 |
| nmc|full|ecm|load|lora - persistence|300s | -0.9461 | -1.0794..-0.8193 |
| nmc|full|ecm|load|lora - physics (nominal ECM+thermal)|10s | -0.0039 | -0.0055..-0.0024 |
| nmc|full|ecm|load|lora - physics (nominal ECM+thermal)|100s | -0.1099 | -0.1598..-0.0454 |
| nmc|full|ecm|load|lora - physics (nominal ECM+thermal)|300s | -0.2083 | -0.3022..-0.0767 |
| nmc|full|ecm|load|lora - full|ecm|load|offline|10s | -0.0071 | -0.0102..-0.0031 |
| nmc|full|ecm|load|lora - full|ecm|load|offline|100s | -0.0568 | -0.0799..-0.0252 |
| nmc|full|ecm|load|lora - full|ecm|load|offline|300s | -0.1165 | -0.1742..-0.0470 |
| nmc|full|ecm|load|lora - full|raw|load|offline|10s | +0.0018 | -0.0006..+0.0044 |
| nmc|full|ecm|load|lora - full|raw|load|offline|100s | +0.0136 | -0.0065..+0.0332 |
| nmc|full|ecm|load|lora - full|raw|load|offline|300s | +0.0266 | -0.0150..+0.0682 |
| nmc|full|ecm|load|lora - gru|ecm|load|offline|10s | -0.0067 | -0.0100..-0.0026 |
| nmc|full|ecm|load|lora - gru|ecm|load|offline|100s | -0.0299 | -0.0428..-0.0136 |
| nmc|full|ecm|load|lora - gru|ecm|load|offline|300s | -0.0582 | -0.0995..-0.0043 |
| nmc|full|ecm|load|lora - itr|ecm|load|offline|10s | -0.0014 | -0.0039..+0.0010 |
| nmc|full|ecm|load|lora - itr|ecm|load|offline|100s | -0.0725 | -0.0972..-0.0488 |
| nmc|full|ecm|load|lora - itr|ecm|load|offline|300s | -0.2105 | -0.2748..-0.1440 |
| nmc|full|ecm|load|lora - full|ecm|none|offline|10s | -0.0109 | -0.0163..-0.0059 |
| nmc|full|ecm|load|lora - full|ecm|none|offline|100s | -0.1867 | -0.2293..-0.1469 |
| nmc|full|ecm|load|lora - full|ecm|none|offline|300s | -0.6182 | -0.7164..-0.5243 |
| nmc|full|ecm|load|lora - full|raw|load|lora|10s | +0.0025 | +0.0003..+0.0051 |
| nmc|full|ecm|load|lora - full|raw|load|lora|100s | +0.0270 | +0.0036..+0.0491 |
| nmc|full|ecm|load|lora - full|raw|load|lora|300s | +0.0501 | +0.0028..+0.0914 |
| nmc|full|ecm|load|offline - full|raw|load|offline|10s | +0.0089 | +0.0027..+0.0141 |
| nmc|full|ecm|load|offline - full|raw|load|offline|100s | +0.0704 | +0.0200..+0.1129 |
| nmc|full|ecm|load|offline - full|raw|load|offline|300s | +0.1431 | +0.0344..+0.2364 |
| nmc|full|ecm|load|offline - gru|ecm|load|offline|10s | +0.0003 | -0.0001..+0.0009 |
| nmc|full|ecm|load|offline - gru|ecm|load|offline|100s | +0.0269 | +0.0069..+0.0475 |
| nmc|full|ecm|load|offline - gru|ecm|load|offline|300s | +0.0583 | +0.0102..+0.1134 |
| nmc|full|ecm|load|offline - itr|ecm|load|offline|10s | +0.0057 | -0.0006..+0.0108 |
| nmc|full|ecm|load|offline - itr|ecm|load|offline|100s | -0.0156 | -0.0623..+0.0247 |
| nmc|full|ecm|load|offline - itr|ecm|load|offline|300s | -0.0940 | -0.2030..-0.0038 |
| nmc|full|raw|load|lora - full|raw|load|offline|10s | -0.0007 | -0.0011..-0.0003 |
| nmc|full|raw|load|lora - full|raw|load|offline|100s | -0.0134 | -0.0193..-0.0062 |
| nmc|full|raw|load|lora - full|raw|load|offline|300s | -0.0234 | -0.0449..+0.0028 |

## When does online LoRA help? 300 s RMSE (degC)

| chem / model | window | offline | LoRA |
|---|---|---|---|
| lco|full|ecm | first 10 min of a new cell | 0.2658 | 0.2390 |
| lco|full|ecm | rest | 0.3455 | 0.2899 |
| lco|full|raw | first 10 min of a new cell | 0.4342 | 0.4192 |
| lco|full|raw | rest | 0.2994 | 0.3078 |
| nmc|full|ecm | first 10 min of a new cell | 0.3736 | 0.3642 |
| nmc|full|ecm | rest | 0.4134 | 0.2841 |
| nmc|full|raw | first 10 min of a new cell | 0.2661 | 0.2877 |
| nmc|full|raw | rest | 0.2665 | 0.2376 |

## Per seed

| run | 10 s | 100 s | 300 s |
|---|---|---|---|
| lco|full|ecm|load|s0|offline | 0.0202 | 0.1270 | 0.3168 |
| lco|full|ecm|load|s1|offline | 0.0199 | 0.1288 | 0.3334 |
| lco|full|ecm|load|s2|offline | 0.0211 | 0.1405 | 0.3633 |
| lco|full|raw|load|s0|offline | 0.0174 | 0.1146 | 0.3166 |
| lco|full|raw|load|s1|offline | 0.0172 | 0.1158 | 0.3095 |
| lco|full|raw|load|s2|offline | 0.0164 | 0.1082 | 0.3202 |
| lco|gru|ecm|load|s0|offline | 0.0191 | 0.1189 | 0.3277 |
| lco|gru|ecm|load|s1|offline | 0.0199 | 0.1134 | 0.3207 |
| lco|gru|ecm|load|s2|offline | 0.0222 | 0.1087 | 0.2997 |
| lco|itr|ecm|load|s0|offline | 0.0213 | 0.2047 | 0.5768 |
| lco|itr|ecm|load|s1|offline | 0.0194 | 0.1983 | 0.5528 |
| lco|itr|ecm|load|s2|offline | 0.0200 | 0.1991 | 0.5655 |
| lco|full|ecm|none|s0|offline | 0.0259 | 0.4069 | 1.2394 |
| lco|full|ecm|load|s0|lora | 0.0166 | 0.0996 | 0.2713 |
| lco|full|ecm|load|s1|lora | 0.0166 | 0.0975 | 0.2854 |
| lco|full|ecm|load|s2|lora | 0.0165 | 0.1035 | 0.2983 |
| lco|full|raw|load|s0|lora | 0.0165 | 0.1060 | 0.3199 |
| lco|full|raw|load|s1|lora | 0.0165 | 0.1017 | 0.3093 |
| lco|full|raw|load|s2|lora | 0.0157 | 0.1057 | 0.3322 |
| nmc|full|ecm|load|s0|offline | 0.0251 | 0.1766 | 0.4158 |
| nmc|full|ecm|load|s1|offline | 0.0240 | 0.1631 | 0.4019 |
| nmc|full|ecm|load|s2|offline | 0.0207 | 0.1634 | 0.4110 |
| nmc|full|raw|load|s0|offline | 0.0148 | 0.0963 | 0.2695 |
| nmc|full|raw|load|s1|offline | 0.0147 | 0.0990 | 0.2741 |
| nmc|full|raw|load|s2|offline | 0.0138 | 0.0968 | 0.2555 |
| nmc|gru|ecm|load|s0|offline | 0.0200 | 0.1361 | 0.3609 |
| nmc|gru|ecm|load|s1|offline | 0.0248 | 0.1565 | 0.3773 |
| nmc|gru|ecm|load|s2|offline | 0.0241 | 0.1285 | 0.3124 |
| nmc|itr|ecm|load|s0|offline | 0.0176 | 0.1866 | 0.5121 |
| nmc|itr|ecm|load|s1|offline | 0.0183 | 0.1853 | 0.5111 |
| nmc|itr|ecm|load|s2|offline | 0.0171 | 0.1783 | 0.4872 |
| nmc|full|ecm|none|s0|offline | 0.0272 | 0.2977 | 0.9113 |
| nmc|full|ecm|load|s0|lora | 0.0168 | 0.1142 | 0.2835 |
| nmc|full|ecm|load|s1|lora | 0.0167 | 0.1093 | 0.2978 |
| nmc|full|ecm|load|s2|lora | 0.0154 | 0.1093 | 0.2977 |
| nmc|full|raw|load|s0|lora | 0.0139 | 0.0857 | 0.2475 |
| nmc|full|raw|load|s1|lora | 0.0144 | 0.0874 | 0.2479 |
| nmc|full|raw|load|s2|lora | 0.0130 | 0.0784 | 0.2334 |

Parameters: full|ecm: 146,533, full|raw: 146,533, gru|ecm: 32,837, itr|ecm: 117,836

## In-distribution check: 10 fresh UN-aged cells per chemistry (offline models, mean of 3 seeds)

| chem | model | 10 s | 100 s | 300 s |
|---|---|---|---|---|
| lco | persistence | 0.0708 | 0.6344 | 1.5774 |
| lco | physics (nominal ECM+thermal) | 0.0207 | 0.1359 | 0.3020 |
| lco | full|ecm|load|offline | 0.0137 | 0.0800 | 0.2442 |
| lco | full|raw|load|offline | 0.0153 | 0.0986 | 0.3170 |
| lco | gru|ecm|load|offline | 0.0132 | 0.0809 | 0.2631 |
| lco | itr|ecm|load|offline | 0.0197 | 0.2032 | 0.5866 |
| lco | ECM-iTGRU minus raw-signal, 10 s (95% CI over cells) | -0.0015 | -0.0021..-0.0010 | |
| lco | ECM-iTGRU minus raw-signal, 100 s (95% CI over cells) | -0.0186 | -0.0272..-0.0109 | |
| lco | ECM-iTGRU minus raw-signal, 300 s (95% CI over cells) | -0.0729 | -0.1077..-0.0376 | |
| nmc | persistence | 0.0457 | 0.3871 | 0.9177 |
| nmc | physics (nominal ECM+thermal) | 0.0167 | 0.0568 | 0.1214 |
| nmc | full|ecm|load|offline | 0.0117 | 0.0567 | 0.1448 |
| nmc | full|raw|load|offline | 0.0123 | 0.0656 | 0.1877 |
| nmc | gru|ecm|load|offline | 0.0103 | 0.0489 | 0.1407 |
| nmc | itr|ecm|load|offline | 0.0161 | 0.1358 | 0.3513 |
| nmc | ECM-iTGRU minus raw-signal, 10 s (95% CI over cells) | -0.0006 | -0.0012..+0.0000 | |
| nmc | ECM-iTGRU minus raw-signal, 100 s (95% CI over cells) | -0.0089 | -0.0166..-0.0008 | |
| nmc | ECM-iTGRU minus raw-signal, 300 s (95% CI over cells) | -0.0428 | -0.0690..-0.0203 | |
