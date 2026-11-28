# Results (synthetic; 2000 held-out scenes, 9856 agents; K = 20)

Visible history steps: 64.6%. Heavily corrupted agents: 57.0%. Frozen estimator error: mean 0.284 m over the history, 0.437 m at the last step (heavy 0.606 / light 0.212).

| Configuration | seeds | params | minADE@20 | minFDE@20 | heavy ADE | heavy FDE | light ADE | light FDE |
|---|---|---|---|---|---|---|---|---|
| trained on clean history (impute, then forecast) | 3 | 195,896 | 1.169 ± 0.004 | 1.493 ± 0.010 | 1.375 | 1.693 | 0.897 | 1.226 |
| trained on estimated history | 3 | 195,896 | 0.898 ± 0.001 | 1.189 ± 0.002 | 1.014 | 1.295 | 0.744 | 1.048 |
| agent-wise curriculum, no adapter | 3 | 195,896 | 0.899 ± 0.004 | 1.188 ± 0.007 | 1.018 | 1.297 | 0.742 | 1.042 |
| estimated history + adapter (no curriculum) | 3 | 223,864 | 0.878 ± 0.003 | 1.173 ± 0.002 | 0.988 | 1.268 | 0.731 | 1.047 |
| curriculum + geometry adapter (ObsBridge-style) | 3 | 223,864 | 0.878 ± 0.000 | 1.171 ± 0.002 | 0.990 | 1.269 | 0.728 | 1.041 |
| ORACLE: clean model, clean history | 3 | 195,896 | 0.506 ± 0.003 | 0.858 ± 0.003 | 0.513 | 0.869 | 0.496 | 0.843 |

± = std of the per-seed means.

## Paired differences (seed-averaged per agent), 95% CI by scene bootstrap
| Comparison | diff (m) | relative | CI |
|---|---|---|---|
| obsbridge - clean: ade | -0.2917 | -25.0% | -0.3029 .. -0.2806 |
| obsbridge - clean: fde | -0.3217 | -21.5% | -0.3392 .. -0.3062 |
| obsbridge - curr: ade | -0.0217 | -2.4% | -0.0256 .. -0.0180 |
| obsbridge - curr: fde | -0.0165 | -1.4% | -0.0230 .. -0.0107 |
| obsbridge - est_ad: ade | -0.0002 | -0.0% | -0.0029 .. +0.0023 |
| obsbridge - est_ad: fde | -0.0017 | -0.1% | -0.0069 .. +0.0032 |
| curr - est: ade | +0.0012 | +0.1% | -0.0016 .. +0.0038 |
| curr - est: fde | -0.0010 | -0.1% | -0.0058 .. +0.0042 |
| est - clean: ade | -0.2713 | -23.2% | -0.2818 .. -0.2600 |
| est - clean: fde | -0.3041 | -20.4% | -0.3207 .. -0.2888 |
| est_ad - est: ade | -0.0203 | -2.3% | -0.0248 .. -0.0158 |
| est_ad - est: fde | -0.0159 | -1.3% | -0.0229 .. -0.0091 |

## Per seed
| run | seed | minADE | minFDE |
|---|---|---|---|
| clean | 0 | 1.164 | 1.481 |
| clean | 1 | 1.175 | 1.504 |
| clean | 2 | 1.169 | 1.494 |
| est | 0 | 0.899 | 1.191 |
| est | 1 | 0.897 | 1.188 |
| est | 2 | 0.898 | 1.187 |
| curr | 0 | 0.896 | 1.180 |
| curr | 1 | 0.897 | 1.186 |
| curr | 2 | 0.905 | 1.196 |
| est_ad | 0 | 0.882 | 1.176 |
| est_ad | 1 | 0.877 | 1.170 |
| est_ad | 2 | 0.875 | 1.172 |
| obsbridge | 0 | 0.878 | 1.168 |
| obsbridge | 1 | 0.877 | 1.172 |
| obsbridge | 2 | 0.878 | 1.173 |
| oracle | 0 | 0.509 | 0.858 |
| oracle | 1 | 0.503 | 0.855 |
| oracle | 2 | 0.506 | 0.861 |
