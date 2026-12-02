# Results (synthetic 125 m section; 64 held-out episodes x 24 followers per world; mean of 3 seeds)

Training signal: entry/exit timestamps (sigma 0.05 s) + probe GPS at 1 Hz (sigma 0.5 m) only.

## World A: first-order FTL, homogeneous drivers, 48 training episodes

| Model | MMPE (m) | 95% CI | p90 vehicle max err (m) | exit MAE (s) | FD RMSE vs truth (m/s) | admissible | overlaps / seed | neg-speed steps / seed |
|---|---|---|---|---|---|---|---|---|
| Greenshields (parametric) | 25.50 | 23.78..27.21 | 38.47 | 2.39 | 2.15 | 3/3 | 0 | 0 |
| Unconstrained MLP NODE | 5.55 | 5.16..5.94 | 10.84 | 0.25 | 0.74 | 0/3 | 0 | 0 |
| PC-NODE, no regime change | 3.11 | 2.99..3.24 | 4.04 | 0.13 | 0.40 | 3/3 | 0 | 0 |
| PC-NODE (constrained, learned regime) | 2.99 | 2.91..3.08 | 3.86 | 0.10 | 0.52 | 3/3 | 0 | 0 |

## World A: first-order FTL, homogeneous drivers, 6 training episodes

| Model | MMPE (m) | 95% CI | p90 vehicle max err (m) | exit MAE (s) | FD RMSE vs truth (m/s) | admissible | overlaps / seed | neg-speed steps / seed |
|---|---|---|---|---|---|---|---|---|
| Greenshields (parametric) | 28.38 | 26.86..29.93 | 47.35 | 2.78 | 1.95 | 3/3 | 0 | 0 |
| Unconstrained MLP NODE | 6.38 | 5.87..6.91 | 12.94 | 0.31 | 1.06 | 0/3 | 0 | 1 |
| PC-NODE, no regime change | 3.52 | 3.41..3.65 | 5.14 | 0.21 | 0.37 | 3/3 | 0 | 0 |
| PC-NODE (constrained, learned regime) | 3.20 | 3.11..3.31 | 4.13 | 0.19 | 0.52 | 3/3 | 0 | 0 |

Reference, World A: first-order FTL, homogeneous drivers: the TRUE V* (world A relation) in the same Neural ODE: MMPE 2.93 m, exit MAE 0.06 s, overlaps 0.

## World B: second-order relaxation, heterogeneous drivers, 48 training episodes

| Model | MMPE (m) | 95% CI | p90 vehicle max err (m) | exit MAE (s) | FD RMSE vs truth (m/s) | admissible | overlaps / seed | neg-speed steps / seed |
|---|---|---|---|---|---|---|---|---|
| Greenshields (parametric) | 24.09 | 22.16..26.14 | 39.08 | 2.42 | 1.39 | 3/3 | 0 | 0 |
| Unconstrained MLP NODE | 10.96 | 10.01..12.01 | 22.49 | 0.86 | 0.46 | 2/3 | 0 | 0 |
| PC-NODE, no regime change | 10.20 | 9.14..11.37 | 20.49 | 0.83 | 0.50 | 3/3 | 0 | 0 |
| PC-NODE (constrained, learned regime) | 10.02 | 8.89..11.24 | 20.63 | 0.82 | 0.61 | 3/3 | 0 | 0 |

Reference, World B: second-order relaxation, heterogeneous drivers: the TRUE V* (world A relation) in the same Neural ODE: MMPE 16.42 m, exit MAE 1.15 s, overlaps 0.

## World C: second-order relaxation, homogeneous drivers, 48 training episodes

| Model | MMPE (m) | 95% CI | p90 vehicle max err (m) | exit MAE (s) | FD RMSE vs truth (m/s) | admissible | overlaps / seed | neg-speed steps / seed |
|---|---|---|---|---|---|---|---|---|
| Unconstrained MLP NODE | 12.47 | 11.26..13.72 | 27.09 | 1.02 | 0.84 | 2/3 | 0 | 0 |
| PC-NODE (constrained, learned regime) | 10.65 | 9.05..12.30 | 27.65 | 0.95 | 0.51 | 3/3 | 109 | 0 |

Reference, World C: second-order relaxation, homogeneous drivers: the TRUE V* (world A relation) in the same Neural ODE: MMPE 10.90 m, exit MAE 0.95 s, overlaps 0.

## Paired MMPE differences (95% CI)

| a - b | delta (m) | CI |
|---|---|---|
| first|pcnode|n48 - mlp | -2.56 | -2.97..-2.14 |
| first|pcnode|n48 - greenshields | -22.51 | -24.23..-20.79 |
| first|pcnode|n48 - pcnode_noregime | -0.12 | -0.24..-0.01 |
| first|pcnode|n6 - mlp | -3.18 | -3.72..-2.63 |
| first|pcnode|n6 - greenshields | -25.17 | -26.74..-23.64 |
| first|pcnode|n6 - pcnode_noregime | -0.32 | -0.45..-0.18 |
| second|pcnode|n48 - mlp | -0.94 | -1.30..-0.57 |
| second|pcnode|n48 - greenshields | -14.07 | -15.34..-12.85 |
| second|pcnode|n48 - pcnode_noregime | -0.18 | -0.29..-0.06 |
| second_h|pcnode|n48 - mlp | -1.81 | -2.33..-1.28 |

## Admissibility per seed (V on [0, 1/4.5 m])

| run | seed | V(0) | min V | V(true jam 1/7) | V(1/4.5) | increasing share | admissible |
|---|---|---|---|---|---|---|---|
| first|greenshields|n48 | 0 | 15.38 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|greenshields|n48 | 1 | 15.38 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|greenshields|n48 | 2 | 15.38 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|mlp|n48 | 0 | 16.82 | -0.29 | 0.15 | -0.29 | 0.00 | False |
| first|mlp|n48 | 1 | 16.95 | -0.41 | 0.08 | -0.41 | 0.00 | False |
| first|mlp|n48 | 2 | 17.24 | -0.32 | 0.18 | -0.32 | 0.00 | False |
| first|pcnode_noregime|n48 | 0 | 14.99 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode_noregime|n48 | 1 | 15.06 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode_noregime|n48 | 2 | 15.02 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode|n48 | 0 | 14.79 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode|n48 | 1 | 14.76 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode|n48 | 2 | 14.77 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|greenshields|n6 | 0 | 15.07 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|greenshields|n6 | 1 | 14.92 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|greenshields|n6 | 2 | 15.66 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|mlp|n6 | 0 | 17.41 | -0.49 | 0.03 | -0.49 | 0.00 | False |
| first|mlp|n6 | 1 | 19.44 | -0.82 | 0.03 | -0.82 | 0.00 | False |
| first|mlp|n6 | 2 | 17.10 | -0.46 | 0.12 | -0.46 | 0.00 | False |
| first|pcnode_noregime|n6 | 0 | 14.90 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode_noregime|n6 | 1 | 14.48 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode_noregime|n6 | 2 | 15.19 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode|n6 | 0 | 14.59 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode|n6 | 1 | 14.22 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| first|pcnode|n6 | 2 | 14.88 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|greenshields|n48 | 0 | 15.24 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|greenshields|n48 | 1 | 15.24 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|greenshields|n48 | 2 | 15.24 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|mlp|n48 | 0 | 15.34 | 0.06 | 0.68 | 0.06 | 0.00 | True |
| second|mlp|n48 | 1 | 15.14 | -0.01 | 0.67 | -0.01 | 0.00 | False |
| second|mlp|n48 | 2 | 15.43 | 0.05 | 0.69 | 0.05 | 0.00 | True |
| second|pcnode_noregime|n48 | 0 | 14.27 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|pcnode_noregime|n48 | 1 | 14.34 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|pcnode_noregime|n48 | 2 | 14.33 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|pcnode|n48 | 0 | 13.97 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|pcnode|n48 | 1 | 13.97 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second|pcnode|n48 | 2 | 13.97 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second_h|mlp|n48 | 0 | 17.13 | 0.05 | 1.02 | 0.05 | 0.00 | True |
| second_h|mlp|n48 | 1 | 17.06 | -0.00 | 1.03 | -0.00 | 0.00 | False |
| second_h|mlp|n48 | 2 | 17.06 | 0.06 | 1.02 | 0.06 | 0.00 | True |
| second_h|pcnode|n48 | 0 | 15.05 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second_h|pcnode|n48 | 1 | 15.06 | 0.00 | 0.00 | 0.00 | 0.00 | True |
| second_h|pcnode|n48 | 2 | 15.09 | 0.00 | 0.00 | 0.00 | 0.00 | True |

## Learned parameters per seed

| run | params |
|---|---|
| first|greenshields|n48 | vmax=15.38, s_jam=7.13, s_c=-; vmax=15.38, s_jam=7.13, s_c=-; vmax=15.38, s_jam=7.13, s_c=- |
| first|mlp|n48 | ; ;  |
| first|pcnode_noregime|n48 | vmax=14.99, s_jam=8.87, s_c=-; vmax=15.06, s_jam=8.99, s_c=-; vmax=15.02, s_jam=8.86, s_c=- |
| first|pcnode|n48 | vmax=14.79, s_jam=9.40, s_c=28.53; vmax=14.76, s_jam=9.39, s_c=28.57; vmax=14.77, s_jam=9.39, s_c=28.53 |
| first|greenshields|n6 | vmax=15.07, s_jam=7.22, s_c=-; vmax=14.92, s_jam=8.51, s_c=-; vmax=15.66, s_jam=7.25, s_c=- |
| first|mlp|n6 | ; ;  |
| first|pcnode_noregime|n6 | vmax=14.90, s_jam=8.91, s_c=-; vmax=14.48, s_jam=8.31, s_c=-; vmax=15.19, s_jam=8.58, s_c=- |
| first|pcnode|n6 | vmax=14.59, s_jam=9.09, s_c=27.95; vmax=14.22, s_jam=8.61, s_c=27.68; vmax=14.88, s_jam=9.43, s_c=28.57 |
| second|greenshields|n48 | vmax=15.24, s_jam=7.65, s_c=-; vmax=15.24, s_jam=7.65, s_c=-; vmax=15.24, s_jam=7.65, s_c=- |
| second|mlp|n48 | ; ;  |
| second|pcnode_noregime|n48 | vmax=14.27, s_jam=8.73, s_c=-; vmax=14.34, s_jam=8.77, s_c=-; vmax=14.33, s_jam=8.72, s_c=- |
| second|pcnode|n48 | vmax=13.97, s_jam=9.19, s_c=29.68; vmax=13.97, s_jam=9.16, s_c=29.71; vmax=13.97, s_jam=9.19, s_c=29.61 |
| second_h|mlp|n48 | ; ;  |
| second_h|pcnode|n48 | vmax=15.05, s_jam=9.46, s_c=30.74; vmax=15.06, s_jam=9.37, s_c=30.88; vmax=15.09, s_jam=9.41, s_c=30.85 |

Truth (world A): vmax 15 m/s, jam spacing 7 m, critical spacing 29.5 m.
