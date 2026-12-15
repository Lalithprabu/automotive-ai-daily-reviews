# Results (toy scene-level conformal BEV boxes)

beta = 0.9 (fraction of a scene's detected objects that must be inside their expanded box), alpha = 0.1 (target: >= 90 % of scenes meet beta). Object-level / hierarchical CP target 90% object coverage. Each cell: mean over 3 detector seeds x 50 calibration draws of 750 scenes; test = 2,000 scenes, ~19.5 k detected objects.


## Detector S (17,895 params)

| calibrator | scaling | q | scenes meeting beta | (fog) | object coverage | median area ratio | (cars) | (pedestrians) | median margin long / lat (m) |
|---|---|---|---|---|---|---|---|---|---|
| object | unscaled | 1.037 | 63.0 % | 20.3 % | 90.7 % | 3.067 | 3.062 | 15.64 | 1.04 / 1.04 |
| object | iso | 1.112 | 61.8 % | 32.5 % | 90.5 % | 2.824 | 2.388 | 6.81 | 0.72 / 0.72 |
| object | axis | 1.221 | 61.2 % | 28.2 % | 90.4 % | 2.640 | 2.321 | 6.45 | 0.77 / 0.64 |
| hier | unscaled | 1.086 | 65.8 % | 24.1 % | 91.5 % | 3.190 | 3.185 | 16.76 | 1.09 / 1.09 |
| hier | iso | 1.128 | 63.1 % | 34.4 % | 90.9 % | 2.858 | 2.413 | 6.94 | 0.73 / 0.73 |
| hier | axis | 1.239 | 62.6 % | 29.4 % | 90.8 % | 2.670 | 2.345 | 6.57 | 0.78 / 0.65 |
| scene | unscaled | 1.973 | 91.5 % | 78.7 % | 97.8 % | 5.812 | 5.798 | 43.90 | 1.97 / 1.97 |
| scene | iso | 1.668 | 90.8 % | 79.5 % | 97.7 % | 4.044 | 3.282 | 11.66 | 1.08 / 1.08 |
| scene | axis | 1.819 | 90.6 % | 76.2 % | 97.7 % | 3.706 | 3.153 | 10.84 | 1.14 / 0.95 |
| object_matched | unscaled | 1.999 | 91.7 % | 79.3 % | 97.9 % | 5.899 | 5.884 | 44.88 | 2.00 / 2.00 |
| object_matched | iso | 1.678 | 91.0 % | 79.9 % | 97.7 % | 4.068 | 3.300 | 11.76 | 1.09 / 1.09 |
| object_matched | axis | 1.837 | 91.0 % | 77.1 % | 97.8 % | 3.741 | 3.181 | 10.99 | 1.15 / 0.96 |

beta = 0.8: scenes meeting it, object CP per-axis 82.1 % vs scene CP per-axis 91.6 %; median area ratio scene CP per-axis 2.966 vs unscaled 3.758

Diagnostics (test, mean over seeds):

* centre error 0.400 m (proposal 1.153 m); axis excess mean long 0.336 / lat 0.328 m, P90 0.836 / 0.709 m
* learned sigma (long, lat) by class: car (0.75, 0.64), truck (2.03, 0.93), cyclist (0.56, 0.50), pedestrian (0.53, 0.42)
* learned sigma by condition: clear (0.72, 0.53), rain (0.89, 0.67), fog (1.18, 0.91)
* share of object-level misses in the worst 10 % of scenes: 30.7 % (if misses were spread at random: 23.9 %)
* refiner latency, one scene of 10 objects, 1 CPU thread: 0.28 ms


## Detector L (170,599 params)

| calibrator | scaling | q | scenes meeting beta | (fog) | object coverage | median area ratio | (cars) | (pedestrians) | median margin long / lat (m) |
|---|---|---|---|---|---|---|---|---|---|
| object | unscaled | 0.977 | 63.1 % | 19.9 % | 90.7 % | 2.922 | 2.916 | 14.24 | 0.98 / 0.98 |
| object | iso | 1.110 | 59.3 % | 45.1 % | 90.3 % | 2.661 | 2.189 | 4.59 | 0.64 / 0.64 |
| object | axis | 1.231 | 59.4 % | 41.5 % | 90.3 % | 2.410 | 2.073 | 4.55 | 0.69 / 0.51 |
| hier | unscaled | 1.026 | 65.8 % | 23.2 % | 91.5 % | 3.043 | 3.036 | 15.31 | 1.03 / 1.03 |
| hier | iso | 1.123 | 60.6 % | 46.9 % | 90.6 % | 2.684 | 2.205 | 4.64 | 0.65 / 0.65 |
| hier | axis | 1.245 | 60.6 % | 42.7 % | 90.6 % | 2.430 | 2.088 | 4.60 | 0.70 / 0.52 |
| scene | unscaled | 1.858 | 90.5 % | 74.6 % | 97.7 % | 5.434 | 5.419 | 39.40 | 1.86 / 1.86 |
| scene | iso | 1.626 | 91.0 % | 85.6 % | 97.7 % | 3.669 | 2.879 | 7.15 | 0.94 / 0.94 |
| scene | axis | 1.764 | 90.8 % | 83.1 % | 97.7 % | 3.198 | 2.651 | 6.88 | 1.00 / 0.74 |
| object_matched | unscaled | 1.893 | 90.9 % | 75.9 % | 97.8 % | 5.546 | 5.531 | 40.63 | 1.89 / 1.89 |
| object_matched | iso | 1.637 | 91.3 % | 86.0 % | 97.7 % | 3.692 | 2.894 | 7.21 | 0.94 / 0.94 |
| object_matched | axis | 1.779 | 91.1 % | 83.5 % | 97.7 % | 3.221 | 2.668 | 6.95 | 1.00 / 0.74 |

beta = 0.8: scenes meeting it, object CP per-axis 84.0 % vs scene CP per-axis 90.0 %; median area ratio scene CP per-axis 2.559 vs unscaled 3.649

Diagnostics (test, mean over seeds):

* centre error 0.369 m (proposal 1.153 m); axis excess mean long 0.322 / lat 0.286 m, P90 0.784 / 0.640 m
* learned sigma (long, lat) by class: car (0.69, 0.55), truck (2.00, 0.76), cyclist (0.48, 0.41), pedestrian (0.43, 0.34)
* learned sigma by condition: clear (0.62, 0.38), rain (0.87, 0.62), fog (1.16, 0.89)
* share of object-level misses in the worst 10 % of scenes: 25.9 % (if misses were spread at random: 23.9 %)
* refiner latency, one scene of 10 objects, 1 CPU thread: 1.03 ms

