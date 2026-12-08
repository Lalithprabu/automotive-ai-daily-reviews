# Results (synthetic driving snapshots; test: 4,000 held-out scenes, K = 16 samples = 2 halves of 8)

## VLA-lite (autoregressive tokens)

| metric | vla_s0 | vla_s1 | mean |
|---|---|---|---|
| ADE front only (m) | 1.465 | 1.463 | **1.464** |
| ADE all 4 cameras (m) | 1.080 | 1.050 | **1.065** |
| ADE front+tele (m) | 1.433 | 1.419 | **1.426** |
| ADE front+sides (m) | 1.160 | 1.118 | **1.139** |
| FDE@3s front / all (m) | 3.01 / 2.23 | 3.00 / 2.17 | |
| rho(dispersion, error), front | 0.427 | 0.436 | **0.432** |
| rho(own uncertainty, error), front | 0.389 | 0.399 | **0.394** |
| camera gain Q1 (m) | 0.070 | 0.045 | **0.057** |
| camera gain Q4 (m) | 1.130 | 1.241 | **1.185** |
| LOOK: camera-on rate | 0.285 | 0.286 | **0.286** |
| LOOK: benefit captured (dispersion) | 0.770 | 0.782 | **0.776** |
| LOOK: benefit captured (own unc.) | 0.704 | 0.689 | **0.697** |
| LOOK: benefit captured (random) | 0.330 | 0.306 | **0.318** |
| LOOK: benefit captured (oracle 30 %) | 1.488 | 1.403 | **1.446** |
| WAIT: oracle gap closed (dispersion) | 0.621 | 0.651 | **0.636** |
| WAIT: oracle gap closed (own unc.) | 0.485 | 0.510 | **0.498** |
| late gap closed by tele | 0.078 | 0.116 | **0.097** |
| late gap closed by sides | 0.760 | 0.843 | **0.802** |
| audit: rho same-half | 0.472 | 0.446 | **0.459** |
| audit: rho shuffled scenes | 0.020 | 0.003 | **0.011** |
| audit: partial rho | speed, #visible | 0.360 | 0.373 | **0.367** |

* vla_s0: rho CI 0.399..0.454; own CI 0.360..0.416; disp - own CI +0.011..+0.065; captured CI 0.716..0.822; defer CI 0.580..0.656; gain by quartile +0.07 / +0.08 / +0.26 / +1.13; dose {"tele": 0.078, "left": 0.327, "right": 0.375, "sides": 0.76, "all": 1.0}; rho by half size {'2': 0.24756954639005022, '4': 0.3844297370316488, '8': 0.4272701156506888}; by scenario cmd_lane_change n=1612 F 1.67 A 1.12 on 0.39; yield_ n=850 F 2.17 A 1.55 on 0.53; lead_brake n=755 F 1.42 A 0.99 on 0.29; ped_stop n=299 F 1.66 A 1.31 on 0.29; none n=1355 F 1.14 A 0.91 on 0.12
* vla_s1: rho CI 0.410..0.462; own CI 0.371..0.429; disp - own CI +0.009..+0.065; captured CI 0.735..0.819; defer CI 0.607..0.687; gain by quartile +0.04 / +0.12 / +0.24 / +1.24; dose {"tele": 0.116, "left": 0.413, "right": 0.352, "sides": 0.843, "all": 1.0}; rho by half size {'2': 0.2611795947245577, '4': 0.3983834655548377, '8': 0.43614460376750913}; by scenario cmd_lane_change n=1612 F 1.64 A 1.09 on 0.41; yield_ n=850 F 2.20 A 1.52 on 0.54; lead_brake n=755 F 1.38 A 0.92 on 0.30; ped_stop n=299 F 1.61 A 1.26 on 0.33; none n=1355 F 1.15 A 0.89 on 0.11

## TruncDiff-lite (anchors + truncated denoising)

| metric | diff_s0 | diff_s1 | mean |
|---|---|---|---|
| ADE front only (m) | 1.392 | 1.375 | **1.384** |
| ADE all 4 cameras (m) | 0.999 | 1.000 | **1.000** |
| ADE front+tele (m) | 1.337 | 1.327 | **1.332** |
| ADE front+sides (m) | 1.053 | 1.052 | **1.052** |
| FDE@3s front / all (m) | 2.94 / 2.12 | 2.89 / 2.12 | |
| rho(dispersion, error), front | 0.548 | 0.546 | **0.547** |
| rho(own uncertainty, error), front | 0.418 | 0.394 | **0.406** |
| camera gain Q1 (m) | 0.044 | 0.036 | **0.040** |
| camera gain Q4 (m) | 1.141 | 1.139 | **1.140** |
| LOOK: camera-on rate | 0.295 | 0.281 | **0.288** |
| LOOK: benefit captured (dispersion) | 0.780 | 0.778 | **0.779** |
| LOOK: benefit captured (own unc.) | 0.613 | 0.577 | **0.595** |
| LOOK: benefit captured (random) | 0.302 | 0.296 | **0.299** |
| LOOK: benefit captured (oracle 30 %) | 1.296 | 1.327 | **1.312** |
| WAIT: oracle gap closed (dispersion) | 0.707 | 0.703 | **0.705** |
| WAIT: oracle gap closed (own unc.) | 0.591 | 0.565 | **0.578** |
| late gap closed by tele | 0.169 | 0.152 | **0.160** |
| late gap closed by sides | 0.838 | 0.832 | **0.835** |
| audit: rho same-half | 0.554 | 0.554 | **0.554** |
| audit: rho shuffled scenes | 0.005 | 0.014 | **0.009** |
| audit: partial rho | speed, #visible | 0.515 | 0.508 | **0.512** |

* diff_s0: rho CI 0.527..0.571; own CI 0.389..0.442; disp - own CI +0.103..+0.159; captured CI 0.742..0.817; defer CI 0.686..0.723; gain by quartile +0.04 / +0.10 / +0.29 / +1.14; dose {"tele": 0.169, "left": 0.426, "right": 0.382, "sides": 0.838, "all": 1.0}; rho by half size {'2': 0.42676071805630367, '4': 0.5166110051874039, '8': 0.5480745488116002}; by scenario cmd_lane_change n=1612 F 1.55 A 1.02 on 0.43; yield_ n=850 F 2.36 A 1.54 on 0.56; lead_brake n=755 F 1.23 A 0.85 on 0.25; ped_stop n=299 F 1.74 A 1.32 on 0.41; none n=1355 F 1.00 A 0.81 on 0.11
* diff_s1: rho CI 0.524..0.570; own CI 0.367..0.421; disp - own CI +0.124..+0.181; captured CI 0.741..0.817; defer CI 0.680..0.722; gain by quartile +0.04 / +0.08 / +0.24 / +1.14; dose {"tele": 0.152, "left": 0.378, "right": 0.397, "sides": 0.832, "all": 1.0}; rho by half size {'2': 0.42019698809450845, '4': 0.5116709341284179, '8': 0.5462593635418161}; by scenario cmd_lane_change n=1612 F 1.53 A 1.04 on 0.40; yield_ n=850 F 2.23 A 1.46 on 0.52; lead_brake n=755 F 1.28 A 0.90 on 0.27; ped_stop n=299 F 1.59 A 1.29 on 0.40; none n=1355 F 1.01 A 0.82 on 0.11

Constant-velocity reference ADE: 3.69 m.

*Paper (abstract, 10B driving VLA, forward camera, 768 held-out scenes):* rho = +0.33; camera gain +0.58 -> +1.49 m across dispersion quartiles; 30 % camera-on captures 43 % of the benefit; deferral closes 43 % of the oracle risk-coverage gap; tele closes 86 % and two side cameras 34 % of the late-horizon gap.
