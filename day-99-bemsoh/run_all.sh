#!/usr/bin/env bash
# Full pipeline on 2 CPU cores: data (~5 s) -> 18 models in two queues (~40 min) -> evaluation -> clip -> diagrams -> tests
set -euo pipefail
cd "$(dirname "$0")"
python train.py --run data
(for v in bem_evid bem_point; do for s in 0 1 2; do python train.py --run model --variant $v --seed $s; done; done) > results/logs/queueA.txt 2>&1 &
(for v in bem_uni_evid bem_gauss lstm cnn; do for s in 0 1 2; do python train.py --run model --variant $v --seed $s; done; done) > results/logs/queueB.txt 2>&1 &
wait
python evaluate.py
python simulate.py --out assets/bemsoh_simulation.gif --mp4 assets/bemsoh_simulation.mp4
python make_diagram.py
python -m pytest -q tests
