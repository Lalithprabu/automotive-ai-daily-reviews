#!/usr/bin/env bash
# Full pipeline on 2 CPUs (~15 min): data -> 6 models -> tune / test -> report -> clip -> diagram -> tests
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs results/ckpt assets
python train.py --run data
q() { for s in 0 1 2; do python train.py --run model --seed $s --family "$1" > results/logs/train_$1_seed$s.txt 2>&1; done; }
q joint & q marginal & wait
e() { for s in 0 1 2; do python evaluate.py --part tune --seed $s --family "$1" > results/logs/tune_$1_$s.txt 2>&1
                         python evaluate.py --part test --seed $s --family "$1" > results/logs/test_$1_$s.txt 2>&1; done; }
e joint & e marginal & wait
python evaluate.py --part report
python simulate.py --out assets/pamr_simulation.gif --mp4 assets/pamr_simulation.mp4
python make_diagram.py
python -m pytest -q tests
