#!/usr/bin/env bash
# Full pipeline on 2 CPUs (~45 min): data -> 4 planners in two queues -> evaluation -> clip -> diagram -> tests
set -e
cd "$(dirname "$0")"
python train.py --run data
(python train.py --model vla --seed 0 --epochs 24 && python train.py --model diff --seed 0 --epochs 30) &
(python train.py --model vla --seed 1 --epochs 24 && python train.py --model diff --seed 1 --epochs 30) &
wait
python evaluate.py
python simulate.py --out assets/lookorwait_simulation.gif --mp4 assets/lookorwait_simulation.mp4
python make_diagram.py
python -m pytest -q tests
