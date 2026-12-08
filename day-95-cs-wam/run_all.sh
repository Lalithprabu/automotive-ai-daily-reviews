#!/usr/bin/env bash
# Full pipeline on 2 CPUs (~25 min): data -> 3 world models -> open loop -> closed loop -> latency -> report -> clip
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs results/ckpt assets data
python train.py --run data
(python train.py --seed 0 && python train.py --seed 2) > results/logs/train_q1.log 2>&1 &
python train.py --seed 1 > results/logs/train_q2.log 2>&1
wait
(python evaluate.py --part closed --seed 0 && python evaluate.py --part open) > results/logs/eval_q1.log 2>&1 &
(python evaluate.py --part closed --seed 1 && python evaluate.py --part closed --seed 2) > results/logs/eval_q2.log 2>&1
wait
python evaluate.py --part latency          # run alone: timings are sensitive to CPU contention
python evaluate.py --part report
python simulate.py --out assets/cswam_simulation.gif --mp4 assets/cswam_simulation.mp4
python make_diagram.py
python -m pytest -q tests
