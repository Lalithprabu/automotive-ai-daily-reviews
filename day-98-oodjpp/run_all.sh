#!/usr/bin/env bash
# Full pipeline on 2 CPUs: data -> 6 models in two 1-thread queues -> closed-loop tests -> report -> clip -> diagram -> tests
set -e
cd "$(dirname "$0")"
python train.py --run data
( python train.py --run model --family aug --seed 0 && python train.py --run model --family real --seed 1 && python train.py --run model --family aug --seed 2 ) > results/logs/queue1.txt 2>&1 &
( python train.py --run model --family real --seed 0 && python train.py --run model --family aug --seed 1 && python train.py --run model --family real --seed 2 ) > results/logs/queue2.txt 2>&1 &
wait
( python evaluate.py --part test --seed 0 && python evaluate.py --part test --seed 2 ) > results/logs/test_q1.txt 2>&1 &
python evaluate.py --part test --seed 1 > results/logs/test_q2.txt 2>&1
wait
python evaluate.py --part report
python simulate.py --out assets/oodjpp_simulation.gif --mp4 assets/oodjpp_simulation.mp4
python make_diagram.py
pytest -q tests
