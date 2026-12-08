#!/usr/bin/env bash
# Full pipeline on 2 CPUs (~1.7 h): data -> 7 models in two queues -> evaluation -> simulation -> diagram -> tests
set -e
cd "$(dirname "$0")"
python train.py --run data
( python train.py --variant full --seed 0 --epochs 6 && python train.py --variant nolc --seed 0 --epochs 6 \
  && python train.py --variant cam --seed 0 --epochs 6 && python train.py --variant dense_cam --seed 0 --epochs 6 ) &
( python train.py --variant dense --seed 0 --epochs 6 && python train.py --variant nolc --seed 1 --epochs 6 \
  && python train.py --variant full --seed 1 --epochs 6 ) &
wait
python evaluate.py
python simulate.py --out assets/evogauss_simulation.gif --mp4 assets/evogauss_simulation.mp4
python make_diagram.py
pytest -q tests
