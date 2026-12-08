#!/usr/bin/env bash
# Full pipeline on 2 CPUs: data (~4 min) -> 10 models in two queues (~45 min) -> evaluation -> simulation.
set -e
cd "$(dirname "$0")"
python train.py --run data
( for v in full occonly qaonly base nohist; do python train.py --variant $v --seed 0 --epochs 10; done ) > results/logs/queue_a.log 2>&1 &
( python train.py --variant full --seed 1 --epochs 10
  python train.py --variant nointer --seed 0 --epochs 10
  python train.py --variant occonly --seed 1 --epochs 10
  python train.py --variant qaonly --seed 1 --epochs 10
  python train.py --variant nointer --seed 1 --epochs 10 ) > results/logs/queue_b.log 2>&1 &
wait
python evaluate.py
python simulate.py --out assets/unicorn_simulation.gif --mp4 assets/unicorn_simulation.mp4
python make_diagram.py
