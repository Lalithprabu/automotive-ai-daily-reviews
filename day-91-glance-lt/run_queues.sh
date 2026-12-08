#!/bin/sh
# All crossing models in two CPU queues (after `python train.py --run data` and `--run pretrain`).
cd "$(dirname "$0")"
mkdir -p results/logs
(
  for s in 0 1 2; do python train.py --run glance --cues all --seed $s; done
  for c in head waiting movement place; do python train.py --run glance --cues=-$c --seed 0; done
  for s in 0 1 2; do python train.py --run geo --pose 0 --seed $s; done
) > results/logs/queue_a.log 2>&1 &
(
  for s in 0 1 2; do python train.py --run glance --cues none --seed $s; done
  for c in light others ego; do python train.py --run glance --cues=-$c --seed 0; done
  for s in 0 1 2; do python train.py --run geo --pose 1 --seed $s; done
  python train.py --run scratch --seed 0
) > results/logs/queue_b.log 2>&1 &
wait
