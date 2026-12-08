#!/bin/sh
# Low-label experiment: 10 % of the training pedestrians (400 of 4000), 2 seeds.
cd "$(dirname "$0")"
(for s in 0 1; do python train.py --run glance --cues all --frac 0.1 --epochs 30 --seed $s; done
 for s in 0 1; do python train.py --run geo --pose 0 --frac 0.1 --epochs 60 --seed $s; done) > results/logs/lowlabel_a.log 2>&1 &
(for s in 0 1; do python train.py --run scratch --frac 0.1 --epochs 40 --seed $s; done
 for s in 0 1; do python train.py --run glance --cues none --frac 0.1 --epochs 30 --seed $s; done) > results/logs/lowlabel_b.log 2>&1 &
wait
