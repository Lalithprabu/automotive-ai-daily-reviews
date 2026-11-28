#!/usr/bin/env bash
# Training queue used here: 2 parallel CPU queues, 1 thread each (2-CPU machine).
set -e
python train.py --run estimator --threads 2
q1() { for s in 0 1 2; do for r in clean curr est_ad; do python train.py --run $r --seed $s; done; done; }
q2() { for s in 0 1 2; do for r in obsbridge est; do python train.py --run $r --seed $s; done; done; }
q1 > results/logs/q1.txt 2>&1 &
q2 > results/logs/q2.txt 2>&1 &
wait
