#!/bin/bash
# The two queues used here (2 CPUs, one thread each). ~55 min wall time.
cd "$(dirname "$0")"
S=4000
( for s in 0 1 2; do python train.py --run proj --loss overlap --views both --seed $s --steps $S; done
  for s in 0 1 2; do python train.py --run fc --hist proj --seed $s --steps $S; done
  for s in 0 1 2; do python train.py --run fc --hist gt --seed $s --steps $S; done ) > results/logs/lane1.txt 2>&1 &
( for s in 0 1 2; do python train.py --run proj --loss l2 --views both --seed $s --steps $S; done
  for s in 0 1 2; do python train.py --run proj --loss l1 --views both --seed $s --steps $S; done
  for s in 0 1 2; do python train.py --run proj --loss overlap --views A --seed $s --steps $S; done ) > results/logs/lane2.txt 2>&1 &
wait
echo ALL DONE >> results/logs/lane1.txt
