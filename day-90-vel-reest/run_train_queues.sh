#!/usr/bin/env bash
# two CPU queues, one thread each (8 runs x ~15 min)
cd "$(dirname "$0")"
( for r in "clean 0" "mix 0" "clean 1" "aug 0"; do set -- $r; python train.py --variant $1 --seed $2 >> results/logs/queue_a.txt 2>&1; done ) &
( for r in "mix 1" "clean 2" "mix 2" "novel 0"; do set -- $r; python train.py --variant $1 --seed $2 >> results/logs/queue_b.txt 2>&1; done ) &
wait
