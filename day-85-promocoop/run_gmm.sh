#!/bin/bash
# Second queue (after run_all.sh): larger GMMs for the full data, small GMMs for the 1,000-window regime.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=results/logs
while pgrep -f run_all.sh > /dev/null; do sleep 20; done
( for K in 24 32; do python train.py --run gmm --K $K --seed 0 > $L/q_gmm_K${K}.txt 2>&1; done ) &
( python train.py --run gmm --K 48 --seed 0 > $L/q_gmm_K48.txt 2>&1
  for K in 8 16; do python train.py --run gmm --K $K --seed 0 --n 1000 > $L/q_gmm_K${K}_n1000.txt 2>&1; done ) &
wait
