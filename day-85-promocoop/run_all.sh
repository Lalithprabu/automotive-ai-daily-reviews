#!/bin/bash
# The queue used here: 2 CPUs -> 2 parallel single-thread queues.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
L=results/logs
(
  for s in 0 1 2; do python train.py --run cfm --seed $s > $L/q_cfm_s$s.txt 2>&1; done
  for s in 0 1 2; do python train.py --run cfm --seed $s --n 1000 > $L/q_cfm_n1000_s$s.txt 2>&1; done
) &
(
  for s in 0 1 2; do python train.py --run mtp --seed $s > $L/q_mtp_s$s.txt 2>&1; done
  for s in 0 1 2; do python train.py --run mtp --seed $s --n 1000 > $L/q_mtp_n1000_s$s.txt 2>&1; done
  for K in 6 12 16; do python train.py --run gmm --K $K --seed 0 > $L/q_gmm_K${K}.txt 2>&1; done
) &
wait
