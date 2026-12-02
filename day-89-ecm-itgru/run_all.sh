#!/usr/bin/env bash
# Everything used for the results (2 CPUs, ~50 min training in two queues). Usage: bash run_all.sh [train-only]
set -e
cd "$(dirname "$0")"
python train.py --run data
q() { for job in "$@"; do python train.py $job --threads 1 2>&1 | grep -v Warn >> results/logs/train_stdout.txt; done; }
A=(); B=(); i=0
for seed in 0 1 2; do for chem in lco nmc; do
  for spec in "--variant full --feats ecm" "--variant full --feats raw" "--variant gru --feats ecm" "--variant itr --feats ecm"; do
    job="--chem $chem $spec --seed $seed"
    if (( i % 2 == 0 )); then A+=("$job"); else B+=("$job"); fi; i=$((i+1))
  done
done; done
A+=("--chem lco --variant full --feats ecm --future none --seed 0")
B+=("--chem nmc --variant full --feats ecm --future none --seed 0")
q "${A[@]}" & q "${B[@]}" & wait
echo ALLDONE >> results/logs/train_stdout.txt
[ "$1" = "train-only" ] && exit 0
python evaluate.py
python simulate.py --out assets/ecm_itgru_simulation.gif --mp4 assets/ecm_itgru_simulation.mp4
python make_diagram.py
