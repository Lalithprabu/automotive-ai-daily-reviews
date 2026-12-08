#!/bin/sh
# Full pipeline on 2 CPUs: data (~4 min) -> pretraining (~6 min) -> crossing models (~75 min) -> evaluation.
cd "$(dirname "$0")"
mkdir -p results/logs
python train.py --run data --split pretrain > results/logs/data_pretrain.log 2>&1 &
(python train.py --run data --split val; python train.py --run data --split train; python train.py --run data --split test) > results/logs/data.log 2>&1
wait
python train.py --run pretrain --epochs 8 > results/logs/pretrain.log 2>&1
./run_queues.sh
python evaluate.py > results/logs/evaluate.log 2>&1
