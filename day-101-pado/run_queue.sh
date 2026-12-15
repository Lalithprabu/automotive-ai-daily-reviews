#!/bin/bash
# run_queue.sh "variant:seed variant:seed ..."  -> trains them one after another on one CPU thread
for vs in $1; do
  v=${vs%%:*}; s=${vs##*:}
  python train.py --variant $v --seed $s --epochs 5 --lr 1.5e-3
done
