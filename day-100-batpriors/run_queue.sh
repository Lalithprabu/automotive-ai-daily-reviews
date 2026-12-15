#!/usr/bin/env bash
# usage: run_queue.sh "variant:seed variant:seed ..." logname
for job in $1; do
  v=${job%%:*}; s=${job##*:}
  python3 train.py --run model --variant "$v" --seed "$s"
done > "results/logs/$2.log" 2>&1
echo QUEUE_DONE >> "results/logs/$2.log"
