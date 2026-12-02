#!/usr/bin/env bash
# Everything used for the reported results (2 CPUs, ~2 h). Two training queues run in parallel.
set -e
python train.py --run data --world all
q() {  # queue of (world model seed n_train)
  while read -r w m s n; do
    python train.py --world "$w" --model "$m" --seed "$s" --n_train "$n" --steps 500 --lr 2e-2 \
      > "results/logs/${w}_${m}_s${s}_n${n}.log" 2>&1
  done
}
jobs_all() {
  for s in 0 1 2; do for w in first second; do for m in pcnode mlp greenshields pcnode_noregime; do
    echo "$w $m $s 48"; done; done; done
  for s in 0 1 2; do for m in pcnode mlp greenshields pcnode_noregime; do echo "first $m $s 6"; done; done
  for s in 0 1 2; do for m in pcnode mlp; do echo "second_h $m $s 48"; done; done
}
jobs_all | awk 'NR%2==1' | q &
jobs_all | awk 'NR%2==0' | q &
wait
python evaluate.py
python simulate.py --out assets/pcnode_simulation.gif --mp4 assets/pcnode_simulation.mp4
python make_diagram.py
pytest -q tests
