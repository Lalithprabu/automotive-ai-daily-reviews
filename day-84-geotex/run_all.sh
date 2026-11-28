#!/usr/bin/env bash
# The training queue used for the results here (2 CPUs, 1 thread per process, 2 parallel queues).
set -e
cd "$(dirname "$0")"
python train.py --run data
python train.py --run ae_chan --steps 2500 & python train.py --run ae_geo --steps 2500; wait
python -c "from train import *; o,_=load_data('train'); latents('chan',o); latents('geo',o)"   # cache latents
SEED=${SEED:-0}
( python train.py --run fc --ae chan --cfg ar  --seed $SEED
  python train.py --run fc --ae geo  --cfg mem --seed $SEED
  python train.py --run fc --ae geo  --cfg res --seed $SEED
  python train.py --run adapt --ae chan --cfg ar --seed $SEED ) &
( python train.py --run fc --ae geo  --cfg ar   --seed $SEED
  python train.py --run fc --ae geo  --cfg full --seed $SEED
  python train.py --run adapt --ae geo --cfg full --seed $SEED ) &
wait
python evaluate.py
python simulate.py --out assets/geotex_simulation.gif --mp4 assets/geotex_simulation.mp4
python make_diagram.py
