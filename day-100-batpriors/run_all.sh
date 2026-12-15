#!/usr/bin/env bash
# Full pipeline on 2 CPUs: data (~2.5 min) -> 14 models in 2 queues (~95 min) -> scorer extension (~2 min) ->
# evaluation (~5 min) -> clip -> diagrams -> tests
set -e
python train.py --run data
./run_queue.sh "bat_full:0 regress:1 anchors:1 bat_noref:0 bat_last:0 bat_full:1 bat_centre:1" qA &
./run_queue.sh "regress:0 wta:0 anchors:0 bat_centre:0 wta:1 bat_noref:1 bat_last:1" qB
wait
python distil_scorer.py --seed 0
python distil_scorer.py --seed 1
python evaluate.py
python simulate.py --out assets/batpriors_simulation.gif --mp4 assets/batpriors_simulation.mp4
python make_diagram.py
pytest -q tests
