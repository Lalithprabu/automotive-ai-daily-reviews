#!/bin/bash
# Full pipeline on a 2-CPU machine (~3.5 h): data -> 9 models in two queues -> evaluation -> clip -> diagrams -> tests
set -e
python make_data.py
./run_queue.sh "pado:0 separate:0 pado_notok:0 separate:1" > results/logs/q1.log 2>&1 &
./run_queue.sh "occ_center:0 pado_noalign:0 pado_nointer:0 occ_center:1 pado:1" > results/logs/q2.log 2>&1 &
wait
python evaluate.py
python summarise.py
python pick_clip.py
python simulate.py --out assets/pado_simulation.gif --mp4 assets/pado_simulation.mp4
python make_diagram.py
pytest -q tests
