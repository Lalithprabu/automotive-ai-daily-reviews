#!/usr/bin/env bash
# Full pipeline on 2 CPUs (~25 min): data -> 6 detectors -> calibrate/test -> report -> clip -> diagram -> tests
set -e
cd "$(dirname "$0")"
python train.py --run data
for f in S L; do
  (for s in 0 1 2; do python train.py --run model --family $f --seed $s; done) &
done
wait
for f in S L; do for s in 0 1 2; do python evaluate.py --part test --family $f --seed $s; done; done
python evaluate.py --part report
python simulate.py --out assets/scenecp_simulation.gif --mp4 assets/scenecp_simulation.mp4
python make_diagram.py
python -m pytest -q tests
