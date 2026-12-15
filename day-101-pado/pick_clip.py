"""Pick the 3 clip scenes by rules fixed before rendering -> results/clip.json.
1. FIRST test scene with a tight parked pair (gap < 0.8 m) AND a pedestrian group.
2. A RANDOM test scene (numpy rng seed 101).
3. PaDO's (seed 0) WORST test scene: lowest per-scene PQ on things among scenes with >= 3 visible objects
   (first index on ties)."""
import json

import numpy as np
import torch

from pado.metrics import PanopticMeter
from pado.models import PanopticOcc, panoptic
from train import load, to_batch


def main():
    torch.set_num_threads(2)
    te = load("test")
    summ = json.load(open("results/summary.json"))
    m = PanopticOcc("pado")
    m.load_state_dict(torch.load("results/ckpt/pado_s0.pt"))
    m.eval()
    thr = json.load(open("results/eval_pado_s0.json"))["thr"]
    pq = np.full(len(te["n_obj"]), np.nan)
    nvis = np.zeros(len(te["n_obj"]), int)
    with torch.no_grad():
        for i in range(0, len(pq), 16):
            idx = np.arange(i, min(i + 16, len(pq)))
            res = panoptic(m, m(to_batch(te, idx)["imgs"]), thr)
            for k, j in enumerate(idx):
                mt = PanopticMeter()
                mt.add(res[k]["sem"], res[k]["inst"], te["sem"][j], te["inst"][j], te["vis"][j], res[k]["dets"],
                       te["boxes"][j], int(te["n_obj"][j]), res[k]["boxes"])
                pq[j] = mt.summary()["PQ_th"]
                nvis[j] = len(np.unique(te["inst"][j][te["vis"][j] & (te["inst"][j] > 0)]))
    first = int(np.flatnonzero(te["tight"] & te["group"])[0])
    rnd = int(np.random.default_rng(101).integers(len(pq)))
    cand = np.flatnonzero(nvis >= 3)
    worst = int(cand[np.nanargmin(pq[cand])])
    h = summ["headline"]
    clip = dict(
        scenes=[dict(index=first, label="first scene with tight parked cars + a pedestrian group",
                     note="rule: first such test scene", pq0=float(pq[first])),
                dict(index=rnd, label="random test scene", note="rule: numpy rng(101)", pq0=float(pq[rnd])),
                dict(index=worst, label="PaDO's WORST test scene", note="rule: lowest PaDO PQ (>= 3 visible objects)",
                     pq0=float(pq[worst]))],
        headline=h, scene_pq_median=float(np.nanmedian(pq)))
    json.dump(clip, open("results/clip.json", "w"), indent=1)
    print(clip)


if __name__ == "__main__":
    main()
