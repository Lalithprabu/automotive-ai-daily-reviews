"""Evaluate every trained checkpoint: python evaluate.py [--variants ...] [--seeds 0 1]
Per checkpoint: pick the query-score threshold on validation (by PQ_th), then score the test split (all scenes,
scenes with a tight parked pair, scenes with a pedestrian group) and time single-scene latency.
Writes results/eval_<variant>_s<seed>.json; summarise.py builds results/summary.json and RESULTS.md."""
import argparse
import json
import os
import time

import numpy as np
import torch

from pado.metrics import PanopticMeter
from pado.models import VARIANTS, PanopticOcc, n_params, panoptic
from train import load, to_batch

THRS = (0.2, 0.3, 0.4, 0.5)


@torch.no_grad()
def run(model, d, thrs, subset=None, bs=16):
    idx_all = np.arange(len(d["n_obj"])) if subset is None else subset
    meters = {t: {"all": PanopticMeter(), "tight": PanopticMeter(), "group": PanopticMeter()} for t in thrs}
    for i in range(0, len(idx_all), bs):
        idx = idx_all[i:i + bs]
        batch = to_batch(d, idx)
        out = model(batch["imgs"])
        for t in thrs:
            res = panoptic(model, out, thr=t)
            for k, j in enumerate(idx):
                args = (res[k]["sem"], res[k]["inst"], d["sem"][j], d["inst"][j], d["vis"][j], res[k]["dets"],
                        d["boxes"][j], int(d["n_obj"][j]), res[k]["boxes"])
                meters[t]["all"].add(*args)
                if d["tight"][j]:
                    meters[t]["tight"].add(*args)
                if d["group"][j]:
                    meters[t]["group"].add(*args)
    return {t: {k: m.summary() for k, m in ms.items()} for t, ms in meters.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    va, te = load("val"), load("test")
    for v in a.variants:
        for s in a.seeds:
            ck = f"results/ckpt/{v}_s{s}.pt"
            if not os.path.exists(ck):
                continue
            m = PanopticOcc(v)
            m.load_state_dict(torch.load(ck))
            m.eval()
            t0 = time.time()
            rv = run(m, va, THRS)
            thr = max(THRS, key=lambda t: rv[t]["all"]["PQ_th"])
            rt = run(m, te, (thr,))[thr]
            x = to_batch(te, [0])["imgs"]
            for _ in range(3):
                panoptic(m, m(x))
            ts = []
            for _ in range(20):
                t1 = time.time()
                panoptic(m, m(x))
                ts.append(time.time() - t1)
            res = dict(variant=v, seed=s, params=n_params(m), thr=thr, val={str(t): rv[t]["all"] for t in THRS},
                       test=rt, latency_ms=1000 * float(np.median(ts)), eval_min=(time.time() - t0) / 60)
            json.dump(res, open(f"results/eval_{v}_s{s}.json", "w"), indent=1)
            print(v, s, "thr", thr, "PQ_th %.3f PQ %.3f mIoU %.3f mAP %.3f merges %.2f" % (
                rt["all"]["PQ_th"], rt["all"]["PQ"], rt["all"]["mIoU"], rt["all"]["mAP"], rt["all"]["merges_per100"]),
                flush=True)


if __name__ == "__main__":
    main()
