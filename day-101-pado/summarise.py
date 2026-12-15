"""results/eval_*.json -> results/summary.json + results/RESULTS.md (means over the seeds that exist)."""
import glob
import json

import numpy as np

from pado.models import VARIANTS

KEYS = ["PQ_th", "PQ_car", "PQ_ped", "SQ_th", "RQ_th", "PQ", "mIoU", "mAP", "AP_car", "AP_ped", "merges_per100", "agreement"]


def main():
    rows = {}
    for f in sorted(glob.glob("results/eval_*_s*.json")):
        r = json.load(open(f))
        rows.setdefault(r["variant"], []).append(r)
    summ = {}
    for v in VARIANTS:
        if v not in rows:
            continue
        rs = sorted(rows[v], key=lambda r: r["seed"])
        e = dict(name=VARIANTS[v], seeds=[r["seed"] for r in rs], params=rs[0]["params"], thr=[r["thr"] for r in rs],
                 latency_ms=float(np.mean([r["latency_ms"] for r in rs])))
        for sub in ("all", "tight", "group"):
            e[sub] = {k: float(np.mean([r["test"][sub][k] for r in rs])) for k in KEYS}
            e[sub + "_per_seed"] = {k: [float(r["test"][sub][k]) for r in rs] for k in ("PQ_th", "PQ", "mAP")}
        e["IoU"] = {c: float(np.mean([r["test"]["all"]["IoU"][c] for r in rs])) for c in rs[0]["test"]["all"]["IoU"]}
        summ[v] = e
    p, s, b = summ.get("pado"), summ.get("separate"), summ.get("occ_center")
    if p and s and b:
        summ["headline"] = ("PQ (things) x100: PaDO %.1f | separate %.1f | bottom-up %.1f" %
                            (100 * p["all"]["PQ_th"], 100 * s["all"]["PQ_th"], 100 * b["all"]["PQ_th"]))
    json.dump(summ, open("results/summary.json", "w"), indent=1)
    L = ["# Results (toy PaDO, synthetic 4-camera street scenes)", "",
         "Test: 1,000 held-out scenes (348 with a tight parked pair, 547 with a pedestrian group). Metrics on camera-",
         "visible voxels, x100. PQ_th = mean PQ over car + pedestrian; PQ = mean over all 6 classes; mAP = BEV centre-",
         "distance AP at 0.5 / 1 / 2 m. Fused = predicted segments holding >= 25 % of two or more real objects, per",
         "100 real objects. Agreement = predicted thing voxels inside a kept predicted box of the same class.", "",
         "| variant | seeds | params | PQ_th | per seed | PQ car | PQ ped | SQ_th | RQ_th | PQ (all) | mIoU | mAP | fused /100 | agreement | latency ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, e in summ.items():
        if v == "headline":
            continue
        a = e["all"]
        L.append(f"| {e['name']} | {len(e['seeds'])} | {e['params'] / 1e3:.0f} k | {100 * a['PQ_th']:.1f} | "
                 + " / ".join(f"{100 * x:.1f}" for x in e["all_per_seed"]["PQ_th"])
                 + f" | {100 * a['PQ_car']:.1f} | {100 * a['PQ_ped']:.1f} | {100 * a['SQ_th']:.1f} | {100 * a['RQ_th']:.1f} | "
                 f"{100 * a['PQ']:.1f} | {100 * a['mIoU']:.1f} | {100 * a['mAP']:.1f} | {a['merges_per100']:.2f} | "
                 + (f"{100 * a['agreement']:.1f}" if a['agreement'] == a['agreement'] else "-")
                 + f" | {e['latency_ms']:.0f} |")
    L += ["", "## Slices (PQ_th x100)", "", "| variant | all | tight parked pair | pedestrian group | fused /100 (tight) |",
          "|---|---|---|---|---|"]
    for v, e in summ.items():
        if v == "headline":
            continue
        L.append(f"| {e['name']} | {100 * e['all']['PQ_th']:.1f} | {100 * e['tight']['PQ_th']:.1f} | "
                 f"{100 * e['group']['PQ_th']:.1f} | {e['tight']['merges_per100']:.2f} |")
    L += ["", "## Per-class IoU (x100)", "", "| variant | road | sidewalk | building | vegetation | car | pedestrian |",
          "|---|---|---|---|---|---|---|"]
    for v, e in summ.items():
        if v == "headline":
            continue
        L.append(f"| {e['name']} | " + " | ".join(f"{100 * e['IoU'][str(c)] if str(c) in e['IoU'] else 100 * e['IoU'][c]:.1f}" for c in range(1, 7)) + " |")
    open("results/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
