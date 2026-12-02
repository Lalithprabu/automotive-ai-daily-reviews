"""In-distribution check: 10 FRESH un-aged cells (same distribution as training, never used for anything else).
Offline models only. Separates 'do the ECM/EKF channels help?' from 'do they survive aging?'.
    python eval_indist.py      # ~1 min; appends to results/summary.json and results/RESULTS.md"""
import json
import numpy as np
import torch
from batt.sim import ekf, sample_cells, simulate
from evaluate import HZ, OFFLINE, SEEDS, physics, predict, rmse_h, truth, boot_ci
from train import ROOT, T_PROF, load_model, origins

torch.set_num_threads(2)
out, lines = {}, ["\n## In-distribution check: 10 fresh UN-aged cells per chemistry (offline models, mean of 3 seeds)\n",
                  "| chem | model | 10 s | 100 s | 300 s |", "|---|---|---|---|---|"]
for ci, chem in enumerate(("lco", "nmc")):
    rng = np.random.default_rng(1000 * ci + 89 * 5)
    cells = sample_cells(chem, 10, rng, aged=False)
    s = simulate(chem, cells, 2, T_PROF, rng)
    e = ekf(chem, s["meas"], rng=rng)
    d = dict(**s["meas"], **{k: e[k] for k in ("z", "v1", "v2", "h", "q")}, Ts_true=s["true"]["Ts"], cell=s["cell"])
    p, t0 = origins(d)
    Y = truth(d, p, t0)
    sq = {}
    rows = {"persistence": d["Ts"][p, t0][:, None] - Y, "physics (nominal ECM+thermal)": physics(chem, d, p, t0) - Y}
    for k, err in rows.items():
        out[f"{chem}|{k}"] = rmse_h(err)
    for variant, feats, future in OFFLINE:
        errs = [predict(*load_model(chem, variant, feats, future, sd)[:2], d, p, t0) - Y for sd in SEEDS]
        k = f"{variant}|{feats}|{future}|offline"
        out[f"{chem}|{k}"] = {h: float(np.mean([rmse_h(x)[h] for x in errs])) for h in HZ}
        sq[k] = np.mean([x ** 2 for x in errs], 0)
    for k, r in out.items():
        if k.startswith(chem):
            lines.append(f"| {chem} | {k.split('|', 1)[1]} | {r[10]:.4f} | {r[100]:.4f} | {r[300]:.4f} |")
    for h, i in HZ.items():
        dv, ci_ = boot_ci(sq["full|ecm|load|offline"][:, i], sq["full|raw|load|offline"][:, i], d["cell"][p])
        out[f"{chem}|ecm - raw|{h}s"] = [dv, ci_]
        lines.append(f"| {chem} | ECM-iTGRU minus raw-signal, {h} s (95% CI over cells) | {dv:+.4f} | {ci_[0]:+.4f}..{ci_[1]:+.4f} | |")
S = json.load(open(ROOT / "results/summary.json"))
S["in_distribution"] = out
json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
md = open(ROOT / "results/RESULTS.md").read().split("\n## In-distribution check")[0]
open(ROOT / "results/RESULTS.md", "w").write(md.rstrip() + "\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
