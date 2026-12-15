"""Closed-loop evaluation: 4 scenario sets x 500 episodes, 6 planner variants x 3 seeds + the privileged expert.

    python evaluate.py --part test --seed 0      # results/test_seed0.json
    python evaluate.py --part report             # results/summary.json + results/RESULTS.md

Success (my definition, standing in for the paper's "successful accomplishment"): no collision, no UNNECESSARY stop
(ego below 1 m/s for >= 1 s in an episode where the expert never stops) and progress >= 80 % of the expert's.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from oodjpp.models import GatedPlanner
from oodjpp.world import REC, SETS, features, outcomes, run_episodes, sample_params
from train import ROOT, load_model

N_TEST = 500
VARIANTS = [("real", "none"), ("real", "both"), ("aug", "none"), ("aug", "contrast"), ("aug", "recon"), ("aug", "both")]
SET_SEED = {s: 7000 + i for i, s in enumerate(SETS)}


def ctx_now(S):
    return torch.from_numpy(np.stack([S[k] for k in REC], 1).astype(np.float32))


def make_controller(planner: GatedPlanner, log=None):
    def ctrl(S, p, k, rec):
        feat = torch.from_numpy(features(rec, p, k))
        plan, info = planner(feat, ctx_now(S))
        out = dict(contingency=info["contingency"].numpy())
        if log is not None:
            out.update({kk: info[kk].numpy() for kk in ("pick", "sc", "sr", "ok", "acc", "J", "prob")})
        return plan.numpy().astype(float), out
    return ctrl


def build(family, seed, mode):
    pred, con, ae, meta = load_model(family, seed)
    return GatedPlanner(pred, con, ae, meta["tau_c"], meta["tau_r"], mode)


def score(o, ref):
    unnec = o["stop"] & ~ref["stop"]
    slow = o["progress"] < 0.8 * ref["progress"]
    succ = ~o["coll"] & ~unnec & ~slow
    return succ, unnec, slow


def run_seed(seed):
    torch.set_num_threads(1)
    out = dict(seed=seed, sets={})
    for s in SETS:
        p = sample_params(np.random.default_rng(SET_SEED[s]), N_TEST, s)
        ref = outcomes(run_episodes(p))
        res = dict(expert=dict(success=1.0, coll=float(ref["coll"].mean()), stop=float(ref["stop"].mean()),
                               progress=float(ref["progress"].mean()), cut=float(ref["cut"].mean())))
        for fam, mode in VARIANTS:
            pl = build(fam, seed, mode)
            t0 = time.time()
            rec = run_episodes(p, make_controller(pl))
            o = outcomes(rec)
            succ, unnec, slow = score(o, ref)
            cont = np.mean([i["contingency"].mean() for _, i in rec["infos"]])
            ep_cont = np.stack([i["contingency"] for _, i in rec["infos"]], 1).any(1)
            cut = o["cut"]
            res[f"{fam}/{mode}"] = dict(
                success=float(succ.mean()), coll=float(o["coll"].mean()), unnec_stop=float(unnec.mean()),
                slow=float(slow.mean()), contingency_rate=float(cont), episodes_with_contingency=float(ep_cont.mean()),
                progress_ratio=float(np.median(o["progress"] / ref["progress"])),
                coll_cutin=float(o["coll"][cut].mean()) if cut.any() else None, cut=float(cut.mean()),
                min_gap_p5=float(np.percentile(o["min_gap"], 5)), wall_s=time.time() - t0)
            print(s, fam, mode, {k: round(v, 3) for k, v in res[f"{fam}/{mode}"].items() if isinstance(v, float)}, flush=True)
        out["sets"][s] = res
    # latency of the full gated planner on one scene, 1 CPU thread
    pl = build("aug", seed, "both")
    f, c = torch.randn(1, 141), torch.tensor([[0, 25, 40, 24, 10, 25, 3.5]])
    for _ in range(20):
        pl(f, c)
    t0 = time.time()
    for _ in range(200):
        pl(f, c)
    out["latency_ms"] = (time.time() - t0) / 200 * 1e3
    json.dump(out, open(ROOT / f"results/test_seed{seed}.json", "w"), indent=1)


def report():
    runs = [json.load(open(f)) for f in sorted((ROOT / "results").glob("test_seed*.json"))]
    keys = ["expert"] + [f"{f}/{m}" for f, m in VARIANTS]
    S = dict(seeds=[r["seed"] for r in runs], sets={}, overall={}, latency_ms=float(np.mean([r["latency_ms"] for r in runs])))
    metrics = ["success", "coll", "unnec_stop", "slow", "contingency_rate", "episodes_with_contingency", "progress_ratio",
               "coll_cutin", "min_gap_p5"]
    for s in SETS:
        S["sets"][s] = {}
        for k in keys[1:]:
            S["sets"][s][k] = {}
            for m in metrics:
                v = [r["sets"][s][k][m] for r in runs if r["sets"][s][k].get(m) is not None]
                S["sets"][s][k][m] = float(np.mean(v)) if v else None
                if m == "success":
                    S["sets"][s][k]["success_seeds"] = [float(x) for x in v]
        S["sets"][s]["expert"] = runs[0]["sets"][s]["expert"]
    for k in keys[1:]:
        S["overall"][k] = {m: float(np.mean([S["sets"][s][k][m] for s in SETS])) for m in ("success", "coll", "unnec_stop", "slow")}
        S["overall"][k]["success_seeds"] = [float(np.mean([r["sets"][s][k]["success"] for s in SETS])) for r in runs]
    meta = [load_model(f, sd)[3] for f in ("real", "aug") for sd in S["seeds"]]
    S["val"] = {f: {v: {m: float(np.mean([x[v][m] for x in meta if x["family"] == f])) for m in meta[0][v]}
                    for v in ("val_real", "val_cf")} for f in ("real", "aug")}
    S["params"] = meta[0]["params"]
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    names = {"real/none": "real only, top-1", "real/both": "real only + both filters", "aug/none": "real + CF, top-1",
             "aug/contrast": "real + CF + contrastive filter", "aug/recon": "real + CF + reconstruction filter",
             "aug/both": "real + CF + both filters (full)"}
    L = ["# Results (toy OOD-aware joint prediction and planning, closed loop)", "",
         f"4 scenario sets x {N_TEST} episodes (8 s of model control each), seeds {S['seeds']}; mean over seeds. "
         "Success = no collision, no unnecessary stop (expert never stopped), progress >= 80 % of the expert's.", "",
         "## Overall (mean of the 4 sets)", "", "| variant | success | (per seed) | collision | unnecessary stop | too slow |",
         "|---|---|---|---|---|---|"]
    for k in keys[1:]:
        o = S["overall"][k]
        L.append(f"| {names[k]} | {100 * o['success']:.1f} % | {', '.join(f'{100 * x:.1f}' for x in o['success_seeds'])} | "
                 f"{100 * o['coll']:.1f} % | {100 * o['unnec_stop']:.1f} % | {100 * o['slow']:.1f} % |")
    for s in SETS:
        e = S["sets"][s]["expert"]
        L += ["", f"## Set `{s}` (expert: {100 * e['coll']:.1f} % collisions, {100 * e['stop']:.1f} % stops, "
                  f"cut-ins in {100 * e['cut']:.0f} % of episodes)", "",
              "| variant | success | collision | collision, cut-in episodes | unnecessary stop | too slow | replans on contingency | episodes with contingency | median progress / expert | min gap P5 (m) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in keys[1:]:
            r = S["sets"][s][k]
            cc = "-" if r["coll_cutin"] is None else f"{100 * r['coll_cutin']:.1f} %"
            L.append(f"| {names[k]} | {100 * r['success']:.1f} % | {100 * r['coll']:.1f} % | {cc} | {100 * r['unnec_stop']:.1f} % | "
                     f"{100 * r['slow']:.1f} % | {100 * r['contingency_rate']:.1f} % | {100 * r['episodes_with_contingency']:.1f} % | "
                     f"{r['progress_ratio']:.2f} | {r['min_gap_p5']:.2f} |")
    L += ["", "## Open-loop validation (mean over seeds, metres)", "", "| family | windows | min joint ADE | top-1 joint ADE | top-1 ego ADE | top-1 first-accel error (m/s^2) |",
          "|---|---|---|---|---|---|"]
    for f in ("real", "aug"):
        for v in ("val_real", "val_cf"):
            m = S["val"][f][v]
            L.append(f"| {f} | {v} | {m['min_joint_ade']:.3f} | {m['top1_joint_ade']:.3f} | {m['top1_ego_ade']:.3f} | {m['top1_first_acc_err']:.3f} |")
    L += ["", f"Gated planner latency (predictor + both scorers, one scene, 1 CPU thread): {S['latency_ms']:.2f} ms. "
              f"Params: predictor {S['params']['pred']:,}, contrastive {S['params']['contrast']:,}, anchor AE {S['params']['ae']:,}."]
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["test", "report"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    run_seed(a.seed) if a.part == "test" else report()
