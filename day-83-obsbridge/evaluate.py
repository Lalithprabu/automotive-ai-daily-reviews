"""Evaluate every trained configuration on the 2,000 held-out scenes -> results/summary.json + results/RESULTS.md.

Deployment setting: every predictor is conditioned on the FROZEN estimator's recovered history (never the clean one).
Oracle row: the clean-trained model given the clean history (an upper reference nobody gets at deployment).
Buckets: "heavy" = agent seen in <= 4 of 8 history steps OR not seen at the last step; "light" = the rest.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ob.model import HistoryEstimator, ObsBridgeNet, min_ade_fde, n_params
from train import RUNS, data

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
NAMES = {"clean": "trained on clean history (impute, then forecast)", "est": "trained on estimated history",
         "curr": "agent-wise curriculum, no adapter", "est_ad": "estimated history + adapter (no curriculum)",
         "obsbridge": "curriculum + geometry adapter (ObsBridge-style)", "oracle": "ORACLE: clean model, clean history"}


def load(run, seed):
    m = ObsBridgeNet(d=CFG["d"], adapter=RUNS[run][1])
    m.load_state_dict(torch.load(ROOT / f"results/ckpt/{run}_s{seed}.pt"))
    return m.eval()


def load_estimator():
    e = HistoryEstimator()
    e.load_state_dict(torch.load(ROOT / "results/ckpt/estimator.pt"))
    return e.eval()


@torch.no_grad()
def per_agent(model, d, hist_key, bs=250):
    gen = torch.Generator().manual_seed(1234)
    ade, fde, scene = [], [], []
    for a in range(0, len(d["mask"]), bs):
        sl = slice(a, a + bs)
        f, h = torch.from_numpy(np.array(d["feats"][sl])), torch.from_numpy(np.array(d[hist_key][sl]))
        fut, msk = torch.from_numpy(np.array(d["fut"][sl])), torch.from_numpy(np.array(d["mask"][sl]))
        pred = model.sample(h, f, msk, k=CFG["samples"], steps=CFG["flow_steps"], gen=gen)
        x, y = min_ade_fde(pred, fut, msk)
        ade.append(x.numpy()); fde.append(y.numpy())
        scene.append(np.nonzero(msk.numpy())[0] + a)
    return np.concatenate(ade), np.concatenate(fde), np.concatenate(scene)


def boot(diff_agent, scene, n=1000, seed=0):
    """Scene-level bootstrap of the mean per-agent difference."""
    rng = np.random.default_rng(seed)
    us, inv = np.unique(scene, return_inverse=True)
    s_sum, s_cnt = np.bincount(inv, diff_agent), np.bincount(inv)
    idx = rng.integers(0, len(us), (n, len(us)))
    m = s_sum[idx].sum(1) / s_cnt[idx].sum(1)
    return float(diff_agent.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    torch.set_num_threads(2)
    te = data("test")
    vis, msk = np.array(te["vis"]), np.array(te["mask"])
    v = vis[msk]
    heavy = (v.sum(1) <= 4) | (~v[:, -1])
    est_err = np.linalg.norm(np.array(te["est"]) - np.array(te["hist"]), axis=-1)[msk]
    raw = {}
    for run in RUNS:
        for seed in range(3):
            if (ROOT / f"results/ckpt/{run}_s{seed}.pt").exists():
                raw[(run, seed)] = per_agent(load(run, seed), te, "est")
                print(run, seed, raw[(run, seed)][0].mean(), flush=True)
    for seed in range(3):
        if ("clean", seed) in raw:
            raw[("oracle", seed)] = per_agent(load("clean", seed), te, "hist")
    scene = next(iter(raw.values()))[2]
    rows = {}
    for run in list(RUNS) + ["oracle"]:
        seeds = [s for s in range(3) if (run, s) in raw]
        if not seeds:
            continue
        A = np.stack([raw[(run, s)][0] for s in seeds]); Fd = np.stack([raw[(run, s)][1] for s in seeds])
        rows[run] = dict(name=NAMES[run], seeds=len(seeds), ade=float(A.mean()), fde=float(Fd.mean()),
                         ade_sd=float(A.mean(1).std()), fde_sd=float(Fd.mean(1).std()),
                         ade_heavy=float(A[:, heavy].mean()), fde_heavy=float(Fd[:, heavy].mean()),
                         ade_light=float(A[:, ~heavy].mean()), fde_light=float(Fd[:, ~heavy].mean()),
                         per_seed=[dict(seed=s, ade=float(raw[(run, s)][0].mean()), fde=float(raw[(run, s)][1].mean()))
                                   for s in seeds],
                         params=n_params(load(run if run != "oracle" else "clean", seeds[0])))
    comps = {}
    for a, b in (("obsbridge", "clean"), ("obsbridge", "curr"), ("obsbridge", "est_ad"), ("curr", "est"),
                 ("est", "clean"), ("est_ad", "est")):
        for metric, j in (("ade", 0), ("fde", 1)):
            seeds = [s for s in range(3) if (a, s) in raw and (b, s) in raw]
            dif = np.mean([raw[(a, s)][j] - raw[(b, s)][j] for s in seeds], 0)      # seed-averaged per agent
            comps[f"{a} - {b}: {metric}"] = boot(dif, scene)
    S = dict(n_scenes=int(len(msk)), n_agents=int(msk.sum()), heavy_share=float(heavy.mean()),
             visible_share=float(v.mean()), est_err_mean=float(est_err.mean()), est_err_last=float(est_err[:, -1].mean()),
             est_err_last_heavy=float(est_err[heavy, -1].mean()), est_err_last_light=float(est_err[~heavy, -1].mean()),
             rows=rows, comps=comps)
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    np.savez(ROOT / "results/per_agent.npz", scene=scene, heavy=heavy,
             **{f"{r}_s{s}_{m}": raw[(r, s)][j] for (r, s) in raw for m, j in (("ade", 0), ("fde", 1))})
    L = [f"# Results (synthetic; {S['n_scenes']} held-out scenes, {S['n_agents']} agents; K = {CFG['samples']})\n",
         f"Visible history steps: {S['visible_share']:.1%}. Heavily corrupted agents: {S['heavy_share']:.1%}. "
         f"Frozen estimator error: mean {S['est_err_mean']:.3f} m over the history, {S['est_err_last']:.3f} m at the "
         f"last step (heavy {S['est_err_last_heavy']:.3f} / light {S['est_err_last_light']:.3f}).\n",
         "| Configuration | seeds | params | minADE@20 | minFDE@20 | heavy ADE | heavy FDE | light ADE | light FDE |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows.values():
        L.append(f"| {r['name']} | {r['seeds']} | {r['params']:,} | {r['ade']:.3f} ± {r['ade_sd']:.3f} | "
                 f"{r['fde']:.3f} ± {r['fde_sd']:.3f} | {r['ade_heavy']:.3f} | {r['fde_heavy']:.3f} | "
                 f"{r['ade_light']:.3f} | {r['fde_light']:.3f} |")
    L += ["\n± = std of the per-seed means.\n", "## Paired differences (seed-averaged per agent), 95% CI by scene bootstrap",
          "| Comparison | diff (m) | relative | CI |", "|---|---|---|---|"]
    for k, (d, lo, hi) in comps.items():
        b, met = k.split(" - ")[1].split(": ")
        L.append(f"| {k} | {d:+.4f} | {d / rows[b][met] * 100:+.1f}% | {lo:+.4f} .. {hi:+.4f} |")
    L += ["\n## Per seed", "| run | seed | minADE | minFDE |", "|---|---|---|---|"]
    for k, r in rows.items():
        for p in r["per_seed"]:
            L.append(f"| {k} | {p['seed']} | {p['ade']:.3f} | {p['fde']:.3f} |")
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
