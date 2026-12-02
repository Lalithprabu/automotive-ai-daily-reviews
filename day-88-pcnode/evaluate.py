"""Held-out evaluation (64 test episodes per world, 24 followers each = 1,536 reconstructed trajectories).

    python evaluate.py               # every checkpoint found -> results/summary.json + results/RESULTS.md

Metrics (the true trajectories are used ONLY here):
    mmpe       mean over vehicles of the MAX |x_pred(t) - x_true(t)| while the vehicle is inside the 125 m section
               (the abstract's "mean maximum position error")
    exit_mae   |predicted - true exit time| (hard crossing, linear interpolation)
    fd_rmse    RMSE of the learned V(rho) vs the true V*(rho) over the densities seen in training (world 'first')
    admissibility on [0, 1/4.5 m]: V(0), min V, V at jam, monotonicity
    physics in the reconstructions: negative-speed vehicle-steps, overlaps (gap < 4.5 m) inside the section
CIs: 95% paired bootstrap over test episodes (seeds averaged inside each resample, 2,000 resamples).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pcnode.model import OracleSpeedDensity, admissibility, rollout
from pcnode.sim import CAR_LEN, DT, L_SEG, RHO_JAM, v_true
from train import ROOT, SPLITS, ckpt_path, load, load_model, tensors

MODELS = ["greenshields", "mlp", "pcnode_noregime", "pcnode"]
LABEL = dict(greenshields="Greenshields (parametric)", mlp="Unconstrained MLP NODE",
             pcnode_noregime="PC-NODE, no regime change", pcnode="PC-NODE (constrained, learned regime)")
SEEDS = [0, 1, 2]
SPARSE_N = 6


def crossing(xrow, level):
    k = np.nonzero(xrow >= level)[0]
    if len(k) == 0:
        return np.nan
    k = k[0]
    x0 = 0.0 if k == 0 else xrow[k - 1]
    return (k + (level - x0) / max(xrow[k] - x0, 1e-9)) * DT     # x[k] is the position at the end of step k


@torch.no_grad()
def reconstruct(V, d):
    e, _, p = tensors(d)
    x, _, v = rollout(V, e, p, DT, L_SEG)
    return x.numpy(), v.numpy()


def episode_metrics(xp, vp, d):
    """Per-episode arrays over followers. True x on the grid: d['x'][:, 1:, :] (end-of-step convention matches)."""
    xt = d["x"][:, 1:, :]
    B, N, T = xt.shape
    inside = (xt >= 0.0) & (xt <= L_SEG)
    err = np.abs(xp - xt)
    err[~inside] = 0.0
    mmpe = err.max(-1)                                                    # (B, N)
    ex_pred = np.array([[crossing(xp[b, i], L_SEG) for i in range(N)] for b in range(B)])
    ex_pred = np.where(np.isnan(ex_pred), T * DT, ex_pred)
    exit_err = np.abs(ex_pred - d["exit_true"])
    lead = np.concatenate([d["probe"][:, None, :], xp[:, :-1, :]], 1)
    in_pred = (xp > 0.0) & (xp <= L_SEG)
    overlap = ((lead - xp) < CAR_LEN) & in_pred & (np.roll(in_pred, 1, 1) | (np.arange(N)[None, :, None] == 0))
    neg = (vp < -1e-3) & in_pred
    return dict(mmpe=mmpe.mean(1), exit_mae=exit_err.mean(1), overlaps=overlap.sum((1, 2)), neg_steps=neg.sum((1, 2)),
                mmpe_all=mmpe)


@torch.no_grad()
def fd_rmse(V, d):
    xt = d["x"]
    gaps = (xt[:, :-1] - xt[:, 1:])
    ins = (xt[:, 1:] >= 0) & (xt[:, 1:] <= L_SEG)
    rho_seen = 1.0 / gaps[ins]
    lo, hi = np.percentile(rho_seen, [0.5, 99.5])
    rho = np.linspace(0.0, hi, 300)
    vp = V(torch.from_numpy(rho).float()).numpy()
    return float(np.sqrt(np.mean((vp - v_true(rho)) ** 2))), float(hi)


def boot(a, b=None, n=2000, seed=0):
    """a, b: (S, E) per-seed per-episode values. Mean over seeds inside each resample of episodes."""
    rng = np.random.default_rng(seed)
    E = a.shape[1]
    vals = []
    for _ in range(n):
        idx = rng.integers(0, E, E)
        v = a[:, idx].mean()
        if b is not None:
            v -= b[:, idx].mean()
        vals.append(v)
    pt = a.mean() - (b.mean() if b is not None else 0.0)
    return dict(point=float(pt), lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)))


def main():
    torch.set_num_threads(2)
    out = dict(runs={}, mean={}, boot={}, admiss={}, params={})
    per = {}
    for world in ("first", "second", "second_h"):
        te, tr = load(world, "test"), load(world, "train")
        xp, vp = reconstruct(OracleSpeedDensity(), te)
        em = episode_metrics(xp, vp, te)
        out["mean"][f"{world}|oracle|ref"] = dict(mmpe=float(em["mmpe"].mean()), mmpe_ci=boot(em["mmpe"][None]),
                                                  exit_mae=float(em["exit_mae"].mean()),
                                                  overlaps_per_seed=float(em["overlaps"].sum()),
                                                  neg_steps_per_seed=float(em["neg_steps"].sum()))
        print(world, "oracle V*", out["mean"][f"{world}|oracle|ref"], flush=True)
        for n_train in (SPLITS["train"][1], SPARSE_N):
            for m in MODELS:
                key = f"{world}|{m}|n{n_train}"
                rows = []
                for s in SEEDS:
                    if not ckpt_path(world, m, s, n_train).exists():
                        continue
                    V = load_model(world, m, s, n_train)
                    xp, vp = reconstruct(V, te)
                    em = episode_metrics(xp, vp, te)
                    adm = admissibility(V, rho_jam_true=RHO_JAM)
                    fr, rho_hi = fd_rmse(V, tr)
                    pr = {}
                    if hasattr(V, "params"):
                        vmax, rho_max, rho_c = V.params()
                        pr = dict(vmax=float(vmax), s_jam=float(1 / rho_max),
                                  s_c=float(1 / rho_c) if float(rho_c) > 0 else None)
                    rows.append(dict(seed=s, em=em, adm=adm, fd_rmse=fr, params=pr))
                    print(key, s, f"MMPE {em['mmpe'].mean():.2f} m exit {em['exit_mae'].mean():.2f} s "
                                  f"overlaps {em['overlaps'].sum()} neg {em['neg_steps'].sum()} adm {adm['admissible']} "
                                  f"fd {fr:.2f}", flush=True)
                if not rows:
                    continue
                per[key] = rows
                A = np.stack([r["em"]["mmpe"] for r in rows])
                out["mean"][key] = dict(
                    mmpe=float(A.mean()), mmpe_ci=boot(A), exit_mae=float(np.mean([r["em"]["exit_mae"].mean() for r in rows])),
                    overlaps_per_seed=float(np.mean([r["em"]["overlaps"].sum() for r in rows])),
                    neg_steps_per_seed=float(np.mean([r["em"]["neg_steps"].sum() for r in rows])),
                    fd_rmse=float(np.mean([r["fd_rmse"] for r in rows])),
                    admissible=f"{sum(r['adm']['admissible'] for r in rows)}/{len(rows)}",
                    n_seeds=len(rows),
                    p90_vehicle_mmpe=float(np.percentile(np.concatenate([r['em']['mmpe_all'].ravel() for r in rows]), 90)))
                out["admiss"][key] = [r["adm"] for r in rows]
                out["params"][key] = [r["params"] for r in rows]
                out["runs"][key] = [dict(seed=r["seed"], mmpe=float(r["em"]["mmpe"].mean()),
                                         exit_mae=float(r["em"]["exit_mae"].mean()), fd_rmse=r["fd_rmse"],
                                         overlaps=int(r["em"]["overlaps"].sum()), neg=int(r["em"]["neg_steps"].sum()))
                                    for r in rows]
    # paired differences
    for world in ("first", "second", "second_h"):
        for n_train in (SPLITS["train"][1], SPARSE_N):
            k = lambda m: f"{world}|{m}|n{n_train}"
            for a_, b_ in (("pcnode", "mlp"), ("pcnode", "greenshields"), ("pcnode", "pcnode_noregime")):
                if k(a_) in per and k(b_) in per and len(per[k(a_)]) == len(per[k(b_)]):
                    A = np.stack([r["em"]["mmpe"] for r in per[k(a_)]])
                    B = np.stack([r["em"]["mmpe"] for r in per[k(b_)]])
                    out["boot"][f"{k(a_)} - {b_}"] = boot(A, B)
    json.dump(out, open(ROOT / "results" / "summary.json", "w"), indent=1)
    write_md(out)


def write_md(out):
    L = ["# Results (synthetic 125 m section; 64 held-out episodes x 24 followers per world; mean of 3 seeds)", "",
         "Training signal: entry/exit timestamps (sigma 0.05 s) + probe GPS at 1 Hz (sigma 0.5 m) only.", ""]
    for world, title in (("first", "World A: first-order FTL, homogeneous drivers"),
                         ("second", "World B: second-order relaxation, heterogeneous drivers"),
                         ("second_h", "World C: second-order relaxation, homogeneous drivers")):
        for n_train in (SPLITS["train"][1], SPARSE_N):
            rows = [(m, out["mean"].get(f"{world}|{m}|n{n_train}")) for m in MODELS]
            rows = [(m, r) for m, r in rows if r]
            if not rows:
                continue
            L += [f"## {title}, {n_train} training episodes", "",
                  "| Model | MMPE (m) | 95% CI | p90 vehicle max err (m) | exit MAE (s) | FD RMSE vs truth (m/s) | admissible | overlaps / seed | neg-speed steps / seed |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for m, r in rows:
                ci = r["mmpe_ci"]
                L.append(f"| {LABEL[m]} | {r['mmpe']:.2f} | {ci['lo']:.2f}..{ci['hi']:.2f} | {r['p90_vehicle_mmpe']:.2f} | "
                         f"{r['exit_mae']:.2f} | {r['fd_rmse']:.2f} | {r['admissible']} | {r['overlaps_per_seed']:.0f} | "
                         f"{r['neg_steps_per_seed']:.0f} |")
            L.append("")
        o = out["mean"].get(f"{world}|oracle|ref")
        if o:
            L += [f"Reference, {title}: the TRUE V* (world A relation) in the same Neural ODE: MMPE {o['mmpe']:.2f} m, "
                  f"exit MAE {o['exit_mae']:.2f} s, overlaps {o['overlaps_per_seed']:.0f}.", ""]
    L += ["## Paired MMPE differences (95% CI)", "", "| a - b | delta (m) | CI |", "|---|---|---|"]
    for k, v in out["boot"].items():
        L.append(f"| {k} | {v['point']:+.2f} | {v['lo']:+.2f}..{v['hi']:+.2f} |")
    L += ["", "## Admissibility per seed (V on [0, 1/4.5 m])", "",
          "| run | seed | V(0) | min V | V(true jam 1/7) | V(1/4.5) | increasing share | admissible |", "|---|---|---|---|---|---|---|---|"]
    for k, lst in out["admiss"].items():
        for s, a in enumerate(lst):
            L.append(f"| {k} | {s} | {a['v_at_0']:.2f} | {a['v_min']:.2f} | {a['v_at_true_jam']:.2f} | "
                     f"{a['v_bumper_to_bumper']:.2f} | {a['frac_increasing']:.2f} | {a['admissible']} |")
    L += ["", "## Learned parameters per seed", "", "| run | params |", "|---|---|"]
    for k, lst in out["params"].items():
        L.append(f"| {k} | " + "; ".join(", ".join(f"{a}={b:.2f}" if b is not None else f"{a}=-" for a, b in p.items())
                                          for p in lst) + " |")
    L += ["", "Truth (world A): vmax 15 m/s, jam spacing 7 m, critical spacing 29.5 m."]
    (ROOT / "results" / "RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
