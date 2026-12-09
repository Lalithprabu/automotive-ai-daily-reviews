"""Evaluation of the frozen base predictor and PAMR (warp / select ablations) on the synthetic intersection.

    python evaluate.py --part tune --seed 0 --family joint   # grid over (lam, w, p_min) on VAL, picks the setting
    python evaluate.py --part test --seed 0 --family joint   # all variants on TEST with the val-chosen setting
    python evaluate.py --part report                         # results/summary.json + results/RESULTS.md
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import torch

from pamr.models import PAMR, orders, traj_peak_braking
from train import ROOT, load, load_models

VARIANTS = dict(base=(False, False), select_only=(False, True), warp_only=(True, False), pamr=(True, True))


def context(d):
    """Current positions, headings and speeds from a window dict -> torch tensors."""
    X = torch.from_numpy(d["X"])
    cur = torch.from_numpy(d["C"])
    vel = X[:, :, -1, 2:4] * 15.0
    speed = vel.norm(dim=-1)
    lane = torch.tensor([[0.0, 1.0], [1.0, 0.0]]).expand(len(X), 2, 2)
    heading = torch.where(speed[..., None] > 0.3, vel / speed.clamp_min(1e-6)[..., None], lane)
    return X, cur, heading, speed


@torch.no_grad()
def predict(base, prec, d):
    X, cur, heading, speed = context(d)
    disp, logits = base(X)
    modes = disp + cur[:, None, :, None]                                        # absolute positions (N, K, 2, T, 2)
    return dict(X=X, cur=cur, heading=heading, speed=speed, modes=modes, logits=logits, prec=prec(X))


def metrics(S, top1, gt, gt_order, mask=None):
    """S (N, K, 2, T, 2) final set, top1 (N,), gt (N, 2, T, 2) absolute, gt_order (N,)."""
    if mask is not None:
        S, top1, gt, gt_order = S[mask], top1[mask], gt[mask], gt_order[mask]
    err = (S - gt[:, None]).norm(dim=-1)                                       # (N, K, 2, T)
    ade = err.mean((2, 3))
    fde = err[..., -1].mean(2)
    o = orders(S)                                                               # (N, K)
    cov = (o == gt_order[:, None]).any(1)
    collapse = (o == o[:, :1]).all(1)
    top_o = o[torch.arange(len(o)), top1]
    bad = cov & (top_o != gt_order)
    return dict(n=int(len(S)), minADE=float(ade.min(1).values.mean()), minFDE=float(fde.min(1).values.mean()),
                top1_ADE=float(ade[torch.arange(len(S)), top1].mean()), coverage=float(cov.float().mean()),
                collapse=float(collapse.float().mean()), bad_winner=float(bad.float().sum() / cov.float().sum()),
                top1_order_acc=float((top_o == gt_order).float().mean()))


def run_variant(p, pamr, variant):
    w, s = VARIANTS[variant]
    if variant == "base":
        return p["modes"], p["logits"].argmax(1), torch.zeros(p["modes"].shape[:2], dtype=torch.bool), None
    S, LP, top1, warped, brake = pamr(p["cur"], p["modes"], p["logits"], p["prec"], p["heading"], p["speed"],
                                      use_warp=w, use_select=s)
    return S, top1, warped, brake


def gt_of(d):
    return torch.from_numpy(d["Y"]) + torch.from_numpy(d["C"])[:, :, None], torch.from_numpy(d["O"])


def tune(seed, family):
    base, prec = load_models(seed, family)
    d = load("val")
    p = predict(base, prec, d)
    gt, go = gt_of(d)
    ref = metrics(p["modes"], p["logits"].argmax(1), gt, go)
    rows = []
    for lam, w, pm in itertools.product([0.0, 0.5, 1.0, 2.0, 4.0], [0.0, 1.0, 2.0], [0.1, 0.2, 0.3]):
        S, top1, _, _ = run_variant(p, PAMR(lam, w, pm), "pamr")
        m = metrics(S, top1, gt, go)
        m.update(lam=lam, w=w, p_min=pm)
        rows.append(m)
    # pre-declared rule: highest top-1 order accuracy with minADE <= +1 % and top-1 ADE <= +3 % of the base model
    ok = [r for r in rows if r["minADE"] <= 1.01 * ref["minADE"] and r["top1_ADE"] <= 1.03 * ref["top1_ADE"]]
    best = max(ok or rows, key=lambda r: (r["top1_order_acc"], r["coverage"]))
    json.dump(dict(ref=ref, grid=rows, best=best), open(ROOT / f"results/tune_{family}_seed{seed}.json", "w"), indent=1)
    print("base", ref)
    print("chosen", best)


def test(seed, family):
    base, prec = load_models(seed, family)
    cfg = json.load(open(ROOT / f"results/tune_{family}_seed{seed}.json"))["best"]
    pamr = PAMR(cfg["lam"], cfg["w"], cfg["p_min"])
    d = load("test")
    p = predict(base, prec, d)
    gt, go = gt_of(d)
    con = torch.from_numpy(d["contested"])
    # windows where the precedence is still genuinely open: the precedence net is unsure (max prob < 0.9)
    unsure = p["prec"].softmax(1).max(1).values < 0.9
    out = dict(cfg=cfg, prec_acc=float((p["prec"].argmax(1) == go).float().mean()))
    for v in VARIANTS:
        S, top1, warped, brake = run_variant(p, pamr, v)
        out[v] = dict(all=metrics(S, top1, gt, go), contested=metrics(S, top1, gt, go, con),
                      open=metrics(S, top1, gt, go, unsure))
        if brake is not None and warped.any():
            b = brake[warped]
            out[v]["warped"] = dict(frac_scenes=float(warped.any(1).float().mean()),
                                    frac_top1_warped=float(warped[torch.arange(len(top1)), top1].float().mean()),
                                    brake_mean=float(b.mean()), brake_p95=float(b.quantile(0.95)))
        print(v, json.dumps(out[v]["all"]))
    # braking realism reference: the same estimator on the base model's own modes
    N, K, _, T, _ = p["modes"].shape
    bb = torch.stack([traj_peak_braking(p["cur"][:, a].repeat_interleave(K, 0), p["modes"][:, :, a].reshape(N * K, T, 2))
                      for a in range(2)], 1).amax(1)
    out["base_mode_brake"] = dict(mean=float(bb.mean()), p95=float(bb.quantile(0.95)))
    # latency: one scene at a time (the deployment case) and the full test batch
    t = []
    for i in range(300):
        q = {k: v[i:i + 1] for k, v in p.items()}
        t0 = time.perf_counter()
        run_variant(q, pamr, "pamr")
        t.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    run_variant(p, pamr, "pamr")
    out["latency"] = dict(single_median_ms=1e3 * float(np.median(t)), single_p99_ms=1e3 * float(np.quantile(t, 0.99)),
                          batch_ms_per_scene=1e3 * (time.perf_counter() - t0) / len(go))
    out["frac_unsure"] = float(unsure.float().mean())
    json.dump(out, open(ROOT / f"results/test_{family}_seed{seed}.json", "w"), indent=1)
    print(out["latency"])


def report():
    lines = ["# Results (toy PAMR, synthetic unprotected intersection)", "",
             "Two frozen K = 6 base-predictor families (JOINT: one MLP emits 6 joint 2-agent modes, winner-take-all; "
             "MARGINAL: 6 modes per agent, joint = the 6 most likely pairs), 3 seeds each. PAMR setting chosen on VAL "
             "per seed by a pre-declared rule (max top-1 order accuracy with minADE <= +1 % and top-1 ADE <= +3 %). "
             "TEST: 1,600 episodes, 16,904 windows. Mean over seeds [min..max]; percentages for the diagnostics.", ""]
    full = {}
    for fam in ("joint", "marginal"):
        summ, fl = report_family(fam)
        full[fam] = summ
        lines += fl
    json.dump(full, open(ROOT / "results/summary.json", "w"), indent=1)
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def report_family(fam):
    R = [json.load(open(ROOT / f"results/test_{fam}_seed{s}.json")) for s in range(3)]
    keys = ["minADE", "minFDE", "top1_ADE", "coverage", "collapse", "bad_winner", "top1_order_acc"]
    summ = {}
    lines = [f"# Family: {fam.upper()}", ""]
    for sub, title in (("all", "All test windows"), ("contested", "Contested scenes (|free-flow arrival gap| < 1 s)"),
                       ("open", "Open windows (precedence net max prob < 0.9)")):
        lines += [f"## {fam}: {title} (n = {R[0]['base'][sub]['n']})", "",
                  "| variant | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        for v in VARIANTS:
            cells = []
            for k in keys:
                vals = np.array([r[v][sub][k] for r in R])
                summ.setdefault(sub, {}).setdefault(v, {})[k] = float(vals.mean())
                pct = k not in ("minADE", "minFDE", "top1_ADE")
                f = (lambda x: f"{100 * x:.1f} %") if pct else (lambda x: f"{x:.3f}")
                cells.append(f"{f(vals.mean())} [{f(vals.min())}..{f(vals.max())}]" if v in ("base", "pamr")
                             else f(vals.mean()))
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
        lines.append("")
    zero = dict(frac_scenes=0.0, frac_top1_warped=0.0, brake_mean=float("nan"), brake_p95=float("nan"))
    W = [r["pamr"].get("warped", zero) for r in R]
    lat = [r["latency"] for r in R]
    summ["warped"] = {k: float(np.nanmean([w[k] for w in W])) if any(w[k] == w[k] for w in W) else float("nan")
                      for k in zero}
    summ["latency"] = {k: float(np.mean([l[k] for l in lat])) for k in lat[0]}
    summ["cfg"] = [r["cfg"] for r in R]
    summ["prec_acc"] = float(np.mean([r["prec_acc"] for r in R]))
    summ["frac_unsure"] = float(np.mean([r["frac_unsure"] for r in R]))
    summ["base_mode_brake"] = {k: float(np.mean([r["base_mode_brake"][k] for r in R])) for k in ("mean", "p95")}
    lines += [f"## {fam}: warped modes kept by PAMR", "",
              f"* scenes with >= 1 warped mode: {100 * summ['warped']['frac_scenes']:.1f} %; top-1 is a warped mode: "
              f"{100 * summ['warped']['frac_top1_warped']:.1f} %",
              f"* peak braking of kept warped modes: mean {summ['warped']['brake_mean']:.2f} m/s^2, P95 "
              f"{summ['warped']['brake_p95']:.2f} m/s^2 (cap 8); the base model's own modes: mean "
              f"{summ['base_mode_brake']['mean']:.2f}, P95 {summ['base_mode_brake']['p95']:.2f} m/s^2",
              f"* chosen settings (lam, w, p_min) per seed: " + ", ".join(f"({c['lam']}, {c['w']}, {c['p_min']})"
                                                                         for c in summ["cfg"]),
              f"* precedence net top-1 accuracy (test): {100 * summ['prec_acc']:.1f} %; open windows: "
              f"{100 * summ['frac_unsure']:.1f} % of test", "",
              f"## {fam}: latency (CPU, 1 thread, PAMR post-hoc stage only)", "",
              f"* one scene: median {summ['latency']['single_median_ms']:.1f} ms, P99 "
              f"{summ['latency']['single_p99_ms']:.1f} ms; batched: {summ['latency']['batch_ms_per_scene']:.3f} ms/scene", ""]
    return summ, lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["tune", "test", "report"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", choices=["joint", "marginal"], default="joint")
    a = ap.parse_args()
    torch.set_num_threads(1)
    dict(tune=lambda: tune(a.seed, a.family), test=lambda: test(a.seed, a.family), report=report)[a.part]()
