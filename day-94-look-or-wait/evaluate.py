"""Evaluate dispersion-gated sensing on 4,000 held-out synthetic snapshots.

For each trained planner (VLA-lite, TruncDiff-lite; 2 seeds each):
    1. predictiveness  Spearman rho between front-camera split-half dispersion and the executed plan's error
                       (vs. the planner's OWN uncertainty: token entropy / mode-based 1 - max p)
    2. camera gain     ADE(front) - ADE(all 4 cameras) per scene, by dispersion quartile
    3. LOOK gate       threshold calibrated on validation to a 30 % camera-on rate; share of the total camera benefit
                       captured on test (random gating captures ~30 %, the oracle the top-30 % gains)
    4. WAIT / defer    risk-coverage of the front-only plan sorted by dispersion; AURC and the share of the
                       random -> oracle gap closed
    5. dose-response   share of the late-horizon (3 s) error gap closed by tele only / sides only
    6. audits          same-half vs split-half; shuffled-scene null; partial rho controlling for ego speed and for
                       the number of visible agents; n per half 2 / 4 / 8
    python evaluate.py
"""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from lookorwait.models import calibrate_threshold, dispersion, medoid, plan_error, split_half
from train import ROOT, load, load_model, pick

K = 16
CFGS = (0, 1, 2, 4, 6, 7)
RUNS = ("vla_s0", "vla_s1", "diff_s0", "diff_s1")
NB = 1000


@torch.no_grad()
def run_cfg(net, D, cfg, seed=0, bs=250):
    torch.manual_seed(seed + 1000 * cfg)
    n = len(D["gt"])
    S_all, own_all = [], []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n))
        c = torch.full((len(idx),), cfg, dtype=torch.long)
        S, own = net.sample(*pick(D, idx, c), k=K)
        S_all.append(S)
        _, ou = net.sample(*pick(D, idx, c), k=1, greedy=True)
        own_all.append(ou.reshape(len(idx), -1)[:, 0])
    S = torch.cat(S_all)
    disp, plan = split_half(S)
    ade, fde = plan_error(plan, D["gt"])
    same_disp = dispersion(S[:, K // 2:])
    return dict(S=S, disp=disp.numpy(), same=same_disp.numpy(), ade=ade.numpy(), fde=fde.numpy(),
                own=torch.cat(own_all).numpy(), plan=plan)


def partial_spearman(x, y, z):
    """Spearman partial correlation of x and y given covariates z (n, k), via ranked residuals."""
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in np.atleast_2d(z.T)])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def captured(score, gain, tau):
    on = score > tau
    return float(on.mean()), float(gain[on].sum() / gain.sum())


def aurc(score, err):
    o = np.argsort(score, kind="stable")
    cum = np.cumsum(err[o]) / np.arange(1, len(err) + 1)
    return float(cum.mean())


def gap_closed(score, err):
    a_r = float(err.mean())
    a_o = aurc(err, err)
    return (a_r - aurc(score, err)) / (a_r - a_o)


def boot(fn, n, rng, nb=NB):
    vals = [fn(rng.integers(0, n, n)) for _ in range(nb)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate_run(run, va, te):
    net = load_model(run)
    seed = int(run[-1])
    R = {c: run_cfg(net, te, c, seed) for c in CFGS}
    V0 = run_cfg(net, va, 0, seed + 7)
    F, A = R[0], R[7]
    gain = F["ade"] - A["ade"]
    rng = np.random.default_rng(seed)
    n = len(gain)
    out = dict(run=run)
    out["ade"] = {str(c): float(R[c]["ade"].mean()) for c in CFGS}
    out["fde"] = {str(c): float(R[c]["fde"].mean()) for c in CFGS}
    # 1. predictiveness
    out["rho_disp"] = float(spearmanr(F["disp"], F["ade"])[0])
    out["rho_disp_ci"] = boot(lambda i: spearmanr(F["disp"][i], F["ade"][i])[0], n, rng)
    out["rho_own"] = float(spearmanr(F["own"], F["ade"])[0])
    out["rho_own_ci"] = boot(lambda i: spearmanr(F["own"][i], F["ade"][i])[0], n, rng)
    out["rho_diff_ci"] = boot(lambda i: spearmanr(F["disp"][i], F["ade"][i])[0] - spearmanr(F["own"][i], F["ade"][i])[0], n, rng)
    out["rho_disp_all4"] = float(spearmanr(A["disp"], A["ade"])[0])
    out["rho_disp_gain"] = float(spearmanr(F["disp"], gain)[0])
    # 2. gain by quartile
    q = np.quantile(F["disp"], [0.25, 0.5, 0.75])
    bins = np.digitize(F["disp"], q)
    out["gain_by_quartile"] = [float(gain[bins == b].mean()) for b in range(4)]
    out["disp_quartile_edges"] = [float(v) for v in q]
    out["gain_mean"] = float(gain.mean())
    # 3. LOOK gate at 30 %
    tau = calibrate_threshold(V0["disp"], 0.30)
    tau_own = calibrate_threshold(V0["own"], 0.30)
    out["tau"] = tau
    out["gate_rate"], out["gate_captured"] = captured(F["disp"], gain, tau)
    out["gate_captured_ci"] = boot(lambda i: captured(F["disp"][i], gain[i], tau)[1], n, rng)
    out["own_rate"], out["own_captured"] = captured(F["own"], gain, tau_own)
    k30 = int(round(0.3 * n))
    top = np.argsort(-gain)[:k30]
    out["oracle_captured_30"] = float(gain[top].sum() / gain.sum())
    out["gated_ade"] = float(np.where(F["disp"] > tau, A["ade"], F["ade"]).mean())
    rr = np.random.default_rng(5).random(n) < out["gate_rate"]
    out["random_captured"] = float(gain[rr].sum() / gain.sum())
    # 4. WAIT / deferral
    out["aurc"] = dict(random=float(F["ade"].mean()), disp=aurc(F["disp"], F["ade"]), own=aurc(F["own"], F["ade"]),
                       oracle=aurc(F["ade"], F["ade"]))
    out["defer_gap_closed"] = gap_closed(F["disp"], F["ade"])
    out["defer_gap_closed_own"] = gap_closed(F["own"], F["ade"])
    out["defer_gap_closed_ci"] = boot(lambda i: gap_closed(F["disp"][i], F["ade"][i]), n, rng, 300)
    # 5. dose-response (late horizon)
    gap3 = F["fde"].mean() - A["fde"].mean()
    out["late_gap"] = float(gap3)
    out["dose"] = {nm: float((F["fde"].mean() - R[c]["fde"].mean()) / gap3)
                   for nm, c in (("tele", 1), ("left", 2), ("right", 4), ("sides", 6), ("all", 7))}
    out["dose_ade"] = {nm: float((F["ade"].mean() - R[c]["ade"].mean()) / (F["ade"].mean() - A["ade"].mean()))
                       for nm, c in (("tele", 1), ("sides", 6))}
    # 6. audits
    out["rho_same_half"] = float(spearmanr(F["same"], F["ade"])[0])
    sh = np.random.default_rng(11).permutation(n)
    out["rho_shuffled"] = float(spearmanr(F["disp"][sh], F["ade"])[0])
    v0 = te["ego"][:, 0, 0].numpy()
    nvis = te["msk"][:, 0].sum(-1).numpy().astype(float)
    out["rho_partial_speed"] = partial_spearman(F["disp"], F["ade"], v0[:, None])
    out["rho_partial_speed_nvis"] = partial_spearman(F["disp"], F["ade"], np.column_stack([v0, nvis]))
    out["rho_speed_only"] = float(spearmanr(v0, F["ade"])[0])
    S = F["S"]
    hs = {}
    for h in (2, 4, 8):
        d = dispersion(S[:, :h]).numpy()
        hs[str(h)] = float(spearmanr(d, F["ade"])[0])
    out["rho_by_half_size"] = hs
    meta = te["meta"].numpy()
    groups = dict(cmd_lane_change=meta[:, 4] > 0, yield_=meta[:, 1] > 0, lead_brake=meta[:, 3] > 0,
                  ped_stop=meta[:, 2] > 0, none=(meta[:, 1] + meta[:, 2] + meta[:, 3] + meta[:, 4]) == 0)
    out["by_scenario"] = {k: dict(n=int(m.sum()), ade_front=float(F["ade"][m].mean()), ade_all=float(A["ade"][m].mean()),
                                  disp=float(F["disp"][m].mean()), gate_on=float((F["disp"][m] > tau).mean()))
                          for k, m in groups.items()}
    # constant-velocity reference
    vy = te["ego"][:, 0, 0].numpy() * 15.0
    cv = np.stack([np.zeros((n, 6)), vy[:, None] * np.arange(1, 7)[None] * 0.5], -1)
    out["cv_ade"] = float(np.linalg.norm(cv - te["gt"].numpy(), axis=-1).mean())
    np.savez_compressed(ROOT / f"results/per_scene_{run}.npz", disp=F["disp"], own=F["own"], ade_f=F["ade"],
                        ade_a=A["ade"], fde_f=F["fde"], fde_a=A["fde"], tau=tau)
    return out


def mean_runs(rs, key):
    vals = [r[key] for r in rs]
    if isinstance(vals[0], dict):
        return {k: float(np.mean([v[k] for v in vals])) if not isinstance(vals[0][k], dict) else None for k in vals[0]}
    if isinstance(vals[0], list):
        return [float(np.mean([v[i] for v in vals])) for i in range(len(vals[0]))]
    return float(np.mean(vals))


def write_md(S):
    L = ["# Results (synthetic driving snapshots; test: 4,000 held-out scenes, K = 16 samples = 2 halves of 8)", ""]
    for fam, nm in (("vla", "VLA-lite (autoregressive tokens)"), ("diff", "TruncDiff-lite (anchors + truncated denoising)")):
        rs = [S["runs"][r] for r in RUNS if r.startswith(fam)]
        L += [f"## {nm}", ""]
        L += ["| metric | " + " | ".join(r["run"] for r in rs) + " | mean |", "|---|" + "---|" * (len(rs) + 1)]
        rows = [("ADE front only (m)", lambda r: r["ade"]["0"]), ("ADE all 4 cameras (m)", lambda r: r["ade"]["7"]),
                ("ADE front+tele (m)", lambda r: r["ade"]["1"]), ("ADE front+sides (m)", lambda r: r["ade"]["6"]),
                ("FDE@3s front / all (m)", None),
                ("rho(dispersion, error), front", lambda r: r["rho_disp"]),
                ("rho(own uncertainty, error), front", lambda r: r["rho_own"]),
                ("camera gain Q1 (m)", lambda r: r["gain_by_quartile"][0]),
                ("camera gain Q4 (m)", lambda r: r["gain_by_quartile"][3]),
                ("LOOK: camera-on rate", lambda r: r["gate_rate"]),
                ("LOOK: benefit captured (dispersion)", lambda r: r["gate_captured"]),
                ("LOOK: benefit captured (own unc.)", lambda r: r["own_captured"]),
                ("LOOK: benefit captured (random)", lambda r: r["random_captured"]),
                ("LOOK: benefit captured (oracle 30 %)", lambda r: r["oracle_captured_30"]),
                ("WAIT: oracle gap closed (dispersion)", lambda r: r["defer_gap_closed"]),
                ("WAIT: oracle gap closed (own unc.)", lambda r: r["defer_gap_closed_own"]),
                ("late gap closed by tele", lambda r: r["dose"]["tele"]),
                ("late gap closed by sides", lambda r: r["dose"]["sides"]),
                ("audit: rho same-half", lambda r: r["rho_same_half"]),
                ("audit: rho shuffled scenes", lambda r: r["rho_shuffled"]),
                ("audit: partial rho | speed, #visible", lambda r: r["rho_partial_speed_nvis"])]
        for lab, f in rows:
            if f is None:
                L.append(f"| {lab} | " + " | ".join(f"{r['fde']['0']:.2f} / {r['fde']['7']:.2f}" for r in rs) + " | |")
                continue
            v = [f(r) for r in rs]
            L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + f" | **{np.mean(v):.3f}** |")
        L.append("")
        for r in rs:
            L.append(f"* {r['run']}: rho CI {r['rho_disp_ci'][0]:.3f}..{r['rho_disp_ci'][1]:.3f}; own CI "
                     f"{r['rho_own_ci'][0]:.3f}..{r['rho_own_ci'][1]:.3f}; disp - own CI {r['rho_diff_ci'][0]:+.3f}.."
                     f"{r['rho_diff_ci'][1]:+.3f}; captured CI {r['gate_captured_ci'][0]:.3f}..{r['gate_captured_ci'][1]:.3f}; "
                     f"defer CI {r['defer_gap_closed_ci'][0]:.3f}..{r['defer_gap_closed_ci'][1]:.3f}; gain by quartile "
                     + " / ".join(f"{g:+.2f}" for g in r["gain_by_quartile"]) + f"; dose {json.dumps({k: round(v, 3) for k, v in r['dose'].items()})}"
                     f"; rho by half size {r['rho_by_half_size']}; by scenario "
                     + "; ".join(f"{k} n={v['n']} F {v['ade_front']:.2f} A {v['ade_all']:.2f} on {v['gate_on']:.2f}"
                                 for k, v in r["by_scenario"].items()))
        L.append("")
    L.append(f"Constant-velocity reference ADE: {S['runs'][RUNS[0]]['cv_ade']:.2f} m.")
    L.append("")
    L.append("*Paper (abstract, 10B driving VLA, forward camera, 768 held-out scenes):* rho = +0.33; camera gain "
             "+0.58 -> +1.49 m across dispersion quartiles; 30 % camera-on captures 43 % of the benefit; deferral closes "
             "43 % of the oracle risk-coverage gap; tele closes 86 % and two side cameras 34 % of the late-horizon gap.")
    (ROOT / "results/RESULTS.md").write_text("\n".join(L) + "\n")


def main():
    torch.set_num_threads(2)
    va, te = load("val"), load("test")
    S = dict(runs={})
    for r in RUNS:
        S["runs"][r] = evaluate_run(r, va, te)
        print(r, json.dumps({k: v for k, v in S["runs"][r].items() if k != "by_scenario"})[:1500], flush=True)
    for fam in ("vla", "diff"):
        rs = [S["runs"][r] for r in RUNS if r.startswith(fam)]
        S[fam] = {k: mean_runs(rs, k) for k in ("rho_disp", "rho_own", "gain_by_quartile", "gate_rate", "gate_captured",
                                                 "own_captured", "oracle_captured_30", "random_captured",
                                                 "defer_gap_closed", "defer_gap_closed_own", "late_gap", "ade", "fde",
                                                 "dose", "rho_same_half", "rho_shuffled", "rho_partial_speed_nvis",
                                                 "gated_ade")}
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(S)
    print(open(ROOT / "results/RESULTS.md").read())


if __name__ == "__main__":
    main()
