"""Evaluate every checkpoint under every corruption condition of the paper (toy scale).

Conditions (test scenes, the same random numbers in every condition = paired interventions):
    level_L              full corruption model C_lambda (all 7 error types), finite-difference velocity
    offset_L             jittered positions, CLEAN velocities                       (paper: "offset only")
    velonly_L            clean positions, velocity RE-ESTIMATED from jittered ones   (paper: "vel only")
    both_L               jittered positions + re-estimated velocity                  (paper: "both")
    allnoreest_L         all error types but velocity NOT re-estimated               (paper: "all, no re-est")
    pathvel_L / pathacc_L    velonly_L with only the velocity / only the acceleration feature corrupted
    fdclean              velocity = finite difference of CLEAN positions (estimator alone, no jitter)
    fd_L / kfvel_L / kffull_L / ls_L    position jitter + full re-estimation with finite differences / a
                         constant-velocity Kalman filter (velocity; positions + velocity) / least squares, k = 5
Writes results/summary.json and results/RESULTS.md.
"""
from __future__ import annotations

import argparse
import json
import pickle

import numpy as np
import torch

from tracknoise.features import build_batch, sample_index
from tracknoise.model import motion_metrics
from tracknoise.noise import corrupt, theory
from tracknoise.sim import T_HIST
from train import CFG, ROOT, load, model_from_ckpt

E = CFG["eval"]
ONLY_POS = dict(HEAD_STD=0.0, VEL_STD=0.0, SIZE_STD=0.0, DROP_PROB=0.0, TRUNC_PROB=0.0, IDSWAP_PROB=0.0)


def conditions():
    C = {f"level_{L}": (dict(LEVEL=L), {}) for L in E["levels"]}
    for L in E["paired_levels"]:
        C[f"offset_{L}"] = (dict(ONLY_POS, LEVEL=L, VEL_FROM_POS=False), {})
        C[f"velonly_{L}"] = (dict(ONLY_POS, LEVEL=L, POS_FOR_VEL_ONLY=True), {})
        C[f"both_{L}"] = (dict(ONLY_POS, LEVEL=L), {})
        C[f"allnoreest_{L}"] = (dict(LEVEL=L, VEL_FROM_POS=False), {})
        C[f"pathvel_{L}"] = (dict(ONLY_POS, LEVEL=L, POS_FOR_VEL_ONLY=True), dict(acc_from_clean=True))
        C[f"pathacc_{L}"] = (dict(ONLY_POS, LEVEL=L, POS_FOR_VEL_ONLY=True), dict(vel_feat_clean=True))
        C[f"fd_{L}"] = (dict(ONLY_POS, LEVEL=L, FORCE_FULL_REEST=True), {})
        C[f"kfvel_{L}"] = (dict(ONLY_POS, LEVEL=L, FORCE_FULL_REEST=True, VEL_ESTIMATOR="kf"), {})
        C[f"kffull_{L}"] = (dict(ONLY_POS, LEVEL=L, FORCE_FULL_REEST=True, VEL_ESTIMATOR="kf", KF_POSITIONS=True), {})
        C[f"ls_{L}"] = (dict(ONLY_POS, LEVEL=L, FORCE_FULL_REEST=True, VEL_ESTIMATOR="ls"), {})
    C["fdclean"] = (dict(ONLY_POS, LEVEL=1.0, POS_STD=0.0, POS_RANGE_COEF=0.0, POS_FOR_VEL_ONLY=True), {})
    return C


def noisy_past(d, cfg):
    """Corrupt every test scene once, protecting the current frame of all agents to predict."""
    prot = np.zeros(d["types"].shape, bool)
    s, k = np.nonzero(d["target"] >= 0)
    prot[s, d["target"][s, k]] = True
    rng = np.random.default_rng(E["seed"])
    return corrupt(d["trajs"][:, :, :T_HIST], d["types"], cfg, rng, protect=prot)


@torch.no_grad()
def predict(m, d, past, s_idx, a_idx, feat_kw, drop_vel):
    out_t, out_s, gts = [], [], []
    for i in range(0, len(s_idx), 1024):
        b = build_batch(d["trajs"], past, d["types"], d["poly"], d["pmask"], s_idx[i:i + 1024], a_idx[i:i + 1024],
                        drop_velocity=drop_vel, **feat_kw)
        traj, logit = m(b)
        out_t.append(traj.numpy())
        out_s.append(torch.softmax(logit, -1).numpy())
        gts.append((b["gt"].numpy(), b["gt_heading"].numpy(), b["gt_speed0"].numpy(), b["target_type"].numpy()))
    g = [np.concatenate(x) for x in zip(*gts)]
    return np.concatenate(out_t), np.concatenate(out_s), g


def cv_baseline(d, past, s_idx, a_idx):
    """Constant-velocity extrapolation of the tracker's current position and velocity (one mode)."""
    b = build_batch(d["trajs"], past, d["types"], d["poly"], d["pmask"], s_idx, a_idx)
    v = b["agent"][torch.arange(len(s_idx)), b["target"], -1, 21:23]          # vx, vy (target frame)
    t = torch.arange(1, 81).float() * 0.1
    traj = (v[:, None] * t[None, :, None])[:, None].numpy()
    m = motion_metrics(traj, np.ones((len(s_idx), 1)), b["gt"].numpy(), b["gt_heading"].numpy(),
                       b["gt_speed0"].numpy(), b["target_type"].numpy())
    return {k: v for k, v in m.items() if k not in ("mAP", "per_agent_ade")}


def error_stats(d):
    """Mean |position error| and |velocity error| of the injected noise, by class and range (paper's verification),
    plus the closed-form check (vehicles, range term and white noise off, full re-estimation)."""
    out = {}
    clean = d["trajs"][:, :, :T_HIST]
    real = d["types"][:, 1:] >= 0
    rng_d = np.linalg.norm(clean[:, 1:, :, :2] - clean[:, :1, :, :2], axis=-1)
    for L in (0.25, 0.5, 1.0):
        x = corrupt(clean, d["types"], dict(LEVEL=L, DROP_PROB=0.0, TRUNC_PROB=0.0, IDSWAP_PROB=0.0),
                    np.random.default_rng(1))
        pe = np.linalg.norm(x[:, 1:, :, :2] - clean[:, 1:, :, :2], axis=-1)
        ve = np.linalg.norm(x[:, 1:, :, 7:9] - clean[:, 1:, :, 7:9], axis=-1)
        res = {}
        for c, name in ((0, "vehicle"), (1, "pedestrian")):
            for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 50), (50, 1e9)):
                sel = (d["types"][:, 1:] == c)[..., None] & real[..., None] & (rng_d >= lo) & (rng_d < hi)
                sel[..., 0] = False                                            # first frame has no FD
                if sel.sum() > 50:
                    res[f"{name} {lo}-{hi if hi < 1e9 else 'inf'} m"] = dict(pos=float(pe[sel].mean()),
                                                                             vel=float(ve[sel].mean()), n=int(sel.sum()))
        out[f"lambda_{L}"] = res
    cfg = dict(ONLY_POS, LEVEL=1.0, POS_RANGE_COEF=0.0, FORCE_FULL_REEST=True)
    x = corrupt(clean, d["types"], cfg, np.random.default_rng(2))
    veh = (d["types"] == 0)
    veh[:, 0] = False
    vel_e = (x[..., 7:9] - clean[..., 7:9])[veh][:, 2:]                        # frames 2.. (FD defined)
    acc_x = np.diff(x[..., 7:9], axis=2) / 0.1
    acc_c = np.diff(clean[..., 7:9], axis=2) / 0.1
    acc_e = (acc_x - acc_c)[veh][:, 2:]
    th = theory()
    # CV extrapolation error over 8 s from the last frame (the positions' own error included)
    out["closed_form"] = dict(vel_sd_theory=float(th["vel"]), vel_sd_empirical=float(vel_e.std()),
                              acc_sd_theory=float(th["acc"]), acc_sd_empirical=float(acc_e.std()),
                              pos_sd=0.15, cv8s_sd_theory=float(th["cv"]))
    return out


def boot_diff(a_fn, b_fn, groups, n=300, seed=0):
    """Paired bootstrap over test scenes of f(model A) - f(model B); a_fn / b_fn take an index array."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    ds = []
    for _ in range(n):
        pick = np.concatenate([pos[g] for g in rng.choice(ug, len(ug))])
        ds.append(a_fn(pick) - b_fn(pick))
    return float(np.mean(ds)), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def run_part(part, n_parts):
    """Evaluate every n_parts-th condition (run the parts in parallel, then --merge)."""
    torch.set_num_threads(1)
    d = load("test")
    s_idx, a_idx = sample_index(d["target"])
    ckpts = sorted((ROOT / "results/ckpt").glob("*.pt"))
    models = {p.stem: model_from_ckpt(p) for p in ckpts}
    C = conditions()
    R, store = {}, {}
    keep = {"level_0.0", "level_1.0"}
    for j, (cname, (ncfg, fkw)) in enumerate(C.items()):
        if j % n_parts != part:
            continue
        past = noisy_past(d, ncfg)
        R.setdefault("cv", {})[cname] = cv_baseline(d, past, s_idx, a_idx)
        for mname, (m, ck) in models.items():
            traj, sc, g = predict(m, d, past, s_idx, a_idx, fkw, ck["drop_vel"])
            met = motion_metrics(traj, sc, *g)
            ade = met.pop("per_agent_ade")
            # per class minADE
            met["minADE_veh"] = float(ade[g[3] == 0].mean())
            met["minADE_ped"] = float(ade[g[3] == 1].mean())
            R.setdefault(mname, {})[cname] = met
            if cname in keep and mname.split("_")[0] in ("clean", "mix"):
                store[(mname, cname)] = (traj.astype(np.float16), sc, g)
        print(cname, {k: round(v[cname]["mAP"], 4) for k, v in R.items() if k != "cv"}, flush=True)
    pickle.dump(dict(R=R, store=store), open(ROOT / f"results/raw_part{part}.pkl", "wb"))


def merge(n_parts):
    d = load("test")
    s_idx, _ = sample_index(d["target"])
    C = conditions()
    R, store = {}, {}
    for p in range(n_parts):
        raw = pickle.load(open(ROOT / f"results/raw_part{p}.pkl", "rb"))
        for m, v in raw["R"].items():
            R.setdefault(m, {}).update(v)
        store.update(raw["store"])
    R = {m: {c: v[c] for c in C} for m, v in R.items()}               # condition order
    # aggregates over seeds
    agg = {}
    for var in ("clean", "mix", "aug", "novel"):
        names = [k for k in R if k.startswith(var + "_s")]
        if not names:
            continue
        agg[var] = {}
        for cname in C:
            agg[var][cname] = {met: (float(np.mean([R[n][cname][met] for n in names])),
                                     float(np.std([R[n][cname][met] for n in names])))
                               for met in R[names[0]][cname]}
        agg[var]["_n_seeds"] = len(names)
    # paired bootstrap: mix vs clean (seed 0..2 matched) at lambda = 1 and 0, mAP and minADE
    boots = {}
    for L in (0.0, 1.0):
        for met in ("mAP", "minADE"):
            vals = []
            for sd in range(3):
                a, b = store.get((f"mix_s{sd}", f"level_{L}")), store.get((f"clean_s{sd}", f"level_{L}"))
                if a is None or b is None:
                    continue

                def f(st, idx, met=met):
                    t, s_, g = st
                    mm = motion_metrics(t[idx].astype(np.float32), s_[idx], *(x[idx] for x in g))
                    return mm[met]
                vals.append(boot_diff(lambda i: f(a, i), lambda i: f(b, i), s_idx, n=150, seed=sd))
            if vals:
                boots[f"mix - clean | level_{L} | {met}"] = [float(np.mean([v[k] for v in vals])) for k in range(3)]
    S = dict(per_model=R, agg=agg, boot=boots, errors=error_stats(d), n_test_agents=int(len(s_idx)),
             n_test_scenes=int(d["trajs"].shape[0]))
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(S)


def write_md(S):
    A, L = S["agg"], []
    f = lambda v: f"{v[0]:.4f} ({v[1]:.4f})" if v[1] > 0 else f"{v[0]:.4f}"
    L.append(f"# Results (synthetic intersections; {S['n_test_agents']} test agents in {S['n_test_scenes']} scenes)\n")
    L.append("Neural rows: mean (sd) over seeds (clean / mix: 3 seeds, aug / novel: 1). mAP is 'mAP-lite' (Waymo "
             "thresholds at 3/5/8 s, no trajectory-type buckets).\n")
    L.append("## Severity sweep (full corruption model)\n")
    L.append("| training | metric | " + " | ".join(f"lambda {x}" for x in E["levels"]) + " | mean over 0-1 |")
    L.append("|---|---|" + "---|" * (len(E["levels"]) + 1))
    for var in A:
        for met in ("mAP", "minADE", "MissRate"):
            row = [A[var][f"level_{x}"][met] for x in E["levels"]]
            mean = np.mean([A[var][f"level_{x}"][met][0] for x in E["mean_levels"]])
            L.append(f"| {var} | {met} | " + " | ".join(f(v) for v in row) + f" | {mean:.4f} |")
    cv = S["per_model"]["cv"]
    L.append("| constant velocity (1 mode) | minADE | " + " | ".join(f"{cv[f'level_{x}']['minADE']:.4f}"
                                                                     for x in E["levels"]) + " | |")
    L.append("\n## Paired interventions: relative mAP change vs clean input\n")
    L.append("| training | lambda | offset only | vel only | both | all | all, no re-est |")
    L.append("|---|---|---|---|---|---|---|")
    for var in A:
        base = A[var]["level_0.0"]["mAP"][0]
        for lam in E["paired_levels"]:
            r = [A[var][f"{c}_{lam}"]["mAP"][0] / base - 1 for c in ("offset", "velonly", "both")] + \
                [A[var][f"level_{lam}"]["mAP"][0] / base - 1, A[var][f"allnoreest_{lam}"]["mAP"][0] / base - 1]
            L.append(f"| {var} | {lam} | " + " | ".join(f"{100 * x:+.1f}%" for x in r) + " |")
    L.append("\n## Feature pathways (clean positions, velocity re-derived from jittered positions)\n")
    L.append("| training | lambda | velocity + acceleration | velocity feature only | acceleration feature only |")
    L.append("|---|---|---|---|---|")
    for var in A:
        base = A[var]["level_0.0"]["mAP"][0]
        for lam in E["paired_levels"]:
            r = [A[var][f"{c}_{lam}"]["mAP"][0] / base - 1 for c in ("velonly", "pathvel", "pathacc")]
            L.append(f"| {var} | {lam} | " + " | ".join(f"{100 * x:+.1f}%" for x in r) + " |")
    L.append("\n## Velocity estimators (position jitter, full re-estimation): mAP (relative to clean input)\n")
    L.append("| training | lambda | finite difference | least squares k=5 | Kalman velocity | Kalman pos+vel |")
    L.append("|---|---|---|---|---|---|")
    for var in A:
        base = A[var]["level_0.0"]["mAP"][0]
        for lam in E["paired_levels"]:
            r = [A[var][f"{c}_{lam}"]["mAP"][0] for c in ("fd", "ls", "kfvel", "kffull")]
            L.append(f"| {var} | {lam} | " + " | ".join(f"{x:.4f} ({100 * (x / base - 1):+.1f}%)" for x in r) + " |")
    L.append("\nFinite difference of CLEAN positions (estimator alone): " + ", ".join(
        f"{var} {A[var]['fdclean']['mAP'][0]:.4f} vs clean input {A[var]['level_0.0']['mAP'][0]:.4f}" for var in A))
    L.append("\n## Paired bootstrap (95% CI over test scenes, averaged over the 3 seed pairs)\n")
    for k, v in S["boot"].items():
        L.append(f"* {k}: {v[0]:+.4f} ({v[1]:+.4f} .. {v[2]:+.4f})")
    e = S["errors"]
    L.append("\n## Injected error magnitudes (mean |error|, valid past frames of non-ego agents)\n")
    L.append("| lambda | class, range | position (m) | velocity (m/s) |")
    L.append("|---|---|---|---|")
    for lam in ("0.25", "0.5", "1.0"):
        for k, v in e[f"lambda_{lam}"].items():
            L.append(f"| {lam} | {k} | {v['pos']:.3f} | {v['vel']:.3f} |")
    cf = e["closed_form"]
    L.append(f"\nClosed form (vehicles, sigma 0.15 m, rho 0.8, dt 0.1 s, full re-estimation): velocity sd per axis "
             f"theory {cf['vel_sd_theory']:.3f} m/s, measured {cf['vel_sd_empirical']:.3f}; acceleration sd theory "
             f"{cf['acc_sd_theory']:.2f} m/s^2, measured {cf['acc_sd_empirical']:.2f}; 8 s constant-velocity "
             f"extrapolation sd {cf['cv8s_sd_theory']:.2f} m.")
    L.append("\n## Per model, all conditions (mAP / minADE)\n")
    names = [k for k in S["per_model"] if k != "cv"]
    L.append("| condition | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for c in S["per_model"][names[0]]:
        L.append(f"| {c} | " + " | ".join(f"{S['per_model'][n][c]['mAP']:.4f} / {S['per_model'][n][c]['minADE']:.3f}"
                                         for n in names) + " |")
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--n_parts", type=int, default=2)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        merge(a.n_parts)
    elif a.part >= 0:
        run_part(a.part, a.n_parts)
    else:
        for p in range(a.n_parts):
            run_part(p, a.n_parts)
        merge(a.n_parts)
