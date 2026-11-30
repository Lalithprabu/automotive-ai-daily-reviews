"""Evaluate every stage on the held-out test simulation -> results/summary.json and results/RESULTS.md.

    python evaluate.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from octr.model import OCTR2A, constant_velocity, ipm_fusion
from octr.sim import CLASSES, T_OBS, detect, make_cameras, match, view_token
from train import ROOT, frame_samples, load, load_fc, load_proj, project_split, view_mask, window_tensors

SEEDS = (0, 1, 2)
rng = np.random.default_rng(86)


def boot(per_agent_a, per_agent_b=None, n=1000):
    """95% CI of the mean (or of the mean difference b - a) by resampling AGENTS. Inputs: dict agent -> list."""
    keys = sorted(per_agent_a)
    A = [np.asarray(per_agent_a[k]) for k in keys]
    B = [np.asarray(per_agent_b[k]) for k in keys] if per_agent_b is not None else None
    out = []
    for _ in range(n):
        s = rng.integers(0, len(keys), len(keys))
        a = np.concatenate([A[j] for j in s])
        out.append(np.concatenate([B[j] for j in s]).mean() - a.mean() if B is not None else a.mean())
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def by_agent(agent, v):
    d = {}
    for a, x in zip(agent, v):
        d.setdefault(int(a), []).append(float(x))
    return d


def main():
    torch.set_num_threads(2)
    (D,) = load("test")
    S = dict(n_agents=int(len(D["X"])), n_frames=int(D["obs"].sum()), duplicates=int(D["dup"]))
    # ------------------------------------------------------------------ stage 1: projection error per agent-frame
    tok, cls, gt, mm = frame_samples([D])
    agent = np.where(D["obs"])[0]
    both = (tok[:, 0, 8] > 0) & (tok[:, 1, 8] > 0)
    S["frac_both_views"], S["mismatch_rate"] = float(both.float().mean()), float(mm.float().mean())
    S["mismatch_rate_both"] = float(mm[both].float().mean())
    errs = {}
    with torch.no_grad():
        seenA = tok[:, 0, 8] > 0                         # frames where camera A itself detected the agent
        tA = tok.clone()
        tA[:, 1, 8] = 0
        errs["ipm_A"] = (ipm_fusion(tA, cls) - gt).norm(dim=-1)   # size-compensated IPM, camera A only
        errs["ipm_fusion"] = (ipm_fusion(tok) - gt).norm(dim=-1)
        errs["ipm_comp"] = (ipm_fusion(tok, cls) - gt).norm(dim=-1)
        for loss in ("overlap", "l2", "l1"):
            for s in SEEDS:
                errs[f"proj_{loss}_s{s}"] = (load_proj(loss, "both", s)(tok, cls) - gt).norm(dim=-1)
        for s in SEEDS:
            vm = view_mask("A", len(tok))
            errs[f"proj_overlapA_s{s}"] = (load_proj("overlap", "A", s)(tok, cls, vm) - gt).norm(dim=-1)

    def stats(e):
        e = e.numpy()
        return dict(mean=float(e.mean()), median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                    both=float(e[both.numpy()].mean()), single=float(e[~both.numpy()].mean()),
                    mism=float(e[mm.numpy()].mean()), match_ok=float(e[(~mm & both).numpy()].mean()),
                    **{c: float(e[(D["cls"][agent] == k)].mean()) for k, c in enumerate(CLASSES)})
    P = {}
    for k in ("ipm_fusion", "ipm_comp"):
        P[k] = stats(errs[k])
    for k in ("overlap", "l2", "l1"):
        runs = [stats(errs[f"proj_{k}_s{s}"]) for s in SEEDS]
        P[f"proj_{k}"] = {m: float(np.mean([r[m] for r in runs])) for m in runs[0]}
        P[f"proj_{k}"]["seeds_mean"] = [r["mean"] for r in runs]
        P[f"proj_{k}"]["seeds_median"] = [r["median"] for r in runs]
    S["projection"] = P
    # ---- one camera vs the opposite-corner pair: coverage, and accuracy on frames camera A can see
    valid = D["X"][..., 3] > 0
    sa = seenA.numpy()
    eA = torch.stack([errs[f"proj_overlapA_s{s}"] for s in SEEDS]).mean(0).numpy()[sa]
    eAB = torch.stack([errs[f"proj_overlap_s{s}"] for s in SEEDS]).mean(0).numpy()[sa]
    S["single_vs_pair"] = dict(
        coverage_A=float(sa.sum() / valid.sum()), coverage_pair=float(D["obs"].sum() / valid.sum()),
        n_frames_A=int(sa.sum()),
        ipm_A=float(errs["ipm_A"].numpy()[sa].mean()), ipm_pair=float(errs["ipm_comp"].numpy()[sa].mean()),
        proj_A=float(eA.mean()), proj_pair=float(eAB.mean()),
        proj_A_median=float(np.median(eA)), proj_pair_median=float(np.median(eAB)),
        proj_A_p90=float(np.percentile(eA, 90)), proj_pair_p90=float(np.percentile(eAB, 90)),
        ci=boot(by_agent(agent[sa], eA), by_agent(agent[sa], eAB)),
        proj_A_seeds=[float(errs[f"proj_overlapA_s{s}"].numpy()[sa].mean()) for s in SEEDS])
    e_ov = torch.stack([errs[f"proj_overlap_s{s}"] for s in SEEDS]).mean(0).numpy()
    C = {}
    for k, name in (("ipm_fusion", "ipm_fusion"), ("ipm_comp", "ipm_comp"), ("proj_l2", None), ("proj_l1", None)):
        e_b = errs[k].numpy() if name else torch.stack([errs[f"{k}_s{s}"] for s in SEEDS]).mean(0).numpy()
        C[f"overlap vs {k} (mean)"] = dict(a=float(e_b.mean()), b=float(e_ov.mean()),
                                           ci=boot(by_agent(agent, e_b), by_agent(agent, e_ov)))
        mb, mo = np.median(e_b), np.median(e_ov)
        C[f"overlap vs {k} (median)"] = dict(a=float(mb), b=float(mo))
    S["projection_ci"] = C
    # ------------------------------------------------------------------ stage 2: forecasting on test windows
    F = {}
    W, hgt, c, _, fut = window_tensors(D, D["X"][..., :2], 4)
    c, fut, hgt = torch.from_numpy(c), torch.from_numpy(fut), torch.from_numpy(hgt)
    hipm_full = np.full(D["obs"].shape + (2,), np.nan, np.float32)
    i, t = np.where(D["obs"])
    hipm_full[i, t] = ipm_fusion(tok).numpy()
    hipm = torch.from_numpy(window_tensors(D, hipm_full, 4)[1])
    hipm_full[i, t] = ipm_fusion(tok, cls).numpy()
    hipmc = torch.from_numpy(window_tensors(D, hipm_full, 4)[1])
    S["n_windows"] = int(len(W))
    wa = W[:, 0]

    def fstats(pred, hist=None):
        e = (pred - fut).norm(dim=-1)
        r = dict(ade=float(e.mean()), fde=float(e[:, -1].mean()), miss2=float((e[:, -1] > 2).float().mean()))
        if hist is not None:
            r["recon_ade"] = float((hist - hgt).norm(dim=-1).mean())
        return r, e.mean(1).numpy()
    per = {}
    with torch.no_grad():
        cvn = {}

        def best_cv(h):
            """Constant velocity with the better of a 4-frame or a 12-frame least-squares fit (chosen ON TEST, in
            the baseline's favour). Noisy tracks need the longer fit."""
            r = [fstats(constant_velocity(h, n), h) for n in (4, T_OBS)]
            j = int(r[1][0]["ade"] < r[0][0]["ade"])
            r[j][0]["cv_frames"] = (4, T_OBS)[j]
            return r[j]
        F["cv_gt"], per["cv_gt"] = best_cv(hgt)
        F["cv_ipm"], per["cv_ipm"] = best_cv(hipm)
        F["cv_ipmc"], per["cv_ipmc"] = best_cv(hipmc)
        rows = {k: [] for k in ("gru_gt_on_gt", "gru_gt_on_proj", "gru_casc_on_proj", "cv_proj", "gru_casc_on_ipm",
                                "gru_gt_on_ipm")}
        perseed = {k: [] for k in rows}
        for s in SEEDS:
            hp = torch.from_numpy(window_tensors(D, project_split(D, load_proj("overlap", "both", s)), 4)[1])
            g_gt, g_pr = load_fc("gt", s), load_fc("proj", s)
            for k, (pred, h) in dict(gru_gt_on_gt=(g_gt(hgt, c), hgt), gru_gt_on_proj=(g_gt(hp, c), hp),
                                     gru_casc_on_proj=(g_pr(hp, c), hp), cv_proj=(constant_velocity(hp, T_OBS), hp),
                                     gru_casc_on_ipm=(g_pr(hipm, c), hipm),
                                     gru_gt_on_ipm=(g_gt(hipm, c), hipm)).items():
                r, e = fstats(pred, h)
                rows[k].append(r), perseed[k].append(e)
        for k in rows:
            F[k] = {m: float(np.mean([r[m] for r in rows[k]])) for m in rows[k][0]}
            F[k]["seeds_ade"] = [r["ade"] for r in rows[k]]
            per[k] = np.mean(perseed[k], 0)
        # per class, for the main pipeline
        for k in ("cv_gt", "gru_gt_on_gt", "cv_proj", "gru_casc_on_proj"):
            F[k]["by_class"] = {cl: float(per[k][c.numpy() == j].mean()) for j, cl in enumerate(CLASSES)}
    S["forecast"] = F
    FC = {}
    for a, b in (("cv_gt", "gru_gt_on_gt"), ("cv_proj", "gru_casc_on_proj"), ("gru_gt_on_proj", "gru_casc_on_proj"),
                 ("cv_ipm", "gru_casc_on_proj"), ("cv_ipmc", "gru_casc_on_proj"),
                 ("gru_casc_on_ipm", "gru_casc_on_proj")):
        FC[f"{b} vs {a}"] = dict(a=float(per[a].mean()), b=float(per[b].mean()),
                                 rel=float(per[b].mean() / per[a].mean() - 1),
                                 ci=boot(by_agent(wa, per[a]), by_agent(wa, per[b])))
    S["forecast_ci"] = FC
    # ------------------------------------------------------------------ latency (CPU)
    S["latency"] = latency(D)
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(S)
    print(json.dumps({k: S[k] for k in ("projection_ci", "forecast_ci", "latency")}, indent=1))


def latency(D, frames=200):
    """Wall time per frame of the full pipeline on CPU (1 thread): 2 detectors' output -> matching -> tokens ->
    projector for every agent -> GRU forecast for every agent with a 12-frame track."""
    torch.set_num_threads(1)
    cams = make_cameras()
    net = OCTR2A(load_proj(), load_fc())
    r = np.random.default_rng(0)
    X, cls = D["X"], D["cls"]
    res = {}
    for label, k0 in (("typical", 2000),):
        tm, tp, tf, na = [], [], [], []
        for t in range(k0, k0 + frames):
            da, db = detect(cams[0], X[:, t], cls, r), detect(cams[1], X[:, t], cls, r)
            t0 = time.perf_counter()
            pairs = match(cams, da, db)
            toks = np.zeros((len(pairs), 2, 10), np.float32)
            cl = np.zeros(len(pairs), np.int64)
            for j, (ka, kb) in enumerate(pairs):
                if ka is not None:
                    toks[j, 0], cl[j] = view_token(cams[0], da[ka])
                if kb is not None:
                    toks[j, 1], c2 = view_token(cams[1], db[kb])
                    cl[j] = cl[j] if ka is not None else c2
            t1 = time.perf_counter()
            with torch.no_grad():
                net.projector(torch.from_numpy(toks), torch.from_numpy(cl))
                t2 = time.perf_counter()
                net.forecaster(torch.randn(len(pairs), T_OBS, 2), torch.from_numpy(cl))
            t3 = time.perf_counter()
            tm.append(t1 - t0), tp.append(t2 - t1), tf.append(t3 - t2), na.append(len(pairs))
        res[label] = dict(agents=float(np.mean(na)), match_ms=1e3 * float(np.median(tm)),
                          proj_ms=1e3 * float(np.median(tp)), fc_ms=1e3 * float(np.median(tf)),
                          total_ms=1e3 * float(np.median(np.add(np.add(tm, tp), tf))))
    with torch.no_grad():                                 # stress test: 60 agents
        tok = torch.randn(60, 2, 10)
        tok[..., 8] = 1
        c = torch.zeros(60, dtype=torch.long)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            net.projector(tok, c), net.forecaster(torch.randn(60, T_OBS, 2), c)
            ts.append(time.perf_counter() - t0)
        res["60_agents_nets_ms"] = 1e3 * float(np.median(ts))
    return res


def write_md(S):
    P, F = S["projection"], S["forecast"]
    L = ["# Results (synthetic junction, held-out simulation, 10 Hz, 12 observed -> 12 predicted frames)", "",
         f"Test: {S['n_agents']} agents, {S['n_frames']} observed agent-frames ({100 * S['frac_both_views']:.1f}% seen "
         f"by both cameras), {S['n_windows']} forecasting windows. Cross-camera mismatch rate: "
         f"{100 * S['mismatch_rate']:.1f}% of frames ({100 * S['mismatch_rate_both']:.1f}% of paired frames); "
         f"{S['duplicates']} duplicate single-view tracks (same object unmatched in both views) not scored. "
         "Learned models: mean over seeds 0-2. CIs: 95%, agent bootstrap.", "",
         "## Stage 1 - BEV projection error (m) per agent-frame", "",
         "| Method | mean | median | p90 | both views | one view | mismatched pair | car | van | cyclist | ped |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    names = dict(ipm_A="IPM, camera A (B if A misses)", ipm_fusion="IPM, mean of both cameras",
                 ipm_comp="IPM + class-size compensation, mean of both cameras",
                 proj_l2="Transformer, L2 loss", proj_l1="Transformer, L1 loss",
                 proj_overlapA="Transformer, overlap loss, camera A only", proj_overlap="Transformer, overlap loss (OCTR2A)")
    for k in ("ipm_fusion", "ipm_comp", "proj_l2", "proj_l1", "proj_overlap"):
        p = P[k]
        L.append(f"| {names[k]} | {p['mean']:.3f} | {p['median']:.3f} | {p['p90']:.3f} | {p['both']:.3f} | "
                 f"{p['single']:.3f} | {p['mism']:.3f} | {p['car']:.3f} | {p['van']:.3f} | {p['cyclist']:.3f} | "
                 f"{p['ped']:.3f} |")
    L += ["", "| Comparison (overlap-loss transformer = b) | a | b | b - a | 95% CI |", "|---|---|---|---|---|"]
    for k, v in S["projection_ci"].items():
        L.append(f"| {k} | {v['a']:.3f} | {v['b']:.3f} | {v['b'] - v['a']:+.3f} | "
                 + (f"{v['ci'][0]:+.3f} .. {v['ci'][1]:+.3f} |" if "ci" in v else "- |"))
    sv = S["single_vs_pair"]
    L += ["", "## One camera vs the opposite-corner pair", "",
          f"Coverage (share of in-scene agent-frames with a BEV estimate): camera A alone {100 * sv['coverage_A']:.1f}%, "
          f"pair {100 * sv['coverage_pair']:.1f}%.", "",
          f"On the {sv['n_frames_A']} agent-frames camera A detects:", "",
          "| Method | camera A only | A + B | ", "|---|---|---|",
          f"| IPM + size compensation, mean | {sv['ipm_A']:.3f} | {sv['ipm_pair']:.3f} |",
          f"| Transformer, overlap loss, mean | {sv['proj_A']:.3f} | {sv['proj_pair']:.3f} |",
          f"| Transformer, overlap loss, median | {sv['proj_A_median']:.3f} | {sv['proj_pair_median']:.3f} |",
          f"| Transformer, overlap loss, p90 | {sv['proj_A_p90']:.3f} | {sv['proj_pair_p90']:.3f} |", "",
          f"Pair - single (transformer mean): {sv['proj_pair'] - sv['proj_A']:+.3f} m, 95% CI "
          f"{sv['ci'][0]:+.3f} .. {sv['ci'][1]:+.3f}. Camera-A-only seeds: "
          + ", ".join(f"{x:.3f}" for x in sv["proj_A_seeds"]) + "."]
    L += ["", "## Stage 2 - forecasting, 1.2 s ahead (m)", "",
          "| History source | Forecaster | recon ADE (obs) | ADE | FDE | miss > 2 m |", "|---|---|---|---|---|---|"]
    for k, a, b in (("cv_gt", "ground truth", "constant velocity"), ("gru_gt_on_gt", "ground truth", "GRU"),
                    ("cv_ipm", "IPM fusion", "constant velocity"), ("cv_ipmc", "IPM + size compensation", "constant velocity"),
                    ("gru_casc_on_ipm", "IPM fusion", "GRU (cascade)"),
                    ("cv_proj", "OCTR2A projector", "constant velocity (12-frame fit)"),
                    ("gru_gt_on_proj", "OCTR2A projector", "GRU trained on GT histories"),
                    ("gru_casc_on_proj", "OCTR2A projector", "GRU, cascade-trained (OCTR2A)")):
        f = F[k]
        b = b + (f" ({f['cv_frames']}-frame fit)" if "cv_frames" in f else "")
        L.append(f"| {a} | {b} | {f.get('recon_ade', 0):.3f} | {f['ade']:.3f} | {f['fde']:.3f} | "
                 f"{100 * f['miss2']:.1f}% |")
    L += ["", "| Comparison | a | b | relative | 95% CI (b - a) |", "|---|---|---|---|---|"]
    for k, v in S["forecast_ci"].items():
        L.append(f"| {k} | {v['a']:.3f} | {v['b']:.3f} | {100 * v['rel']:+.1f}% | {v['ci'][0]:+.3f} .. {v['ci'][1]:+.3f} |")
    L += ["", "### ADE by class", "", "| | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for k in ("cv_gt", "gru_gt_on_gt", "cv_proj", "gru_casc_on_proj"):
        L.append(f"| {k} | " + " | ".join(f"{F[k]['by_class'][c]:.3f}" for c in CLASSES) + " |")
    lt = S["latency"]
    L += ["", "## Latency (CPU, 1 thread)", "",
          f"Typical frame ({lt['typical']['agents']:.1f} agents): matching + tokens {lt['typical']['match_ms']:.2f} ms, "
          f"projector {lt['typical']['proj_ms']:.2f} ms, forecaster {lt['typical']['fc_ms']:.2f} ms, total "
          f"{lt['typical']['total_ms']:.2f} ms (median). 60 agents, both networks: {lt['60_agents_nets_ms']:.2f} ms. "
          "Detection itself is simulated and not timed.", "",
          "## Per seed", "", "| run | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
    for k in ("proj_overlap", "proj_l2", "proj_l1"):
        L.append(f"| {k} mean error | " + " | ".join(f"{x:.3f}" for x in P[k]["seeds_mean"]) + " |")
        L.append(f"| {k} median error | " + " | ".join(f"{x:.3f}" for x in P[k]["seeds_median"]) + " |")
    for k in ("gru_gt_on_gt", "gru_gt_on_proj", "gru_casc_on_proj"):
        L.append(f"| {k} ADE | " + " | ".join(f"{x:.3f}" for x in F[k]["seeds_ade"]) + " |")
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
