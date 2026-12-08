"""Evaluate every checkpoint on the held-out test scenes; write results/summary.json and results/RESULTS.md.

Occupancy (Cam4DOcc-style): IoU of GMO / GSO, current frame (IoUc), 2 s future (IoUf) and the temporal average
over 0.5-2.0 s (avg IoUf), accumulated over all test scenes (intersection and union summed before dividing).
Flow: end-point error (cells / 0.5 s) on true GMO cells.
QA: accuracy per type; "All" = pooled accuracy over TE + SE + TC (the paper's overall perception accuracy);
Behavior = 4-way multiple choice. Paired bootstrap over scenes for the key differences.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train import CKPT, ROOT, T, VARIANTS, load, model_from_ckpt, prep_obs
from unicorn.qa import TOK, TYPES, zone_mask
from unicorn.models import N_SIDE

LABEL = {"full": "UniCORN-lite (full)", "occonly": "Occ.-only", "qaonly": "QA-only", "nointer": "w/o Interaction",
         "base": "OCFNet-lite (no LLM)", "nohist": "Current frame only (no 4D)",
         "fullqa025": "UniCORN-lite, QA loss x0.25"}
PAPER_OCC = {  # project page, inflated GMO: IoUc / IoUf (2 s) / avg IoUf
    "OpenOccupancy-C": (12.17, 11.45, 11.74), "PowerBEV-3D": (23.08, 21.25, 21.86), "BEVDet4D": (31.60, 27.87, 26.87),
    "OCFNet": (31.30, 26.82, 27.98), "Drive-OccWorld*": (29.40, 28.60, 28.70), "UniCORN": (34.33, 26.94, 29.21)}
PAPER_QA = {  # DriveReason-4D test: TE / SE / TC / All / Behavior
    "Qwen2.5-VL-7B": (30.81, 37.74, 29.64, 33.68, 52.12), "Qwen2.5-VL-32B": (65.13, 53.41, 55.00, 58.40, 53.54),
    "DriveLM (7B)": (59.42, 18.08, 61.07, 41.49, 25.98), "UniCORN (7B)": (71.06, 64.39, 64.86, 67.16, 64.25)}
PAPER_ABL = {  # avg future IoU / accuracy / behavior
    "Occ.-only": (28.90, None, None), "QA-only": (None, 58.74, 60.87), "w/o Interaction": (28.72, 57.56, 53.21),
    "w/o CoT": (29.05, 58.34, 25.22), "Full model": (29.21, 67.16, 64.25)}


@torch.no_grad()
def run_model(m, d, hist, occ=True, bs=100):
    """Per-scene occupancy counts and per-question predictions for all test questions."""
    n = len(d["obs"])
    I = np.zeros((n, 5, 2)); U = np.zeros((n, 5, 2))
    epe_s = np.zeros(n); epe_n = np.zeros(n)
    qpred = np.full((n, 4), -1); sel_in = np.full((n, 4), np.nan); base_in = np.full((n, 4), np.nan)
    for i in range(0, n, bs):
        idx = np.arange(i, min(i + bs, n))
        obs = prep_obs(d["obs"][idx], hist)
        if occ:
            out = m(obs, None, None, occ=True)
            p = (out["occ"] > 0).numpy()
            g = np.stack([d["gmo"][idx], d["gso"][idx]], 2)
            I[idx] = (p & g).sum((-1, -2)); U[idx] = (p | g).sum((-1, -2))
            fl = out["flow"].numpy(); gf = d["flow"][idx].astype(np.float32)
            msk = d["gmo"][idx][:, :4]
            e = np.sqrt(((fl - gf) ** 2).sum(2))
            epe_s[idx] = (e * msk).sum((1, 2, 3)); epe_n[idx] = msk.sum((1, 2, 3))
        for j in range(4):
            ok = d["q_type"][idx, j] >= 0
            if not ok.any():
                continue
            ii = idx[ok]
            out = m(prep_obs(d["obs"][ii], hist), T(d["q_tok"][ii, j]), T(d["q_type"][ii, j]), occ=False)
            qpred[ii, j] = out["ans"].argmax(1).numpy()
            if out.get("sel") is not None:
                sel = out["sel"].numpy()
                for r, (tok, s) in enumerate(zip(d["q_tok"][ii, j], sel)):
                    zm = zone_mask(int(tok[3]) - TOK["S0"], int(tok[4]) - TOK["NEAR"])
                    zt = zm.reshape(N_SIDE, 4, N_SIDE, 4).any((1, 3)).ravel()
                    sel_in[ii[r], j] = zt[s].mean()
                    base_in[ii[r], j] = zt.mean()
    return dict(I=I, U=U, epe_s=epe_s, epe_n=epe_n, qpred=qpred, sel_in=sel_in, base_in=base_in)


def occ_metrics(R, sl=slice(None)):
    I, U = R["I"][sl].sum(0), R["U"][sl].sum(0)
    iou = I / np.maximum(U, 1) * 100                                                  # (5, 2)
    return dict(gmo_c=iou[0, 0], gmo_f=iou[4, 0], gmo_avg=iou[1:, 0].mean(), gso_c=iou[0, 1], gso_f=iou[4, 1],
                gso_avg=iou[1:, 1].mean(), mean_c=iou[0].mean(), mean_f=iou[4].mean(),
                gmo_curve=iou[:, 0].tolist(), epe=R["epe_s"][sl].sum() / max(R["epe_n"][sl].sum(), 1))


def qa_metrics(qpred, d, sl=slice(None)):
    ans, qt = d["q_ans"][sl], d["q_type"][sl]
    p = qpred[sl]
    res = {}
    for j, t in enumerate(TYPES):
        ok = qt[:, j] >= 0
        res[t] = (p[ok, j] == ans[ok, j]).mean() * 100
        res[f"n_{t}"] = int(ok.sum())
    ok = qt[:, :3] >= 0
    res["All"] = (p[:, :3][ok] == ans[:, :3][ok]).mean() * 100
    return res


def boot(fn, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def persistence(d, oracle=False):
    """Non-learned baseline: copy the CURRENT occupancy to every future frame (observed evidence, or GT if oracle)."""
    n = len(d["obs"])
    I = np.zeros((n, 5, 2)); U = np.zeros((n, 5, 2))
    if oracle:
        cur = np.stack([d["gmo"][:, 0], d["gso"][:, 0]], 1)
    else:
        o = d["obs"][:, -1].astype(np.float32)
        cur = np.stack([(o[:, 2] + o[:, 3]) > 0.3, o[:, 4] > 0.3], 1)                 # vehicle+ped, structure
    for f in range(5):
        g = np.stack([d["gmo"][:, f], d["gso"][:, f]], 1)
        I[:, f] = (cur & g).sum((-1, -2)); U[:, f] = (cur | g).sum((-1, -2))
    return dict(I=I, U=U, epe_s=np.zeros(n), epe_n=np.ones(n))


def main():
    torch.set_num_threads(2)
    d = load("test")
    tr = load("train")
    n = len(d["obs"])
    S = dict(occ={}, qa={}, sel={}, boot={}, n_test=n, params={})
    runs = {}
    for ck in sorted(CKPT.glob("*.pt")):
        name = ck.stem
        m, meta = model_from_ckpt(name)
        v = VARIANTS[meta["variant"]]
        R = run_model(m, d, v["hist"], occ=v["w_occ"] > 0)
        runs[name] = (meta["variant"], v, R)
        S["params"][name] = meta["n_params"]
        print("evaluated", name, flush=True)
    # ---- non-learned baselines
    S["occ"]["Persistence (observed)"] = {"seeds": [occ_metrics(persistence(d))]}
    S["occ"]["Persistence (oracle current GT)"] = {"seeds": [occ_metrics(persistence(d, True))]}
    maj = {}
    for j, t in enumerate(TYPES):
        ok = tr["q_type"][:, j] >= 0
        maj[t] = np.bincount(tr["q_ans"][ok, j]).argmax()
    qp = np.where(d["q_type"] >= 0, np.array([maj[t] for t in TYPES])[None], -1)
    S["qa"]["Majority answer per type (blind)"] = {"seeds": [qa_metrics(qp, d)]}
    # ---- learned models, grouped by variant
    for name, (var, v, R) in runs.items():
        if v["w_occ"] > 0:
            S["occ"].setdefault(LABEL[var], {"seeds": []})["seeds"].append(occ_metrics(R))
        if v["w_qa"] > 0:
            S["qa"].setdefault(LABEL[var], {"seeds": []})["seeds"].append(qa_metrics(R["qpred"], d))
            if var in ("full", "qaonly", "nohist"):
                S["sel"].setdefault(LABEL[var], []).append(
                    dict(sel=float(np.nanmean(R["sel_in"])), base=float(np.nanmean(R["base_in"]))))
    for grp in ("occ", "qa"):
        for k, e in S[grp].items():
            keys = [x for x in e["seeds"][0] if not isinstance(e["seeds"][0][x], list)]
            e["mean"] = {x: float(np.mean([s[x] for s in e["seeds"]])) for x in keys}
            e["sd"] = {x: float(np.std([s[x] for s in e["seeds"]])) for x in keys}
            if "gmo_curve" in e["seeds"][0]:
                e["mean"]["gmo_curve"] = np.mean([s["gmo_curve"] for s in e["seeds"]], 0).tolist()
    # ---- paired bootstrap (seed 0 vs seed 0)
    def get(var, s=0):
        return runs.get(f"{var}_s{s}", (None, None, None))[2]
    for sd in (0, 1):
        full = get("full", sd)
        for other in ("occonly", "nointer", "base", "nohist"):
            o = get(other, sd)
            if full is None or o is None:
                continue
            diff = occ_metrics(full)["gmo_avg"] - occ_metrics(o)["gmo_avg"]
            ci = boot(lambda ix: occ_metrics(full, ix)["gmo_avg"] - occ_metrics(o, ix)["gmo_avg"], n)
            S["boot"][f"avg future GMO IoU: full - {LABEL[other]} (seed {sd})"] = (diff, *ci)
        for other in ("qaonly", "nointer", "nohist"):
            o = get(other, sd)
            if full is None or o is None:
                continue
            for key in ("All", "BEH"):
                diff = qa_metrics(full["qpred"], d)[key] - qa_metrics(o["qpred"], d)[key]
                ci = boot(lambda ix: qa_metrics(full["qpred"], d, ix)[key] - qa_metrics(o["qpred"], d, ix)[key], n)
                S["boot"][f"QA {key}: full - {LABEL[other]} (seed {sd})"] = (diff, *ci)
    full = get("full")
    # ---- per-subset: intersection scenes vs straight road, slow vs fast ego (full s0)
    if full is not None:
        S["subsets"] = {
            "intersection": occ_metrics(full, np.nonzero(d["inter"])[0])["gmo_avg"],
            "straight road": occ_metrics(full, np.nonzero(~d["inter"])[0])["gmo_avg"]}
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1, default=float)
    write_md(S)


def write_md(S):
    L = ["# Results (synthetic 4D occupancy world; test: %d held-out scenes)\n" % S["n_test"],
         "Mean over seeds (n in brackets). IoU in %, accumulated over all scenes. avg IoUf = mean of 0.5/1.0/1.5/2.0 s.\n",
         "## Occupancy forecasting\n",
         "| method | GMO IoUc | GMO IoUf (2 s) | GMO avg IoUf | GSO IoUc | GSO IoUf | mean IoUc | mean IoUf | flow EPE |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, e in S["occ"].items():
        m = e["mean"]
        L.append(f"| {k} ({len(e['seeds'])}) | {m['gmo_c']:.2f} | {m['gmo_f']:.2f} | **{m['gmo_avg']:.2f}** | "
                 f"{m['gso_c']:.2f} | {m['gso_f']:.2f} | {m['mean_c']:.2f} | {m['mean_f']:.2f} | {m['epe']:.3f} |")
    L += ["", "GMO IoU per horizon (0 / 0.5 / 1.0 / 1.5 / 2.0 s):", ""]
    for k, e in S["occ"].items():
        L.append(f"* {k}: " + " / ".join(f"{x:.1f}" for x in e["mean"]["gmo_curve"]))
    L += ["", "*Paper (project page), inflated GMO, IoUc / IoUf / avg IoUf:* " +
          "; ".join(f"{k} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}" for k, v in PAPER_OCC.items()), "",
          "## Future-oriented QA (toy DriveReason-4D)\n",
          "| method | TE | SE | TC | All | Behavior |", "|---|---|---|---|---|---|"]
    for k, e in S["qa"].items():
        m = e["mean"]
        L.append(f"| {k} ({len(e['seeds'])}) | {m['TE']:.2f} | {m['SE']:.2f} | {m['TC']:.2f} | **{m['All']:.2f}** | {m['BEH']:.2f} |")
    any_e = next(iter(S["qa"].values()))["seeds"][0]
    L += ["", "Questions per type: " + ", ".join(f"{t} {any_e['n_' + t]}" for t in TYPES), "",
          "*Paper (DriveReason-4D), TE / SE / TC / All / Behavior:* " +
          "; ".join(f"{k} {'/'.join(f'{x:.2f}' for x in v)}" for k, v in PAPER_QA.items()), "",
          "## Ablation in the paper's format\n", "| configuration | avg future GMO IoU | QA All | Behavior |", "|---|---|---|---|"]
    rows = [("Occ.-only", "Occ.-only", None), ("QA-only", None, "QA-only"),
            ("w/o Interaction", "w/o Interaction", "w/o Interaction"), ("Full model", "UniCORN-lite (full)", "UniCORN-lite (full)")]
    for lab, ok, qk in rows:
        o = f"{S['occ'][ok]['mean']['gmo_avg']:.2f}" if ok in S["occ"] else "-"
        q = f"{S['qa'][qk]['mean']['All']:.2f}" if qk in S["qa"] else "-"
        b = f"{S['qa'][qk]['mean']['BEH']:.2f}" if qk in S["qa"] else "-"
        p = PAPER_ABL[lab]
        L.append(f"| {lab} | {o} *(paper {p[0] if p[0] else '-'})* | {q} *(paper {p[1] if p[1] else '-'})* | {b} *(paper {p[2] if p[2] else '-'})* |")
    L += ["| w/o CoT | not reproduced (no language rationales in the toy) | | |", "",
          "## Paired bootstrap (same-seed model pairs, 1000 resamples of scenes, 95 % CI)\n"]
    for k, (dv, lo, hi) in S["boot"].items():
        L.append(f"* {k}: {dv:+.2f} ({lo:+.2f}..{hi:+.2f})")
    L += ["", "## What the semantic-guided interaction selects\n",
          "Fraction of the k = 36 selected BEV tokens that overlap the zone named in the question, vs the zone's share of all 144 tokens:", ""]
    for k, v in S["sel"].items():
        L.append(f"* {k}: " + "; ".join(f"selected {x['sel'] * 100:.1f} % vs chance {x['base'] * 100:.1f} %" for x in v))
    if "subsets" in S:
        L += ["", "Full model (seed 0) avg future GMO IoU by scene type: " +
              ", ".join(f"{k} {v:.2f}" for k, v in S["subsets"].items())]
    L += ["", "## Parameters", "", "| checkpoint | parameters |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in S["params"].items()]
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
