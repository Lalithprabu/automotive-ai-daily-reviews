"""Score every checkpoint on the test set (TTE 1, 2, 3, 4 s) and apply the paper's protocol.

    python evaluate.py            # -> results/scores.npz, results/summary.json, results/RESULTS.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pedcross.models import CUES, PRETRAIN
from pedcross.protocol import evaluate
from pedcross.sim import ATTR_KEYS
from train import CKPT, ROOT, batches, img_t, load, model_from_ckpt, predict, T

TTES = (4.0, 3.0, 2.0, 1.0)
PAPER = {  # supplementary Table S4, PIE set03, mean over 20 splits: (AUC, F1, Acc) at 4 / 3 / 2 / 1 s
    "TrEP (retrained)": [(0.83, 0.62, 0.78), (0.87, 0.68, 0.81), (0.88, 0.72, 0.84), (0.87, 0.75, 0.87)],
    "PVIM (retrained)": [(0.82, 0.64, 0.77), (0.84, 0.66, 0.78), (0.88, 0.74, 0.84), (0.89, 0.73, 0.84)],
    "ViCross (retrained)": [(0.58, 0.32, 0.67), (0.58, 0.31, 0.67), (0.61, 0.40, 0.71), (0.62, 0.39, 0.69)],
    "GLANCE-LT (VLM only)": [(0.78, 0.55, 0.77), (0.83, 0.58, 0.80), (0.86, 0.63, 0.81), (0.85, 0.60, 0.80)],
    "GLANCE-LT (VLM + PVIM)": [(0.83, 0.64, 0.78), (0.86, 0.70, 0.82), (0.89, 0.74, 0.85), (0.90, 0.75, 0.86)],
    "GLANCE-LT (VLM + TrEP)": [(0.84, 0.66, 0.81), (0.89, 0.73, 0.84), (0.89, 0.74, 0.85), (0.88, 0.78, 0.87)],
}


def all_scores(d):
    path = ROOT / "results/scores.npz"
    have = dict(np.load(path)) if path.exists() else {}
    for f in sorted(CKPT.glob("*.pt")):
        name = f.stem
        if name == "vlm_pretrained" or name in have:
            continue
        m, a = model_from_ckpt(name)
        torch.set_num_threads(2)
        have[name] = predict(m, a["run"], d, a.get("pose", 0))
        print("scored", name, flush=True)
        np.savez(path, **have)                                              # cache after every model
    np.savez(path, **have)
    return have


@torch.no_grad()
def cue_readout_acc(d):
    """Accuracy of the frozen pretraining probes (what each cue concept 'knows') on the test windows."""
    from train import load_vlm
    m = load_vlm().eval()
    outs = {}
    for j in batches(len(d["y"]), 256):
        o = m.pretrain_logits(img_t(d, j), T(d["speed"][j]))
        for k, lg in o.items():
            outs.setdefault(k, []).append(lg.argmax(-1))
    res = {}
    for k, v in outs.items():
        a = int(k.split("_")[-1])
        pred, true = torch.cat(v).numpy(), d["attr"][:, a]
        res[f"{k} ({ATTR_KEYS[a]})"] = dict(acc=round(float((pred == true).mean()), 3),
                                            base=round(float(np.bincount(true).max() / len(true)), 3))
    return res


def boot_auc_diff(y, s1, s2, tracks, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ut = np.unique(tracks)
    pos = {t: np.where(tracks == t)[0] for t in ut}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([pos[t] for t in rng.choice(ut, len(ut))])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx]))
    diffs = np.array(diffs)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    d = load("test")
    S = all_scores(d)
    y, tte, tracks = d["y"], d["tte"], d["track"]
    seeds = lambda pre: sorted(k for k in S if k.startswith(pre + "_s"))
    R = {"single": {}, "fusion": {}, "loo": {}, "loo_fused": {}, "boot": {}}

    def per_tte(sa_names, sb_names=None):
        """Mean over seed pairs of the 20-split protocol, per TTE."""
        res = {}
        for t in TTES:
            sel = tte == t
            rows = []
            for i, na in enumerate(sa_names):
                sb = None if sb_names is None else S[sb_names[i % len(sb_names)]][sel]
                rows.append(evaluate(y[sel], S[na][sel], sb))
            res[t] = {k: (float(np.mean([r[k][0] for r in rows])), float(np.std([r[k][0] for r in rows])))
                      for k in ("AUC", "F1", "Acc", "beta", "theta")}
        return res

    groups = {"TrEP-lite (box + speed)": seeds("trep"), "PVIM-lite (box + speed + pose)": seeds("pvim"),
              "Scratch (same net, no pretraining)": seeds("scratch"),
              "GLANCE-lite, no cues": seeds("glance_none"), "GLANCE-lite (VLM only)": seeds("glance_all")}
    for g, names in groups.items():
        if names:
            R["single"][g] = dict(n=len(names), res=per_tte(names))
            print(g, {t: round(v["F1"][0], 3) for t, v in R["single"][g]["res"].items()}, flush=True)
    for g, (a_, b_) in {"GLANCE-lite (VLM + TrEP)": ("glance_all", "trep"),
                        "GLANCE-lite (VLM + PVIM)": ("glance_all", "pvim"),
                        "GLANCE-lite no cues + TrEP": ("glance_none", "trep"),
                        "TrEP + PVIM (no VLM)": ("trep", "pvim")}.items():
        if seeds(a_) and seeds(b_):
            R["fusion"][g] = dict(res=per_tte(seeds(a_), seeds(b_)))
            print(g, {t: round(v["F1"][0], 3) for t, v in R["fusion"][g]["res"].items()}, flush=True)
    # low-label runs: 10 % of the training pedestrians
    R["lowlabel"] = {}
    for g, pre in {"TrEP-lite": "trep_f10", "Scratch": "scratch_f10", "GLANCE-lite, no cues": "glance_none_f10",
                   "GLANCE-lite (VLM only)": "glance_all_f10"}.items():
        if seeds(pre):
            R["lowlabel"][g] = dict(n=len(seeds(pre)), res=per_tte(seeds(pre)))
    if seeds("glance_all_f10") and seeds("trep_f10"):
        R["lowlabel"]["GLANCE-lite (VLM + TrEP)"] = dict(n=len(seeds("glance_all_f10")),
                                                        res=per_tte(seeds("glance_all_f10"), seeds("trep_f10")))
    # leave one out (seed 0), VLM only and fused with TrEP seed 0
    loo = [("All cues", "glance_all_s0")] + [(f"Without {c}", f"glance_no{c}_s0") for c in CUES] + \
          [("No cues", "glance_none_s0")]
    for lab, n in loo:
        if n in S:
            R["loo"][lab] = per_tte([n])
            if "trep_s0" in S:
                R["loo_fused"][lab] = per_tte([n], ["trep_s0"])
    # bootstrap AUC differences (seed-0 models, resampling pedestrians)
    pairs = {"VLM only - TrEP": ("glance_all_s0", "trep_s0"), "cues - no cues (VLM only)": ("glance_all_s0", "glance_none_s0"),
             "VLM only - scratch": ("glance_all_s0", "scratch_s0")}
    for lab, (n1, n2) in pairs.items():
        if n1 in S and n2 in S:
            R["boot"][lab] = {t: boot_auc_diff(y[tte == t], S[n1][tte == t], S[n2][tte == t], tracks[tte == t])
                              for t in TTES}
    # cue statistics of the synthetic data at 4 s (paper A.3, PIE: head 73 vs 37 %, standing 34 vs 64 %,
    # moving towards the road 38 vs 30 %)
    sel = tte == 4.0
    R["cue_stats_4s"] = {k: dict(crossers=round(float(d["attr"][sel & (y == 1), ATTR_KEYS.index(k)].astype(bool).mean()), 3),
                                 non=round(float(d["attr"][sel & (y == 0), ATTR_KEYS.index(k)].astype(bool).mean()), 3))
                         for k in ("head_road", "standing", "moving_out", "waiting", "at_cw", "light", "other")}
    R["cue_readout"] = cue_readout_acc(d)
    R["counts"] = {str(t): dict(windows=int((tte == t).sum()), crossers=int(y[tte == t].sum())) for t in TTES}
    R["params"] = {}
    for f in sorted(CKPT.glob("*_s0.pt")):
        ck = torch.load(f, weights_only=False)
        R["params"][f.stem] = dict(trainable=ck["n_train"], total=ck["n_total"])
    json.dump(R, open(ROOT / "results/summary.json", "w"), indent=1, default=str)
    write_md(R)


def write_md(R):
    L = ["# Results (synthetic PIE-like crossings; test: 2000 pedestrians x TTE 1/2/3/4 s)", "",
         "Protocol of the paper (supplementary C.1): per TTE, threshold (and fusion beta) tuned on a stratified half, "
         "scored on the other half, mean over 20 splits; then mean over seeds (n in brackets).", ""]
    hdr = "| method | " + " | ".join(f"{int(t)} s AUC / F1 / Acc" for t in TTES) + " |"
    L += ["## Main table", "", hdr, "|---|" + "---|" * len(TTES)]
    for sec in ("single", "fusion"):
        for g, v in R[sec].items():
            n = v.get("n", "")
            cells = [f"{v['res'][t]['AUC'][0]:.3f} / {v['res'][t]['F1'][0]:.3f} / {v['res'][t]['Acc'][0]:.3f}" for t in TTES]
            L.append(f"| {g}{f' ({n})' if n else ''} | " + " | ".join(cells) + " |")
    L += ["", "*Paper, PIE set03 (Table S4):*", "", hdr, "|---|" + "---|" * len(TTES)]
    for g, v in PAPER.items():
        L.append(f"| *{g}* | " + " | ".join(f"{a:.2f} / {b:.2f} / {c:.2f}" for a, b, c in v) + " |")
    L += ["", "Seed spread (sd of the per-seed means, F1): " + "; ".join(
        f"{g}: " + ", ".join(f"{v['res'][t]['F1'][1]:.3f}" for t in TTES) for g, v in R["single"].items()), ""]
    L += ["Mean fusion beta chosen per TTE: " + "; ".join(
        f"{g}: " + ", ".join(f"{v['res'][t]['beta'][0]:.2f}" for t in TTES) for g, v in R["fusion"].items()), ""]
    if R.get("lowlabel"):
        L += ["## Low-label: 10 % of the training pedestrians (400 of 4,000; 1,600 windows)", "", hdr,
              "|---|" + "---|" * len(TTES)]
        for g, v in R["lowlabel"].items():
            cells = [f"{v['res'][t]['AUC'][0]:.3f} / {v['res'][t]['F1'][0]:.3f} / {v['res'][t]['Acc'][0]:.3f}" for t in TTES]
            L.append(f"| {g} ({v['n']}) | " + " | ".join(cells) + " |")
        L.append("")
    for key, title in (("loo", "Cue leave-one-out, GLANCE-lite (VLM only), seed 0"),
                       ("loo_fused", "Cue leave-one-out after fusion with TrEP-lite (seed 0)")):
        if R[key]:
            L += [f"## {title}", "", "| prompt | " + " | ".join(f"{int(t)} s F1 / AUC" for t in TTES) + " |",
                  "|---|" + "---|" * len(TTES)]
            for lab, res in R[key].items():
                L.append(f"| {lab} | " + " | ".join(f"{res[t]['F1'][0]:.3f} / {res[t]['AUC'][0]:.3f}" for t in TTES) + " |")
            L.append("")
    if R["boot"]:
        L += ["## Paired bootstrap of AUC differences (seed 0, 1000 resamples of pedestrians, 95 % CI)", ""]
        for lab, v in R["boot"].items():
            L.append(f"* {lab}: " + "; ".join(f"{int(t)} s {m:+.3f} ({lo:+.3f}..{hi:+.3f})" for t, (m, lo, hi) in v.items()))
        L.append("")
    L += ["## Cue statistics of the synthetic data, 4 s before the event (fraction of windows)", "",
          "| cue | crossers | non-crossers | paper (PIE) |", "|---|---|---|---|"]
    paper = {"head_road": "73 % / 37 %", "standing": "34 % / 64 %", "moving_out": "38 % / 30 %"}
    for k, v in R["cue_stats_4s"].items():
        L.append(f"| {k} | {v['crossers']:.3f} | {v['non']:.3f} | {paper.get(k, '-')} |")
    L += ["", "## What the frozen concepts know (pretraining probes on the test windows)", "",
          "| probe | accuracy | majority class |", "|---|---|---|"]
    for k, v in R["cue_readout"].items():
        L.append(f"| {k} | {v['acc']:.3f} | {v['base']:.3f} |")
    L += ["", "## Parameters (seed-0 checkpoints)", "", "| model | trainable | total |", "|---|---|---|"]
    for k, v in R["params"].items():
        L.append(f"| {k} | {v['trainable']:,} | {v['total']:,} |")
    L += ["", f"Test windows per TTE: {R['counts']}"]
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
