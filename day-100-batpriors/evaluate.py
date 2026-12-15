"""Evaluate every variant x seed on the 4,000 held-out test scenes -> results/summary.json, results/RESULTS.md.

Metrics
    toy PDMS (and NC, DAC, TTC, C, EP) of the selected plan       NAVSIM-style, see batpriors/scenes.py
    ADE / FDE of the selected plan vs the ONE demonstration       (penalises a different but valid behaviour)
    behaviour match                                               label(selected) == label(demonstration)
    straddle rate                                                 selected plan ends > 1 m from any lane centre
    minADE over all candidates
    coverage@2m                                                   share of the scene's FEASIBLE behaviours whose
                                                                  oracle plan has a candidate within 2 m ADE
    best-of-candidates PDMS (seed 0)                              is a good plan in the set at all?
    BATPriors only: behaviour fidelity                            top candidate of behaviour b is labelled b
    latency                                                       1 CPU thread, single scene and batch of 256
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool

import numpy as np
import torch

from batpriors.models import VARIANTS as _V, K, NB, PDMSScorer, build_model, n_params
from batpriors.scenes import BEHAVIORS, LANE_W, T_WP, label_trajs, scene_at, score
from train import ROOT, load_split, predict, tensors

SEEDS = (0, 1)
VARIANTS = dict(_V, bat_scored="BATPriors + PDMS-distilled scorer (my extension)")
SUB = ("nc", "dac", "ttc", "comf", "ep", "pdms")


class Scored(torch.nn.Module):
    """bat_full candidates, selected by the distilled PDMS scorer instead of the imitation scores."""

    def __init__(self, bat, scorer):
        super().__init__()
        self.bat, self.scorer = bat, scorer

    def forward(self, raster, ego):
        o = self.bat(raster, ego)
        e = PDMSScorer.expected_pdms(self.scorer(o["cand_hidden"]))      # (B, 36)
        o = dict(o, cand_logp=torch.log(e.clamp(min=1e-6)))
        o["select"] = o["cands"][torch.arange(e.shape[0]), e.argmax(-1)]
        return o


def load(variant, seed):
    if variant == "bat_scored":
        sc = PDMSScorer()
        sc.load_state_dict(torch.load(ROOT / f"results/ckpt/scorer_s{seed}.pt"))
        return Scored(load("bat_full", seed), sc).eval()
    m = build_model(variant, np.load(ROOT / "data/anchors.npy"))
    m.load_state_dict(torch.load(ROOT / f"results/ckpt/{variant}_s{seed}.pt"))
    return m.eval()


def score_plans(D, plans):
    """plans (N, T, 2) -> dict of (N,) subscores."""
    out = {k: np.zeros(len(plans)) for k in SUB}
    for i in range(len(plans)):
        s = score(plans[i][None], scene_at(D, i))
        for k in SUB:
            out[k][i] = s[k][0]
    return out


def straddle(D, plans):
    lanes = np.stack([(np.arange(3) - e) * LANE_W for e in D["e"]])               # (N, 3)
    return (np.abs(plans[:, -1, 1][:, None] - lanes).min(1) > 1.0)


def coverage(D, cands, thr=2.0):
    """share of feasible behaviours with a candidate within thr metres ADE of the oracle plan."""
    d = np.linalg.norm(cands[:, None] - D["oracle"][:, :, None], axis=-1).mean(-1)  # (N, 9, M)
    hit = d.min(-1) < thr
    return (hit & D["feasible"]).sum(1) / D["feasible"].sum(1)


def eval_one(job):
    variant, seed = job
    torch.set_num_threads(1)
    D = load_split("test")
    m = load(variant, seed)
    p = predict(m, D)
    sel, cands = p["select"], p["cands"]
    s = score_plans(D, sel)
    err = np.linalg.norm(sel - D["demo"], axis=-1)
    lab = np.array([label_trajs(sel[i:i + 1], float(D["v0"][i]))[0] for i in range(len(sel))])
    mm = D["probs"].max(1) < 0.7                                                    # multimodal scenes
    r = dict(variant=variant, seed=seed, params=n_params(m),
             **{k: float(v.mean()) for k, v in s.items()},
             pdms_multimodal=float(s["pdms"][mm].mean()), pdms_unimodal=float(s["pdms"][~mm].mean()),
             ade=float(err.mean()), fde=float(err[:, -1].mean()),
             beh_match=float((lab == D["label"]).mean()),
             straddle=float(straddle(D, sel).mean()),
             straddle_multimodal=float(straddle(D, sel)[mm].mean()),
             min_ade=float(np.linalg.norm(cands - D["demo"][:, None], axis=-1).mean(-1).min(1).mean()),
             coverage=float(coverage(D, cands).mean()),
             coverage_multimodal=float(coverage(D, cands)[mm].mean()))
    # per-kind PDMS
    for kind in np.unique(D["kind"]):
        r[f"pdms_{kind}"] = float(s["pdms"][D["kind"] == kind].mean())
    if variant.startswith("bat") and variant != "bat_scored":
        c = cands.reshape(len(sel), NB, K, *cands.shape[2:])
        lp = p["cand_logp"].reshape(len(sel), NB, K)
        top = c[np.arange(len(sel))[:, None], np.arange(NB)[None], lp.argmax(-1)]   # (N, 9, T, 2)
        fid = np.array([[label_trajs(top[i, b:b + 1], float(D["v0"][i]))[0] == b for b in range(NB)]
                        for i in range(len(sel))])
        r["fidelity"] = float(fid[D["feasible"]].mean())
        r["fidelity_per_behaviour"] = [float(fid[D["feasible"][:, b], b].mean()) for b in range(NB)]
        # behaviour probabilities vs the expert's softmax over behaviours
        with torch.no_grad():
            bl = []
            for i in range(0, len(sel), 256):
                idx = np.arange(i, min(i + 256, len(sel)))
                bl.append(m(*tensors(D, idx))["beh_logit"].softmax(-1).numpy())
        bp = np.concatenate(bl)
        r["beh_prob_l1_to_expert"] = float(np.abs(bp - D["probs"]).sum(1).mean() / 2)  # total variation
        r["beh_mass_on_infeasible"] = float((bp * ~D["feasible"]).sum(1).mean())
    if seed == 0:                                                                    # best plan in the set
        best = np.zeros(len(sel))
        for i in range(len(sel)):
            best[i] = score(cands[i], scene_at(D, i))["pdms"].max()
        r["best_of_cands_pdms"] = float(best.mean())
    # latency (1 thread)
    r1, e1 = tensors(D, np.arange(1))
    rb, eb = tensors(D, np.arange(256))
    with torch.no_grad():
        for _ in range(3):
            m(r1, e1)
        t = time.perf_counter()
        for _ in range(30):
            m(r1, e1)
        r["lat_single_ms"] = (time.perf_counter() - t) / 30 * 1e3
        t = time.perf_counter()
        for _ in range(3):
            m(rb, eb)
        r["lat_batch256_ms"] = (time.perf_counter() - t) / 3 * 1e3
    np.savez_compressed(ROOT / f"results/pred_{variant}_s{seed}.npz", select=sel.astype(np.float32),
                        cands=cands.astype(np.float32), cand_logp=p["cand_logp"].astype(np.float32),
                        pdms=s["pdms"].astype(np.float32))
    print(variant, seed, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    return r


def reference_rows(D):
    rows = {}
    s = score_plans(D, D["demo"])
    rows["expert (demonstration)"] = {k: float(v.mean()) for k, v in s.items()}
    cv = np.stack([np.stack([v * T_WP, 0 * T_WP], -1) for v in D["v0"]])
    s = score_plans(D, cv)
    rows["constant velocity"] = {k: float(v.mean()) for k, v in s.items()}
    best = np.array([score(D["oracle"][i][D["feasible"][i]], scene_at(D, i))["pdms"].max() for i in range(len(D["v0"]))])
    rows["best feasible oracle behaviour"] = dict(pdms=float(best.mean()))
    return rows


def main():
    ck = lambda v, s: ROOT / (f"results/ckpt/scorer_s{s}.pt" if v == "bat_scored" else f"results/ckpt/{v}_s{s}.pt")
    jobs = [(v, s) for v in VARIANTS for s in SEEDS if ck(v, s).exists()]
    with Pool(2) as p:
        res = p.map(eval_one, jobs)
    D = load_split("test")
    ref = reference_rows(D)
    summ = {}
    for v in VARIANTS:
        rs = [r for r in res if r["variant"] == v]
        if not rs:
            continue
        keys = [k for k in rs[0] if isinstance(rs[0][k], float)]
        summ[v] = {k: float(np.mean([r[k] for r in rs if k in r])) for k in keys}
        summ[v]["per_seed_pdms"] = [r["pdms"] for r in rs]
        summ[v]["params"] = rs[0]["params"]
        if "fidelity_per_behaviour" in rs[0]:
            summ[v]["fidelity_per_behaviour"] = np.mean([r["fidelity_per_behaviour"] for r in rs], 0).tolist()
        if "best_of_cands_pdms" in rs[0]:
            summ[v]["best_of_cands_pdms"] = rs[0]["best_of_cands_pdms"]
    mm = D["probs"].max(1) < 0.7
    meta = dict(n_test=int(len(D["v0"])), n_multimodal=int(mm.sum()),
                label_counts=np.bincount(D["label"], minlength=9).tolist(), behaviours=BEHAVIORS,
                feasible_per_scene=float(D["feasible"].sum(1).mean()))
    json.dump(dict(meta=meta, reference=ref, variants=summ, runs=res), open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(meta, ref, summ)


def write_md(meta, ref, S):
    L = [f"# Results (toy BATPriors, synthetic 3-lane road scenes)\n",
         f"Test: {meta['n_test']} held-out scenes ({meta['n_multimodal']} 'multimodal': the expert's most likely "
         f"behaviour had < 70 % probability). Mean {meta['feasible_per_scene']:.2f} feasible behaviours per scene. "
         f"Mean over seeds {list(SEEDS)}. Toy PDMS on a 0-1 scale (x100 to compare with NAVSIM's format).\n",
         "## Reference rows\n", "| plan | PDMS | NC | DAC | TTC | C | EP |", "|---|---|---|---|---|---|---|"]
    for k, r in ref.items():
        L.append(f"| {k} | {r['pdms']:.4f} | " + " | ".join(f"{r[s]:.3f}" if s in r else "-" for s in SUB[:-1]) + " |")
    L += ["\n## Planning quality of the selected plan\n",
          "| variant | params | PDMS | per seed | NC | DAC | TTC | C | EP | PDMS multimodal | PDMS unimodal |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, r in S.items():
        L.append(f"| {VARIANTS[v]} | {r['params'] / 1e3:.0f} k | {r['pdms']:.4f} | "
                 + " / ".join(f"{x:.4f}" for x in r["per_seed_pdms"])
                 + " | " + " | ".join(f"{r[s]:.3f}" for s in SUB[:-1])
                 + f" | {r['pdms_multimodal']:.4f} | {r['pdms_unimodal']:.4f} |")
    L += ["\n## Multimodality\n",
          "| variant | ADE (m) | FDE (m) | behaviour match | straddle (all / multimodal) | minADE (m) | coverage@2m (all / multimodal) | best-of-candidates PDMS (seed 0) |",
          "|---|---|---|---|---|---|---|---|"]
    for v, r in S.items():
        L.append(f"| {VARIANTS[v]} | {r['ade']:.3f} | {r['fde']:.3f} | {r['beh_match']:.3f} | "
                 f"{r['straddle']:.3f} / {r['straddle_multimodal']:.3f} | {r['min_ade']:.3f} | "
                 f"{r['coverage']:.3f} / {r['coverage_multimodal']:.3f} | {r.get('best_of_cands_pdms', float('nan')):.4f} |")
    L += ["\n## BATPriors behaviour queries\n",
          "| variant | fidelity (top candidate of behaviour b is labelled b, feasible b) | behaviour-prob total variation to expert | prob mass on infeasible behaviours |",
          "|---|---|---|---|"]
    for v, r in S.items():
        if "fidelity" in r:
            L.append(f"| {VARIANTS[v]} | {r['fidelity']:.3f} | {r['beh_prob_l1_to_expert']:.3f} | {r['beh_mass_on_infeasible']:.3f} |")
    if "bat_full" in S:
        L += ["\nFidelity per behaviour (BATPriors full): " + ", ".join(
            f"{b} {x:.2f}" for b, x in zip(BEHAVIORS, S["bat_full"]["fidelity_per_behaviour"]))]
    L += ["\n## PDMS by scene type\n", "| variant | free | slow_lead | stopped | closure |", "|---|---|---|---|---|"]
    for v, r in S.items():
        L.append(f"| {VARIANTS[v]} | " + " | ".join(f"{r.get('pdms_' + k, float('nan')):.4f}" for k in ("free", "slow_lead", "stopped", "closure")) + " |")
    L += ["\n## Latency (1 CPU thread, seed means)\n", "| variant | single scene (ms) | batch of 256 (ms) |", "|---|---|---|"]
    for v, r in S.items():
        L.append(f"| {VARIANTS[v]} | {r['lat_single_ms']:.1f} | {r['lat_batch256_ms']:.0f} |")
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
