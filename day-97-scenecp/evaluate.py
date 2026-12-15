"""Calibrate (object / hierarchical / scene-level CP) x (unscaled / isotropic / per-axis scales) and test.

    python evaluate.py --part test --family S --seed 0
    python evaluate.py --part report
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from scenecp.models import expand, hierarchical_cp, object_cp, scales, scene_cp, scene_scores, scores
from scenecp.world import CLASSES, COND
from train import FAMILIES, ROOT, load, load_model, predict, to_t

BETA, ALPHA, OBJ_LEVEL = 0.9, 0.1, 0.9
MODES = ["unscaled", "iso", "axis"]
CALS = ["object", "hier", "scene", "object_matched"]
R, N_CAL = 50, 750                      # calibration resamples, scenes per resample


def calibrate(kind, s, scene, beta=BETA, alpha=ALPHA):
    if kind == "object":
        return object_cp(s, OBJ_LEVEL)
    if kind == "hier":
        return hierarchical_cp(s, scene, OBJ_LEVEL)
    if kind == "scene":
        return scene_cp(s, scene, beta, alpha)
    if kind == "object_matched":
        # object-level CP whose level is raised ON THE CALIBRATION SET until >= 1 - alpha of its scenes meet beta
        S = scene_scores(s, scene, beta)
        for lv in np.arange(0.90, 0.9995, 0.0025):
            q = object_cp(s, lv)
            if (S <= q).mean() >= 1 - alpha:
                return q
        return object_cp(s, 0.9995)
    raise ValueError(kind)


def test_metrics(q, s, scene, cond, pred, sc, beta=BETA, cls=None):
    cov = s <= q
    ids, inv = np.unique(scene, return_inverse=True)
    frac = np.bincount(inv, cov) / np.bincount(inv)
    ok = frac >= beta - 1e-9
    grown = expand(pred, sc, q)
    ratio = grown[:, 2] * grown[:, 3] / (pred[:, 2] * pred[:, 3])
    scond = np.array([cond[scene == j][0] for j in ids])
    out = dict(q=float(q), scene_ok=float(ok.mean()), obj_cov=float(cov.mean()), area_med=float(np.median(ratio)),
               area_mean=float(ratio.mean()), margin_long_med=float(np.median(q * sc[:, 0])),
               margin_lat_med=float(np.median(q * sc[:, 1])))
    if cls is not None:
        out["area_med_car"] = float(np.median(ratio[cls == 0]))
        out["area_med_ped"] = float(np.median(ratio[cls == 3]))
    for c in range(3):
        out[f"scene_ok_{COND[c]}"] = float(ok[scond == c].mean())
        out[f"obj_cov_{COND[c]}"] = float(cov[cond == c].mean())
    return out


def run_test(family, seed):
    torch.set_num_threads(1)
    model = load_model(family, seed)
    cal, te = load("cal"), load("test")
    pc, sc_c, ec = predict(model, cal)
    pt, sc_t, et = predict(model, te)
    rng = np.random.default_rng(100 + seed)
    cal_ids = np.unique(cal["scene"])
    res = {}
    for mode in MODES:
        s_c, s_t = scores(ec, sc_c, mode), scores(et, sc_t, mode)
        k_t = scales(sc_t, mode)
        for kind in CALS:
            rows = []
            for r in range(R):
                pick = rng.choice(cal_ids, N_CAL, replace=False)
                m = np.isin(cal["scene"], pick)
                q = calibrate(kind, s_c[m], cal["scene"][m])
                rows.append(test_metrics(q, s_t, te["scene"], te["cond"], pt, k_t, cls=te["cls"]))
            res[f"{kind}/{mode}"] = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]} | {
                "scene_ok_min": float(np.min([x["scene_ok"] for x in rows])),
                "scene_ok_max": float(np.max([x["scene_ok"] for x in rows]))}
            # full calibration set (used by the clip)
            q_full = calibrate(kind, s_c, cal["scene"])
            res[f"{kind}/{mode}"]["q_full"] = float(q_full)
    # beta = 0.8 sensitivity for the headline pair
    for mode in ("unscaled", "axis"):
        s_c, s_t = scores(ec, sc_c, mode), scores(et, sc_t, mode)
        for kind in ("object", "scene"):
            q = calibrate(kind, s_c, cal["scene"], beta=0.8)
            res[f"beta0.8/{kind}/{mode}"] = test_metrics(q, s_t, te["scene"], te["cond"], pt, scales(sc_t, mode), beta=0.8)
    # detector quality + scale diagnostics on test
    diag = dict(excess_long_mean=float(et[:, 0].mean()), excess_lat_mean=float(et[:, 1].mean()),
                excess_long_p90=float(np.quantile(et[:, 0], 0.9)), excess_lat_p90=float(np.quantile(et[:, 1], 0.9)),
                centre_err=float(np.hypot(pt[:, 0] - te["gt"][:, 0], pt[:, 1] - te["gt"][:, 1]).mean()),
                prop_centre_err=float(np.hypot(te["prop"][:, 0] - te["gt"][:, 0], te["prop"][:, 1] - te["gt"][:, 1]).mean()),
                inside_sigma=float((et <= sc_t).all(1).mean()))
    for c, name in enumerate(CLASSES):
        m = te["cls"] == c
        diag[f"sigma_{name}"] = [float(sc_t[m, 0].mean()), float(sc_t[m, 1].mean())]
        diag[f"excess_p90_{name}"] = [float(np.quantile(et[m, 0], 0.9)), float(np.quantile(et[m, 1], 0.9))]
    for c, name in enumerate(COND):
        m = te["cond"] == c
        diag[f"sigma_{name}"] = [float(sc_t[m, 0].mean()), float(sc_t[m, 1].mean())]
    # within-scene correlation of misses: share of object-level misses that fall in the worst 10 % of scenes
    s_t = scores(et, sc_t, "axis")
    q = object_cp(scores(ec, sc_c, "axis"), OBJ_LEVEL)
    miss = s_t > q
    ids, inv = np.unique(te["scene"], return_inverse=True)
    mrate = np.bincount(inv, miss) / np.bincount(inv)
    worst = np.argsort(-mrate)[: len(ids) // 10]
    diag["miss_share_worst10pct_scenes"] = float(np.isin(inv, worst)[miss].mean())
    perm_rate = []
    for _ in range(20):                                  # same statistic if misses were spread at random
        mp = rng.permutation(miss)
        mr = np.bincount(inv, mp) / np.bincount(inv)
        wp = np.argsort(-mr)[: len(ids) // 10]
        perm_rate.append(np.isin(inv, wp)[mp].mean())
    diag["miss_share_worst10pct_scenes_shuffled"] = float(np.mean(perm_rate))
    # latency: refiner on one scene (~10 objects), 1 thread
    b = to_t(te, slice(0, 10))
    times = []
    with torch.no_grad():
        for i in range(200):
            t = time.perf_counter()
            model(b["pts"], b["mask"], b["glob"])
            times.append(time.perf_counter() - t)
    diag["latency_ms_median"] = float(np.median(times[20:]) * 1e3)
    diag["params"] = sum(p.numel() for p in model.parameters())
    json.dump(dict(results=res, diag=diag), open(ROOT / f"results/test_{family}_seed{seed}.json", "w"), indent=1)
    print(family, seed, json.dumps({k: (v["scene_ok"], v["area_med"]) for k, v in res.items() if "/" in k and "beta" not in k}))


def report():
    out = {}
    lines = ["# Results (toy scene-level conformal BEV boxes)\n",
             f"beta = {BETA} (fraction of a scene's detected objects that must be inside their expanded box), "
             f"alpha = {ALPHA} (target: >= 90 % of scenes meet beta). Object-level / hierarchical CP target "
             f"{OBJ_LEVEL:.0%} object coverage. Each cell: mean over 3 detector seeds x {R} calibration draws of "
             f"{N_CAL} scenes; test = 2,000 scenes, ~19.5 k detected objects.\n"]
    for fam in FAMILIES:
        T = [json.load(open(ROOT / f"results/test_{fam}_seed{s}.json")) for s in range(3)]
        out[fam] = {}
        lines.append(f"\n## Detector {fam} ({T[0]['diag']['params']:,} params)\n")
        lines.append("| calibrator | scaling | q | scenes meeting beta | (fog) | object coverage | median area ratio | (cars) | (pedestrians) | median margin long / lat (m) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for kind in CALS:
            for mode in MODES:
                key = f"{kind}/{mode}"
                agg = {k: float(np.mean([t["results"][key][k] for t in T])) for k in T[0]["results"][key]}
                agg["seed_scene_ok"] = [t["results"][key]["scene_ok"] for t in T]
                out[fam][key] = agg
                lines.append(f"| {kind} | {mode} | {agg['q']:.3f} | {100 * agg['scene_ok']:.1f} % | {100 * agg['scene_ok_fog']:.1f} % | "
                             f"{100 * agg['obj_cov']:.1f} % | {agg['area_med']:.3f} | {agg['area_med_car']:.3f} | {agg['area_med_ped']:.2f} | "
                             f"{agg['margin_long_med']:.2f} / {agg['margin_lat_med']:.2f} |")
        for key in ("beta0.8/object/axis", "beta0.8/scene/axis", "beta0.8/scene/unscaled"):
            agg = {k: float(np.mean([t["results"][key][k] for t in T])) for k in T[0]["results"][key]}
            out[fam][key] = agg
        lines.append(f"\nbeta = 0.8: scenes meeting it, object CP per-axis {100 * out[fam]['beta0.8/object/axis']['scene_ok']:.1f} % vs scene CP "
                     f"per-axis {100 * out[fam]['beta0.8/scene/axis']['scene_ok']:.1f} %; median area ratio scene CP per-axis "
                     f"{out[fam]['beta0.8/scene/axis']['area_med']:.3f} vs unscaled {out[fam]['beta0.8/scene/unscaled']['area_med']:.3f}\n")
        D = {k: (np.mean([t["diag"][k] for t in T], 0).tolist() if isinstance(T[0]["diag"][k], list) else float(np.mean([t["diag"][k] for t in T])))
             for k in T[0]["diag"]}
        out[fam]["diag"] = D
        lines.append("Diagnostics (test, mean over seeds):\n")
        lines.append(f"* centre error {D['centre_err']:.3f} m (proposal {D['prop_centre_err']:.3f} m); axis excess mean long "
                     f"{D['excess_long_mean']:.3f} / lat {D['excess_lat_mean']:.3f} m, P90 {D['excess_long_p90']:.3f} / {D['excess_lat_p90']:.3f} m")
        lines.append(f"* learned sigma (long, lat) by class: " + ", ".join(f"{c} ({D['sigma_' + c][0]:.2f}, {D['sigma_' + c][1]:.2f})" for c in CLASSES))
        lines.append(f"* learned sigma by condition: " + ", ".join(f"{c} ({D['sigma_' + c][0]:.2f}, {D['sigma_' + c][1]:.2f})" for c in COND))
        lines.append(f"* share of object-level misses in the worst 10 % of scenes: {100 * D['miss_share_worst10pct_scenes']:.1f} % "
                     f"(if misses were spread at random: {100 * D['miss_share_worst10pct_scenes_shuffled']:.1f} %)")
        lines.append(f"* refiner latency, one scene of 10 objects, 1 CPU thread: {D['latency_ms_median']:.2f} ms\n")
    json.dump(out, open(ROOT / "results/summary.json", "w"), indent=1)
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="test")
    ap.add_argument("--family", default="S")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.part == "test":
        run_test(a.family, a.seed)
    else:
        report()
