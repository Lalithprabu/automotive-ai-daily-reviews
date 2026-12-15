"""Held-out evaluation of all variants / seeds -> results/summary.json and results/RESULTS.md.

    python evaluate.py
Point metrics on the 48 test cells (and the 24 shift cells). For the probabilistic variants: NLL, 90 % interval
coverage (PICP) and mean width (MPIW) before and after isotonic calibration fitted on the 24 calibration cells,
rank correlation between predicted std and |error|, and the aleatoric / epistemic split (evidential only).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from scipy import stats

from bemsoh.models import IsotonicCalibrator, build_model, cdf, n_params, predictive, raw_interval
from train import ROOT, load_split, predict

VARIANTS = ["lstm", "cnn", "bem_point", "bem_gauss", "bem_uni_evid", "bem_evid"]
LABEL = dict(lstm="LSTM (MSE)", cnn="Multi-scale CNN (MSE)", bem_point="BEM encoder + point head (MSE)",
             bem_gauss="BEM encoder + Gaussian NLL head", bem_uni_evid="Uni-directional Mamba + evidential",
             bem_evid="BEM-SOH (bi-Mamba + evidential)")
PROB = {"bem_gauss", "bem_uni_evid", "bem_evid"}
SEEDS = [0, 1, 2]
Q = 0.90


def load(variant, seed):
    m = build_model(variant)
    m.load_state_dict(torch.load(ROOT / f"results/ckpt/{variant}_s{seed}.pt"))
    return m.eval()


def nll(pred, y):
    return float(-np.mean(stats.t.logpdf((y - pred["loc"]) / pred["scale"], pred["df"]) - np.log(pred["scale"])))


def point(mean, y):
    e = mean - y
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()), p95=float(np.percentile(np.abs(e), 95)))


def evaluate_one(variant, seed, data):
    m = load(variant, seed)
    kind = m.head_kind
    res, preds = {}, {}
    for split in ("cal", "test", "shift"):
        preds[split] = predictive(predict(m, data[split]["xn"]), kind)
    for split in ("test", "shift"):
        y = data[split]["y"]
        r = point(preds[split]["mean"], y)
        if variant in PROB:
            p = preds[split]
            lo, hi = raw_interval(p, Q)
            cal = IsotonicCalibrator().fit(cdf(preds["cal"], data["cal"]["y"]))
            clo, chi = cal.interval(p, Q)
            err = np.abs(p["mean"] - y)
            std = (hi - lo) / 2
            conf = std <= np.median(std)
            r.update(nll=nll(p, y), picp_raw=float(((y >= lo) & (y <= hi)).mean()), mpiw_raw=float((hi - lo).mean()),
                     picp_cal=float(((y >= clo) & (y <= chi)).mean()), mpiw_cal=float((chi - clo).mean()),
                     spearman_std_err=float(stats.spearmanr(std, err)[0]),
                     mae_confident_half=float(err[conf].mean()), mae_uncertain_half=float(err[~conf].mean()))
            if "epi_std" in p:
                r.update(alea_med=float(np.median(p["alea_std"])), epi_med=float(np.median(p["epi_std"])),
                         spearman_alea_noise=float(stats.spearmanr(p["alea_std"], data[split]["sig_v"])[0]),
                         spearman_alea_soc0=float(stats.spearmanr(p["alea_std"], data[split]["soc0"])[0]),
                         spearman_epi_err=float(stats.spearmanr(p["epi_std"], err)[0]))
        res[split] = r
    return res


def latency(variant):
    torch.set_num_threads(1)
    m = load(variant, 0)
    x1, xb = torch.randn(1, 128, 4), torch.randn(1024, 128, 4)
    with torch.no_grad():
        for _ in range(3):
            m(x1)
        t = time.perf_counter()
        for _ in range(50):
            m(x1)
        one = (time.perf_counter() - t) / 50 * 1e3
        t = time.perf_counter()
        m(xb)
        batch = (time.perf_counter() - t) * 1e3
    return dict(single_ms=one, batch1024_ms=batch, per_sample_batched_ms=batch / 1024, params=n_params(m))


def agg(rows):
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys} | {
        f"{k}_seeds": [round(r[k], 4) for r in rows] for k in ("mae", "picp_cal", "mpiw_cal") if k in rows[0]}


def main():
    torch.set_num_threads(1)
    data = {s: load_split(s) for s in ("cal", "test", "shift")}
    per = {v: [evaluate_one(v, s, data) for s in SEEDS] for v in VARIANTS}
    S = dict(test={}, shift={}, latency={}, n=dict(test_cells=48, test_samples=int(len(data["test"]["y"])),
                                                  shift_cells=24, shift_samples=int(len(data["shift"]["y"])),
                                                  cal_samples=int(len(data["cal"]["y"]))))
    for v in VARIANTS:
        for split in ("test", "shift"):
            S[split][v] = agg([r[split] for r in per[v]])
        S["latency"][v] = latency(v)
    # noise terciles for the headline model vs LSTM (seed-mean)
    sv = data["test"]["sig_v"]
    edges = np.quantile(sv, [0, 1 / 3, 2 / 3, 1])
    terc = {}
    for v in ("lstm", "bem_evid"):
        errs = []
        for s in SEEDS:
            m = load(v, s)
            p = predictive(predict(m, data["test"]["xn"]), m.head_kind)
            errs.append(np.abs(p["mean"] - data["test"]["y"]))
        e = np.mean(errs, 0)
        terc[v] = [float(e[(sv >= edges[i]) & (sv <= edges[i + 1])].mean()) for i in range(3)]
    S["noise_terciles_mV"] = [round(1e3 * float(x), 2) for x in edges]
    S["mae_by_noise_tercile"] = terc
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(S)
    print(open(ROOT / "results/RESULTS.md").read())


def pct(x):
    return "~0 %" if abs(100 * x) < 0.5 else f"{100 * x:+.0f} %"


def write_md(S):
    L = ["# Results (toy BEM-SOH, synthetic LFP fast-charge fleet)", "",
         f"Test: {S['n']['test_cells']} held-out cells ({S['n']['test_samples']} windows). Shift: {S['n']['shift_cells']} cells "
         f"at 8-15 degC / 6.5-8C, never in training ({S['n']['shift_samples']} windows). Isotonic calibration fitted on "
         f"24 separate cells ({S['n']['cal_samples']} windows). Mean over seeds 0, 1, 2. SOH in %.", "",
         "## Accuracy (test)", "", "| variant | params | MAE | (per seed) | RMSE | R^2 | P95 abs err |", "|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        r = S["test"][v]
        L.append(f"| {LABEL[v]} | {S['latency'][v]['params']:,} | {r['mae']:.3f} | {', '.join(f'{x:.3f}' for x in r['mae_seeds'])} | "
                 f"{r['rmse']:.3f} | {r['r2']:.4f} | {r['p95']:.3f} |")
    L += ["", "## Uncertainty (test, nominal 90 % intervals)", "",
          "| variant | NLL | PICP raw | MPIW raw | PICP calibrated | MPIW calibrated | width change | Spearman(std, abs err) | MAE confident half / uncertain half |",
          "|---|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        if v not in PROB:
            continue
        r = S["test"][v]
        L.append(f"| {LABEL[v]} | {r['nll']:.3f} | {r['picp_raw']:.3f} | {r['mpiw_raw']:.2f} | {r['picp_cal']:.3f} | "
                 f"{r['mpiw_cal']:.2f} | {pct(r['mpiw_cal'] / r['mpiw_raw'] - 1)} | {r['spearman_std_err']:.2f} | "
                 f"{r['mae_confident_half']:.3f} / {r['mae_uncertain_half']:.3f} |")
    L += ["", "## Evidential split (test vs shift)", "",
          "| variant | split | median aleatoric std | median epistemic std | Spearman(aleatoric, sensor noise) | Spearman(aleatoric, start SOC) | Spearman(epistemic, abs err) |",
          "|---|---|---|---|---|---|---|"]
    for v in ("bem_uni_evid", "bem_evid"):
        for split in ("test", "shift"):
            r = S[split][v]
            L.append(f"| {LABEL[v]} | {split} | {r['alea_med']:.3f} | {r['epi_med']:.3f} | {r['spearman_alea_noise']:.2f} | {r['spearman_alea_soc0']:.2f} | {r['spearman_epi_err']:.2f} |")
    L += ["", "## Shift set (8-15 degC ambient, 6.5-8C protocols)", "", "| variant | MAE | PICP raw | PICP calibrated | MPIW calibrated |", "|---|---|---|---|---|"]
    for v in VARIANTS:
        r = S["shift"][v]
        extra = f"{r['picp_raw']:.3f} | {r['picp_cal']:.3f} | {r['mpiw_cal']:.2f}" if v in PROB else "- | - | -"
        L.append(f"| {LABEL[v]} | {r['mae']:.3f} | {extra} |")
    L += ["", "## Error by sensor-noise tercile (test, seed mean)", "",
          f"Voltage-noise tercile edges (mV): {S['noise_terciles_mV']}", "", "| variant | low | mid | high |", "|---|---|---|---|"]
    for v, t in S["mae_by_noise_tercile"].items():
        L.append(f"| {LABEL[v]} | {t[0]:.3f} | {t[1]:.3f} | {t[2]:.3f} |")
    L += ["", "## Latency (1 CPU thread, seed-0 weights)", "", "| variant | single window (ms) | batch of 1024 (ms) | per window, batched (ms) |", "|---|---|---|---|"]
    for v in VARIANTS:
        r = S["latency"][v]
        L.append(f"| {LABEL[v]} | {r['single_ms']:.2f} | {r['batch1024_ms']:.0f} | {r['per_sample_batched_ms']:.3f} |")
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
