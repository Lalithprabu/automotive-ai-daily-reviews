"""Held-out evaluation on AGED test cells (never seen, mild distribution shift).

* offline: every trained model, 3 seeds
* baselines: persistence, nominal physics (ECM + two-node thermal model rolled forward with the known load)
* online LoRA: per test cell, fresh rank-4 adapters, updated every 60 s from windows whose targets are ALREADY
  observed (masked loss over the observed part of the horizon); strictly causal.
Errors are against the TRUE surface temperature (the sensor has 0.01 degC noise).

    python evaluate.py            # ~15 min on 2 CPUs
"""
from __future__ import annotations

import copy
import json
from multiprocessing import Pool

import numpy as np
import torch

from batt.model import BLOCK, masked_mse
from batt.sim import physics_forecast
from train import H, L, ROOT, STRIDE, load, load_model, origins, windows

HZ = {10: 1, 100: 19, 300: 59}                # horizon (s) -> index into the K = 60 forecast points
CHEMS = ("lco", "nmc")
SEEDS = (0, 1, 2)
OFFLINE = [("full", "ecm", "load"), ("full", "raw", "load"), ("gru", "ecm", "load"), ("itr", "ecm", "load")]
ONLINE = [("full", "ecm", "load"), ("full", "raw", "load")]
LORA = dict(every=60, steps=3, batch=64, lr=1e-3, recent=48)    # lr: best mean 300 s RMSE over both chemistries on valaged cells (tune_lora.py)


def truth(d, p, t0):
    tk = t0[:, None] + BLOCK * np.arange(1, H // BLOCK + 1)[None]
    return d["Ts_true"][p[:, None], tk]                           # (N, K)


@torch.no_grad()
def predict(model, norm, d, p, t0, future="load", bs=1024):
    out = []
    for i in range(0, len(p), bs):
        past, fut, _, Ts_now = windows(d, p[i:i + bs], t0[i:i + bs], future)
        xp, xf = norm(past, fut)
        out.append(model(xp, xf).numpy() + Ts_now[:, None])
    return np.concatenate(out)                                     # (N, K) absolute degC


def physics(chem, d, p, t0):
    tf = t0[:, None] + np.arange(1, H + 1)[None]
    full = physics_forecast(chem, d["Ts"][p, t0], d["Ta"][p[:, None], tf], d["I"][p[:, None], tf],
                            d["z"][p, t0], d["v1"][p, t0], d["v2"][p, t0], d["h"][p, t0],
                            dTs0=(d["Ts"][p, t0] - d["Ts"][p, t0 - 20]) / 20.0)
    return full[:, BLOCK - 1::BLOCK]                               # (N, K)


def online_lora(model, norm, d, cell_profiles, sd_k, future="load", seed=0, on_step=None):
    """Stream ONE test cell (its profiles in order, adapters carried across them).
    At each update time tau (every LORA['every'] s) the adapters take LORA['steps'] Adam steps on windows with
    origin t' < tau, masking forecast points t' + BLOCK k > tau (not yet observed). Predictions for origins in
    [tau, tau + every) are then made with those adapters. Returns {profile: (N_origins, K) absolute preds} and
    the per-update loss log."""
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    params = m.enable_lora(True, reset=True)
    opt = torch.optim.Adam(params, lr=LORA["lr"])
    sd = torch.tensor(sd_k, dtype=torch.float32)
    rng = np.random.default_rng(seed)
    buf_p, buf_f, buf_y, buf_t, buf_prev = [], [], [], [], []      # windows seen so far for this cell
    preds, log = {}, []
    T = d["I"].shape[1]
    t0s = np.arange(L - 1, T - H, STRIDE)
    kk = BLOCK * np.arange(1, H // BLOCK + 1)
    per = LORA["every"] // STRIDE
    for pi, prof in enumerate(cell_profiles):
        pp = np.full(len(t0s), prof)
        past, fut, y, Ts_now = windows(d, pp, t0s, future)
        xp, xf = norm(past, fut)
        Y = torch.from_numpy(y)
        out = np.zeros((len(t0s), H // BLOCK), np.float32)
        for c in range(0, len(t0s), per):
            tau = t0s[c]
            # ---------------- adapt on what is already observed
            cur = np.where(t0s < tau)[0]
            n_prev = sum(len(b) for b in buf_prev)
            if len(cur) + n_prev >= 8:
                for _ in range(LORA["steps"]):
                    rec = cur[-LORA["recent"]:]
                    n_old = LORA["batch"] - len(rec)
                    parts_p, parts_f, parts_y, parts_m = [xp[rec]], [xf[rec]], [Y[rec]], []
                    parts_m.append(torch.from_numpy(((t0s[rec][:, None] + kk[None]) <= tau).astype(np.float32)))
                    pool = np.concatenate([cur[:-LORA["recent"]] if len(cur) > LORA["recent"] else np.array([], int)])
                    if n_prev and n_old > 0:                       # earlier profiles: fully observed
                        bp = torch.cat([b[0] for b in buf_prev]); bf = torch.cat([b[1] for b in buf_prev])
                        by = torch.cat([b[2] for b in buf_prev])
                        j = rng.integers(0, len(by), n_old)
                        parts_p.append(bp[j]); parts_f.append(bf[j]); parts_y.append(by[j])
                        parts_m.append(torch.ones(len(j), len(kk)))
                    elif len(pool) and n_old > 0:
                        j = rng.choice(pool, min(n_old, len(pool)), replace=False)
                        parts_p.append(xp[j]); parts_f.append(xf[j]); parts_y.append(Y[j])
                        parts_m.append(torch.from_numpy(((t0s[j][:, None] + kk[None]) <= tau).astype(np.float32)))
                    bp_, bf_, by_, bm_ = (torch.cat(x) for x in (parts_p, parts_f, parts_y, parts_m))
                    loss = masked_mse(m(bp_, bf_) / sd, by_ / sd, bm_)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                log.append(dict(profile=int(prof), tau=int(tau), loss=float(loss.detach()),
                                lora_norm=float(sum((q.B @ q.A).detach().norm() ** 2 for q in m.lora_layers()) ** 0.5)))
            # ---------------- forecast the next origins
            sl = slice(c, c + per)
            with torch.no_grad():
                out[sl] = m(xp[sl], xf[sl]).numpy() + Ts_now[sl, None]
            if on_step is not None:
                on_step(pi, c, out[sl], log[-1] if log else None)
        preds[int(prof)] = out
        buf_prev.append((xp, xf, Y))
    return preds, log


def rmse_h(err):
    return {h: float(np.sqrt((err[:, i] ** 2).mean())) for h, i in HZ.items()}


def job_online(args):
    chem, variant, feats, future, seed = args
    torch.set_num_threads(1)
    d = load(chem, "test")
    model, norm, ck = load_model(chem, variant, feats, future, seed)
    p, t0 = origins(d)
    preds = np.zeros((len(p), H // BLOCK), np.float32)
    logs = []
    for c in np.unique(d["cell"]):
        profs = np.where(d["cell"] == c)[0]
        pr, lg = online_lora(model, norm, d, profs, ck["sd_k"], future, seed)
        for prof, v in pr.items():
            preds[p == prof] = v
        logs += lg
    return args, preds, logs


def boot_ci(a, b, cells, n=2000, seed=0):
    """Paired bootstrap over test CELLS of RMSE(a) - RMSE(b); a, b squared errors (N,)."""
    rng = np.random.default_rng(seed)
    uc = np.unique(cells)
    sa = np.array([a[cells == c].sum() for c in uc]); sb = np.array([b[cells == c].sum() for c in uc])
    nn_ = np.array([(cells == c).sum() for c in uc])
    ds = []
    for _ in range(n):
        j = rng.integers(0, len(uc), len(uc))
        ds.append(np.sqrt(sa[j].sum() / nn_[j].sum()) - np.sqrt(sb[j].sum() / nn_[j].sum()))
    return float(np.sqrt(sa.sum() / nn_.sum()) - np.sqrt(sb.sum() / nn_.sum())), np.percentile(ds, [2.5, 97.5]).tolist()


def main():
    torch.set_num_threads(2)
    S = dict(rmse={}, per_seed={}, curves={}, diffs={}, early_late={}, n_params={}, notes={})
    jobs = [(c, *o, s) for c in CHEMS for o in ONLINE for s in SEEDS]
    with Pool(2) as pool:
        online = pool.map(job_online, jobs)
    online = {a: (pr, lg) for a, pr, lg in online}
    for chem in CHEMS:
        d = load(chem, "test")
        p, t0 = origins(d)
        Y = truth(d, p, t0)
        cells = d["cell"][p]
        sq = {}
        Ts_now = d["Ts"][p, t0]
        E = {"persistence": Ts_now[:, None] - Y, "physics (nominal ECM+thermal)": physics(chem, d, p, t0) - Y}
        for name, e in E.items():
            S["rmse"][f"{chem}|{name}"] = rmse_h(e)
            S["curves"][f"{chem}|{name}"] = np.sqrt((e ** 2).mean(0)).tolist()
            sq[name] = e ** 2
        for variant, feats, future in OFFLINE + [("full", "ecm", "none")]:
            seeds = SEEDS if future == "load" else (0,)
            errs = []
            for s in seeds:
                try:
                    model, norm, ck = load_model(chem, variant, feats, future, s)
                except FileNotFoundError:
                    continue
                e = predict(model, norm, d, p, t0, future) - Y
                errs.append(e)
                S["per_seed"][f"{chem}|{variant}|{feats}|{future}|s{s}|offline"] = rmse_h(e)
                S["n_params"][f"{variant}|{feats}"] = ck["n_params"]
            if not errs:
                continue
            name = f"{variant}|{feats}|{future}|offline"
            S["rmse"][f"{chem}|{name}"] = {h: float(np.mean([rmse_h(e)[h] for e in errs])) for h in HZ}
            S["rmse"][f"{chem}|{name}"].update({f"sd{h}": float(np.std([rmse_h(e)[h] for e in errs])) for h in HZ})
            S["curves"][f"{chem}|{name}"] = np.mean([np.sqrt((e ** 2).mean(0)) for e in errs], 0).tolist()
            sq[name] = np.mean([e ** 2 for e in errs], 0)
        for variant, feats, future in ONLINE:
            errs = []
            for s in SEEDS:
                pr, lg = online[(chem, variant, feats, future, s)]
                e = pr - Y
                errs.append(e)
                S["per_seed"][f"{chem}|{variant}|{feats}|{future}|s{s}|lora"] = rmse_h(e)
            name = f"{variant}|{feats}|{future}|lora"
            S["rmse"][f"{chem}|{name}"] = {h: float(np.mean([rmse_h(e)[h] for e in errs])) for h in HZ}
            S["rmse"][f"{chem}|{name}"].update({f"sd{h}": float(np.std([rmse_h(e)[h] for e in errs])) for h in HZ})
            S["curves"][f"{chem}|{name}"] = np.mean([np.sqrt((e ** 2).mean(0)) for e in errs], 0).tolist()
            sq[name] = np.mean([e ** 2 for e in errs], 0)
            # does adaptation help more later in a cell's life? first profile, first 10 min vs the rest
            first = (d["cell"][p] >= 0) & (np.isin(p, [np.where(d["cell"] == c)[0][0] for c in np.unique(d["cell"])]))
            early = first & (t0 < L - 1 + 600)
            off = sq.get(f"{variant}|{feats}|{future}|offline")
            S["early_late"][f"{chem}|{variant}|{feats}"] = {
                w: dict(offline=float(np.sqrt(off[msk, 59].mean())), lora=float(np.sqrt(sq[name][msk, 59].mean())))
                for w, msk in (("first 10 min of a new cell", early), ("rest", ~early))}
        ref = "full|ecm|load|lora"
        for other in [k for k in sq if k != ref]:
            for h, i in HZ.items():
                S["diffs"][f"{chem}|{ref} - {other}|{h}s"] = boot_ci(sq[ref][:, i], sq[other][:, i], cells)
        for a, b in (("full|ecm|load|offline", "full|raw|load|offline"), ("full|ecm|load|offline", "gru|ecm|load|offline"),
                     ("full|ecm|load|offline", "itr|ecm|load|offline"), ("full|raw|load|lora", "full|raw|load|offline")):
            for h, i in HZ.items():
                S["diffs"][f"{chem}|{a} - {b}|{h}s"] = boot_ci(sq[a][:, i], sq[b][:, i], cells)
    json.dump(S, open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(S)
    print(open(ROOT / "results/RESULTS.md").read())


LABEL = {"persistence": "Persistence (Ts stays put)", "physics (nominal ECM+thermal)": "Physics only: nominal ECM + 2-node thermal, rolled forward",
         "itr|ecm|load|offline": "iTransformer only (+ECM/EKF features)", "gru|ecm|load|offline": "GRU only (+ECM/EKF features)",
         "full|raw|load|offline": "iTransformer+GRU, raw signals only (no ECM/EKF)",
         "full|raw|load|lora": "iTransformer+GRU, raw signals + online LoRA",
         "full|ecm|load|offline": "ECM-iTGRU (iTransformer+GRU+ECM/EKF), offline",
         "full|ecm|load|lora": "**ECM-iTGRU + online LoRA (full method)**",
         "full|ecm|none|offline": "ECM-iTGRU offline, WITHOUT the future load plan"}


def write_md(S):
    L_ = ["# Results (synthetic cells; 10 AGED held-out cells x 2 one-hour profiles per chemistry; origins every 10 s)\n",
          "RMSE of the surface-temperature forecast against the true surface temperature (degC). Neural rows: mean "
          "(sd) over 3 seeds; 'without load plan' 1 seed.\n"]
    for chem, lab in (("lco", "LCO-like cells"), ("nmc", "NMC-like cells")):
        L_.append(f"\n## {lab}\n\n| Model | 10 s | 100 s | 300 s |\n|---|---|---|---|")
        for k in LABEL:
            r = S["rmse"].get(f"{chem}|{k}")
            if r is None:
                continue
            f = lambda h: f"{r[h]:.4f}" + (f" ({r['sd' + str(h)]:.4f})" if f"sd{h}" in r else "")
            L_.append(f"| {LABEL[k]} | {f(10)} | {f(100)} | {f(300)} |")
    L_.append("\nPaper (abstract, real LCO / NMC cells): 10 s 0.0491 / 0.0065, 100 s 0.1703 / 0.1037, 300 s 0.5867 / 0.2556 degC.\n")
    L_.append("\n## Paired RMSE differences, 95% bootstrap CI over the 10 test cells (seed-averaged squared errors)\n")
    L_.append("| comparison | delta (degC) | CI |\n|---|---|---|")
    for k, (dv, ci) in S["diffs"].items():
        L_.append(f"| {k} | {dv:+.4f} | {ci[0]:+.4f}..{ci[1]:+.4f} |")
    L_.append("\n## When does online LoRA help? 300 s RMSE (degC)\n\n| chem / model | window | offline | LoRA |\n|---|---|---|---|")
    for k, v in S["early_late"].items():
        for w, r in v.items():
            L_.append(f"| {k} | {w} | {r['offline']:.4f} | {r['lora']:.4f} |")
    L_.append("\n## Per seed\n\n| run | 10 s | 100 s | 300 s |\n|---|---|---|---|")
    for k, r in S["per_seed"].items():
        L_.append(f"| {k} | {r[10]:.4f} | {r[100]:.4f} | {r[300]:.4f} |")
    L_.append("\nParameters: " + ", ".join(f"{k}: {v:,}" for k, v in S["n_params"].items()))
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
