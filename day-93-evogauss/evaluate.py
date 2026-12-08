"""Evaluate every checkpoint + non-learned baselines on the 1,000 held-out scenes.

Metrics (accumulated over scenes, as Occ3D does):
    IoU      binary occupancy (any class) per future step;  mIoU = mean of vehicle / pedestrian / structure IoU
    mean over 1 / 2 / 3 s (the paper's "mean mIoU / mean IoU over 1/2/3 s")
    ego L2   at 1 / 2 / 3 s (m)
    Gaussian-level (Gaussian models only, NOT used in training): endpoint error of each vehicle / pedestrian
    Gaussian vs the true future of the body point it was spawned on; structural drift = mean |d_ij(3 s) - d_ij(0)|
    over Gaussian pairs of the same vehicle; scatter = share of vehicle Gaussians > 2 m from their true point at 3 s.

    python evaluate.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from evogauss.models import occ_from_log1m, render
from evogauss.sim import NC, T_FUT
from train import ROOT, batch, load_split, run_model

S = len(T_FUT)
H123 = [1, 3, 5]
NAMES = dict(full="EvoGauss-lite (camera-LiDAR init)", nolc="w/o local consistency", cam="EvoGauss-lite, camera-only init",
             dense="ConvGRU dense world model", dense_cam="ConvGRU, camera-only perception")


def gauss_occ(b, mu_seq, al_seq):
    B = mu_seq.shape[0]
    occ = [occ_from_log1m(render(mu_seq[:, s], al_seq[:, s], b["gcls"], b["gmask"].float())) for s in range(S)]
    return torch.stack(occ, 1).view(B, S, NC, 48, 48)


def baseline_out(name, b):
    B, N = b["gmask"].shape
    if name == "oracle":                                                    # true current occupancy, frozen
        return dict(occ=b["occ"][:, :1].expand(-1, S, -1, -1, -1).clone(), ego=None)
    t = torch.tensor(T_FUT).view(1, S, 1, 1)
    if name == "persist":
        mu = b["gpos"].unsqueeze(1).expand(-1, S, -1, -1)
    else:                                                                   # tracker + constant velocity
        v = b["gvel"] * (b["gvel"].norm(dim=-1, keepdim=True) > 0.8)          # |v| < 0.8 m/s -> stationary
        mu = b["gpos"].unsqueeze(1) + v.unsqueeze(1) * t
    al = b["gopa"].unsqueeze(1).expand(-1, S, -1)
    v = -b["ego_hist"][:, 1] / 0.5
    ego = v.unsqueeze(1) * t.view(1, S, 1)
    return dict(occ=gauss_occ(b, mu, al), ego=ego, mu=mu, alpha=al)


@torch.no_grad()
def evaluate(get_out, d, bs=50):
    n = len(d["occ"])
    I = np.zeros((n, S, NC + 1)); U = np.zeros((n, S, NC + 1))
    ego = np.full((n, S), np.nan)
    epe_s = np.zeros((n, 2)); epe_n = np.zeros((n, 2)); drift = []; scat = []
    t0 = time.time()
    for i in range(0, n, bs):
        ix = np.arange(i, min(i + bs, n))
        b = batch(d, ix)
        o = get_out(b)
        pr = o["occ"] > 0.5
        gt = b["occ"][:, 1:] > 0.5
        for c in range(NC):
            I[ix, :, c] = (pr[:, :, c] & gt[:, :, c]).sum((2, 3)).numpy()
            U[ix, :, c] = (pr[:, :, c] | gt[:, :, c]).sum((2, 3)).numpy()
        pa, ga = pr.any(2), gt.any(2)
        I[ix, :, NC] = (pa & ga).sum((2, 3)).numpy()
        U[ix, :, NC] = (pa | ga).sum((2, 3)).numpy()
        if o.get("ego") is not None:
            ego[ix] = (o["ego"] - b["ego_fut"]).norm(dim=-1).numpy()
        if "mu" in o:
            mu = o["mu"]                                                     # (B, S, N, 2)
            err = (mu - b["gfut"]).norm(dim=-1)                              # (B, S, N)
            dyn = b["gmask"] & (b["gcls"] < 2)
            mov = dyn & ((b["gfut"][:, -1] - b["gpos"]).norm(dim=-1) > 1.0)
            e3 = err[:, -1]
            epe_s[ix, 0] = (e3 * dyn).sum(1).numpy(); epe_n[ix, 0] = dyn.sum(1).numpy()
            epe_s[ix, 1] = (e3 * mov).sum(1).numpy(); epe_n[ix, 1] = mov.sum(1).numpy()
            veh = (b["gmask"] & (b["gcls"] == 0)).numpy()
            for j in range(len(ix)):
                oid = b["goid"][j].numpy()
                vm = veh[j]
                same = (oid[:, None] == oid[None]) & vm[:, None] & vm[None] & ~np.eye(len(oid), dtype=bool)
                if same.any():
                    p0, p3 = b["gpos"][j].numpy(), mu[j, -1].numpy()
                    d0 = np.linalg.norm(p0[:, None] - p0[None], axis=-1)
                    d3 = np.linalg.norm(p3[:, None] - p3[None], axis=-1)
                    drift.append(float(np.abs(d3 - d0)[same].mean()))
                    scat.append(float((e3[j].numpy()[vm] > 2.0).mean()))
    res = dict(I=I, U=U, ego=ego, epe_s=epe_s, epe_n=epe_n, drift=np.array(drift), scat=np.array(scat),
               sec=time.time() - t0)
    return res


def summarize(r, idx=None):
    idx = slice(None) if idx is None else idx
    I, U = r["I"][idx].sum(0), r["U"][idx].sum(0)                            # (S, C+1)
    iou = 100 * I / np.maximum(U, 1)
    out = dict(iou_curve=iou[:, NC].tolist(), miou_curve=iou[:, :NC].mean(1).tolist(),
               iou=float(iou[H123, NC].mean()), miou=float(iou[H123, :NC].mean()),
               cls=[float(iou[H123, c].mean()) for c in range(NC)])
    if not np.isnan(r["ego"]).all():
        out["ego_l2"] = np.nanmean(r["ego"][idx], 0)[H123].tolist()
    if r["epe_n"].sum() > 0:
        es, en = r["epe_s"][idx].sum(0), r["epe_n"][idx].sum(0)
        out["epe3"] = float(es[0] / max(en[0], 1)); out["epe3_moving"] = float(es[1] / max(en[1], 1))
        out["drift"] = float(r["drift"].mean()); out["scatter"] = float(100 * r["scat"].mean())
    return out


def bootstrap(ra, rb, key, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    N = len(ra["I"])
    base = summarize(ra)[key] - summarize(rb)[key]
    vals = []
    for _ in range(n):
        ix = rng.integers(0, N, N)
        Ia, Ua, Ib, Ub = ra["I"][ix].sum(0), ra["U"][ix].sum(0), rb["I"][ix].sum(0), rb["U"][ix].sum(0)
        ia, ib = 100 * Ia / np.maximum(Ua, 1), 100 * Ib / np.maximum(Ub, 1)
        if key == "miou":
            vals.append(ia[H123, :NC].mean() - ib[H123, :NC].mean())
        else:
            vals.append(ia[H123, NC].mean() - ib[H123, NC].mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(base), float(lo), float(hi)


@torch.no_grad()
def latency(model, kind, d):
    torch.set_num_threads(1)
    b = batch(d, np.arange(1))
    ts = []
    for k in range(12):
        t0 = time.perf_counter()
        run_model(model, kind, b)
        ts.append(time.perf_counter() - t0)
    torch.set_num_threads(2)
    return 1000 * float(np.median(ts[2:]))


def main():
    torch.set_num_threads(2)
    from train import model_from_ckpt
    data = {s: load_split(s, "test") for s in ("fusion", "camera")}
    R, meta = {}, {}
    for sensor in ("fusion", "camera"):
        for bl in ("persist", "cv", "oracle"):
            R[f"{bl}_{sensor}"] = evaluate(lambda b, bl=bl: baseline_out(bl, b), data[sensor])
    for ck in sorted((ROOT / "results/ckpt").glob("*.pt")):
        m, info = model_from_ckpt(ck.stem)
        R[ck.stem] = evaluate(lambda b: run_model(m, info["kind"], b), data[info["sensor"]])
        meta[ck.stem] = dict(variant=info["variant"], seed=info["seed"], sensor=info["sensor"], epoch=info["epoch"],
                             val=info["val"], params=info["params"], ms=latency(m, info["kind"], data[info["sensor"]]))
        print(ck.stem, json.dumps(summarize(R[ck.stem]))[:300], flush=True)
    per = {k: summarize(v) for k, v in R.items()}
    # mean over seeds per variant
    agg = {}
    for k, mm in meta.items():
        agg.setdefault(mm["variant"], []).append(k)
    variants = {}
    for v, ks in agg.items():
        keys = [x for x in per[ks[0]] if not isinstance(per[ks[0]][x], list) or x in ("cls", "ego_l2", "iou_curve", "miou_curve")]
        mean = {}
        for x in keys:
            vals = [per[k][x] for k in ks if x in per[k]]
            mean[x] = np.mean(vals, 0).tolist() if isinstance(vals[0], list) else float(np.mean(vals))
        variants[v] = dict(runs=ks, mean=mean)
    # paired bootstraps (same scenes; same seed where both exist)
    boot = []
    pairs = [("full", "nolc"), ("full", "dense"), ("full", "cam"), ("cam", "dense_cam"), ("dense", "dense_cam")]
    for a, b_ in pairs:
        for s in (0, 1):
            ka, kb = f"{a}_s{s}", f"{b_}_s{s}"
            if ka in R and kb in R:
                for key in ("miou", "iou"):
                    boot.append(dict(a=ka, b=kb, key=key, val=bootstrap(R[ka], R[kb], key)))
    for s in (0, 1):
        if f"full_s{s}" in R:
            for key in ("miou", "iou"):
                boot.append(dict(a=f"full_s{s}", b="cv_fusion", key=key, val=bootstrap(R[f"full_s{s}"], R["cv_fusion"], key)))
    # moving-vs-static breakdown not needed; scene type breakdown for full_s0
    S_ = dict(per=per, meta=meta, variants=variants, boot=boot)
    json.dump(S_, open(ROOT / "results/summary.json", "w"), indent=1)
    write_md(S_)


def write_md(S_):
    per, meta, var, boot = S_["per"], S_["meta"], S_["variants"], S_["boot"]
    L = ["# Results (synthetic BEV world; test: 1,000 held-out scenes)", "",
         "IoU / mIoU in %, accumulated over scenes, mean over 1 / 2 / 3 s. Mean over seeds (n in brackets).", "",
         "| method | perception | mIoU | IoU | vehicle | pedestrian | structure | ego L2 1/2/3 s (m) | EPE@3s dyn / moving (m) | drift (m) | scatter % |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, sensor, m, n=""):
        eg = "/".join(f"{x:.2f}" for x in m["ego_l2"]) if "ego_l2" in m else "-"
        ep = f"{m['epe3']:.2f} / {m['epe3_moving']:.2f}" if "epe3" in m else "-"
        dr = f"{m['drift']:.3f}" if "drift" in m else "-"
        sc = f"{m['scatter']:.1f}" if "scatter" in m else "-"
        c = m["cls"]
        L.append(f"| {name}{n} | {sensor} | **{m['miou']:.2f}** | {m['iou']:.2f} | {c[0]:.2f} | {c[1]:.2f} | {c[2]:.2f} | {eg} | {ep} | {dr} | {sc} |")

    for sensor in ("fusion", "camera"):
        row("Persistence of perceived Gaussians", sensor, per[f"persist_{sensor}"])
        row("Tracker + constant velocity (Gaussians)", sensor, per[f"cv_{sensor}"])
    row("Oracle: TRUE current occupancy, frozen", "-", per["oracle_fusion"])
    for v in ("dense", "dense_cam", "nolc", "full", "cam"):
        if v in var:
            row(NAMES[v], "camera" if "cam" in v else "camera-LiDAR", var[v]["mean"], f" ({len(var[v]['runs'])})")
    L += ["", "Per run:", ""]
    for k, mm in meta.items():
        p = per[k]
        L.append(f"* {k}: mIoU {p['miou']:.2f}, IoU {p['iou']:.2f}" + (f", drift {p['drift']:.3f}, EPE moving {p['epe3_moving']:.2f}" if 'drift' in p else "")
                 + f" (best epoch {mm['epoch']}, val IoU {mm['val']:.2f}, {mm['params']:,} params, CPU batch-1 {mm['ms']:.0f} ms)")
    L += ["", "IoU per horizon (0.5 ... 3.0 s):", ""]
    for k in ["persist_fusion", "cv_fusion", "oracle_fusion"] + [r for v in ("dense", "nolc", "full", "cam", "dense_cam") if v in var for r in var[v]["runs"][:1]]:
        L.append(f"* {k}: IoU " + " / ".join(f"{x:.1f}" for x in per[k]["iou_curve"]) + "; mIoU " + " / ".join(f"{x:.1f}" for x in per[k]["miou_curve"]))
    L += ["", "*Paper (abstract):* EvoGauss 33.54 % mean mIoU and 57.38 % mean IoU over 1/2/3 s on Occ3D-nuScenes (camera mask), 9.21 FPS on one RTX 4090.",
          "", "## Paired bootstrap (1,000 scene resamples, 95 % CI)", ""]
    for b in boot:
        v, lo, hi = b["val"]
        L.append(f"* {b['key']}: {b['a']} - {b['b']}: {v:+.2f} ({lo:+.2f}..{hi:+.2f})")
    open(ROOT / "results/RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
