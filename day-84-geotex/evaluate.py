"""Evaluate every trained model and the persistence baselines on the held-out sequences.

    python evaluate.py            -> results/summary.json, results/RESULTS.md, results/counts.npz

Metric (Occ3D-style): per horizon, IoU of occupied-vs-empty (geometry) and mIoU over the 9 semantic classes,
computed from counts summed over all test windows.  "avg" = mean over the 6 future frames (0.5-3.0 s).
95% CIs: paired bootstrap over test windows (1,000 resamples), recomputing the ratio-of-sums each time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from gt.model import ChannelAE, GeoTexAE, n_params
from gt.scene import CLASSES, N_CLS, T_FUT, T_OBS, X
from train import CFG, CK, FC_WIDTH, load_data, load_fc

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
AE = {"chan": ChannelAE, "geo": GeoTexAE}
LABEL = {
    "persist": "persistence (copy last frame)",
    "warp": "ego-warp persistence (+ ground extension)",
    "chan_ar": "height-channelized AE + plain AR (baseline)",
    "geo_ar": "GeoTex AE + plain AR",
    "geo_mem": "GeoTex AE + relational memory",
    "geo_res": "GeoTex AE + target-referenced residuals",
    "geo_full": "GeoTex AE + memory + residuals",
    "geo_full_da": "GeoTex full + decoder-only adaptation (class-weighted CE)",
    "geo_full_dauw": "GeoTex full + decoder-only adaptation (plain CE)",
    "chan_ar_da": "baseline + decoder-only adaptation (class-weighted CE)",
}
MODELS = {k: (k.split("_")[0], k.split("_")[1], {"": "", "da": "w", "dauw": "uw"}[(k.split("_") + [""])[2]])
          for k in ("chan_ar", "geo_ar", "geo_mem", "geo_res", "geo_full", "geo_full_da", "geo_full_dauw", "chan_ar_da")}


def ae_ckpt(ae, cfg, da, seed):
    if not da:
        return CK / f"ae_{ae}.pt"
    return CK / f"ae_{ae}_adapt_{cfg}_s{seed}{'_uw' if da == 'uw' else ''}.pt"


def counts(pred, gt):
    """pred, gt (N, Z, X, Y) int -> (N, C, 3) per-window counts [tp, fp, fn]; row 0 = geometry."""
    N = pred.shape[0]
    out = np.zeros((N, N_CLS, 3), np.int64)
    po, go = pred > 0, gt > 0
    ax = (1, 2, 3)
    out[:, 0] = np.stack([(po & go).sum(ax), (po & ~go).sum(ax), (~po & go).sum(ax)], 1)
    for c in range(1, N_CLS):
        p, g = pred == c, gt == c
        out[:, c] = np.stack([(p & g).sum(ax), (p & ~g).sum(ax), (~p & g).sum(ax)], 1)
    return out


def scores(cnt):
    """cnt (..., H, C, 3) summed over windows -> dict with per-horizon iou / miou and averages."""
    tp, den = cnt[..., 0], cnt.sum(-1)
    iou = tp / np.maximum(den, 1)                                     # (H, C)
    present = den[..., 1:] > 0
    miou = (iou[..., 1:] * present).sum(-1) / np.maximum(present.sum(-1), 1)
    return dict(iou_h=iou[..., 0].tolist(), miou_h=miou.tolist(), iou=float(iou[..., 0].mean()),
                miou=float(miou.mean()), cls=iou[..., 1:].mean(0).tolist(),
                dyn=float(iou[..., 6:9].mean()))


def ego_warp(occ, ex, t):
    """Shift frame t into the frames t+1..t+T_FUT by the (integer) grid shift, extend the ground layer."""
    last = occ[:, t]
    outs = []
    for k in range(1, T_FUT + 1):
        out = np.zeros_like(last)
        for i in range(len(last)):
            s = int(round(ex[i, t + k]) - round(ex[i, t]))
            if s > 0:
                out[i, :, :X - s] = last[i, :, s:]
                out[i, 0, X - s:] = last[i, 0, -1][None]
            elif s == 0:
                out[i] = last[i]
            else:
                out[i, :, -s:] = last[i, :, :X + s]
        outs.append(out)
    return np.stack(outs, 1)


@torch.no_grad()
def predict(name, occ, dx, seed, bs=50):
    ae, cfg, da = MODELS[name]
    m = AE[ae]()
    ck = ae_ckpt(ae, cfg, da, seed)
    m.load_state_dict(torch.load(ck, map_location="cpu"))
    m.eval()
    f = load_fc(ae, cfg, seed)
    out = []
    for i in range(0, len(occ), bs):
        o = torch.from_numpy(occ[i:i + bs, :T_OBS].astype(np.int64))
        B = o.shape[0]
        lat = m.encode(o.flatten(0, 1)).view(B, T_OBS, *m.encode(o[:1, 0]).shape[1:])
        d = torch.from_numpy(dx[i:i + bs]).clone()
        d[:, 0] = 0.0
        z = f(lat, d)
        out.append(m.decode(z.flatten(0, 1)).argmax(1).view(B, T_FUT, *o.shape[2:]).numpy().astype(np.uint8))
    return np.concatenate(out), n_params(m) + n_params(f)


@torch.no_grad()
def recon(ae, occ, bs=100):
    m = AE[ae]()
    m.load_state_dict(torch.load(CK / f"ae_{ae}.pt", map_location="cpu"))
    m.eval()
    fut = occ[:, T_OBS:]
    flat = torch.from_numpy(fut.reshape(-1, *fut.shape[2:]).astype(np.int64))
    out = torch.cat([m.decode(m.encode(flat[i:i + bs])).argmax(1) for i in range(0, len(flat), bs)])
    return out.view(fut.shape).numpy()


def per_window(pred, gt):
    return np.stack([counts(pred[:, k], gt[:, k]) for k in range(T_FUT)], 1)    # (N, H, C, 3)


def boot(ca, cb, key, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    N = ca.shape[0]
    a0, b0 = scores(ca.sum(0))[key], scores(cb.sum(0))[key]
    ds = []
    for _ in range(n):
        ix = rng.integers(0, N, N)
        ds.append(scores(cb[ix].sum(0))[key] - scores(ca[ix].sum(0))[key])
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return dict(a=a0, b=b0, diff=b0 - a0, rel=(b0 - a0) / max(a0, 1e-9), lo=float(lo), hi=float(hi))


def main():
    torch.set_num_threads(2)
    occ_t, dx_t = load_data("test")
    occ, dx = occ_t.numpy().astype(np.uint8), dx_t.numpy()
    ex = np.load(ROOT / "data/test.npz")["ex"]
    gt = occ[:, T_OBS:]
    C, P = {}, {}
    C["persist"] = per_window(np.repeat(occ[:, T_OBS - 1:T_OBS], T_FUT, 1), gt)
    C["warp"] = per_window(ego_warp(occ, ex, T_OBS - 1), gt)
    for ae in ("chan", "geo"):
        C[f"recon_{ae}"] = per_window(recon(ae, occ), gt)
    seeds = sorted({int(p.stem.split("_s")[-1]) for p in CK.glob("fc_*_s*.pt")})
    per_seed, SEEDC = {}, {}
    for name in MODELS:
        acc = []
        for s in seeds:
            ae, cfg, da = MODELS[name]
            need = ae_ckpt(ae, cfg, da, s)
            if not need.exists() or not (CK / f"fc_{ae}_{cfg}_s{s}.pt").exists():
                continue
            pr, npar = predict(name, occ, dx, s)
            c = per_window(pr, gt)
            acc.append(c)
            SEEDC[(name, s)] = c
            P[name] = npar
            per_seed.setdefault(name, []).append(dict(seed=s, **{k: v for k, v in scores(c.sum(0)).items()
                                                                   if k in ("miou", "iou", "dyn")}))
            print(name, s, per_seed[name][-1], flush=True)
        if acc:
            C[name] = np.mean(acc, 0)                       # seed-averaged per-window counts
    S = {k: scores(v.sum(0)) for k, v in C.items()}
    comps = [("warp", "geo_full"), ("chan_ar", "geo_full_da"), ("chan_ar", "geo_full"), ("chan_ar", "geo_ar"), ("geo_ar", "geo_mem"),
             ("geo_res", "geo_full"), ("geo_ar", "geo_res"), ("geo_mem", "geo_full"), ("geo_full", "geo_full_da"),
             ("geo_full", "geo_full_dauw"), ("chan_ar", "geo_full_dauw"),
             ("chan_ar", "chan_ar_da"), ("warp", "geo_full_da"), ("warp", "chan_ar")]
    B = {}
    for a, b in comps:
        if a in C and b in C:
            # pair over the seeds both sides have (persistence baselines have no seed)
            sa = {s for (n, s) in SEEDC if n == a} if a in MODELS else None
            sb = {s for (n, s) in SEEDC if n == b} if b in MODELS else None
            common = sorted(sa & sb) if sa is not None and sb is not None else None
            ca = C[a] if common is None else np.mean([SEEDC[(a, s)] for s in common], 0)
            cb = C[b] if common is None else np.mean([SEEDC[(b, s)] for s in common], 0)
            for key in ("miou", "iou", "dyn"):
                B[f"{b} vs {a}: {key}"] = dict(boot(ca, cb, key), seeds=common)
    # horizon growth of the headline gain
    hg = {}
    for m in ("geo_full", "geo_full_da", "geo_full_dauw"):
        if "chan_ar" in S and m in S:
            for key in ("miou_h", "iou_h"):
                a, b = np.array(S["chan_ar"][key]), np.array(S[m][key])
                hg[f"{m} {key}"] = ((b - a) / np.maximum(a, 1e-9)).tolist()
    np.savez_compressed(RES / "counts.npz", **{k: v for k, v in C.items()})
    summary = dict(n_windows=int(len(occ)), seeds=seeds, scores=S, params=P, boot=B, horizon_rel_gain=hg,
                   per_seed=per_seed, labels=LABEL, classes=CLASSES[1:])
    json.dump(summary, open(RES / "summary.json", "w"), indent=1)
    write_md(summary)


def write_md(s):
    S, L = s["scores"], s["labels"]
    lines = [f"# Results (synthetic; {s['n_windows']} held-out sequences, 3 observed + 6 future frames, dt 0.5 s; "
             f"seeds {s['seeds']})", "",
             "Each model row is averaged over the seeds it was trained with (see 'Per seed').", "",
             "| Model | params | avg mIoU | avg IoU | dynamic mIoU | mIoU @0.5 s | mIoU @3.0 s | IoU @3.0 s |",
             "|---|---|---|---|---|---|---|---|"]
    order = ["persist", "warp", "chan_ar", "chan_ar_da", "geo_ar", "geo_mem", "geo_res", "geo_full", "geo_full_da",
             "geo_full_dauw"]
    for k in order + ["recon_chan", "recon_geo"]:
        if k not in S:
            continue
        r = S[k]
        lab = L.get(k, {"recon_chan": "ceiling: channelized AE reconstruction of the TRUE future",
                        "recon_geo": "ceiling: GeoTex AE reconstruction of the TRUE future"}.get(k, k))
        p = f"{s['params'][k]:,}" if k in s["params"] else "-"
        lines.append(f"| {lab} | {p} | {r['miou']:.4f} | {r['iou']:.4f} | {r['dyn']:.4f} | {r['miou_h'][0]:.4f} | "
                     f"{r['miou_h'][-1]:.4f} | {r['iou_h'][-1]:.4f} |")
    lines += ["", "dynamic mIoU = mean IoU of car, truck, pedestrian.", "",
              "## Paired differences, 95% CI by window bootstrap", "| Comparison | A | B | diff | relative | CI |",
              "|---|---|---|---|---|---|"]
    for k, v in s["boot"].items():
        lines.append(f"| {k} (seeds {v['seeds'] if v['seeds'] is not None else '-'}) | {v['a']:.4f} | {v['b']:.4f} | "
                     f"{v['diff']:+.4f} | {v['rel'] * 100:+.1f}% | {v['lo']:+.4f} .. {v['hi']:+.4f} |")
    if s["horizon_rel_gain"]:
        lines += ["", "## Relative gain over the baseline (chan_ar) per horizon (0.5 ... 3.0 s)"]
        for k, v in s["horizon_rel_gain"].items():
            lines.append(f"* {k}: " + ", ".join(f"{x * 100:+.1f}%" for x in v))
    lines += ["", "## Per-class IoU (avg over horizons)", "| Model | " + " | ".join(s["classes"]) + " |",
              "|---|" + "---|" * len(s["classes"])]
    for k in order:
        if k in S:
            lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in S[k]["cls"]) + " |")
    lines += ["", "## Per seed", "| run | seed | mIoU | IoU | dynamic |", "|---|---|---|---|---|"]
    for k, v in s["per_seed"].items():
        for r in v:
            lines.append(f"| {k} | {r['seed']} | {r['miou']:.4f} | {r['iou']:.4f} | {r['dyn']:.4f} |")
    open(RES / "RESULTS.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
