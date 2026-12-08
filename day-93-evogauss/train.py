"""Data generation + training for the toy EvoGauss.

    python train.py --run data                       # synthetic scenes -> data/{fusion,camera}_{train,val,test}.npz
    python train.py --variant full --seed 0          # EvoGauss-lite, camera-LiDAR init, local consistency on
    python train.py --variant nolc --seed 0          # same, local-consistency loss off (lambda_lc = 0)
    python train.py --variant cam  --seed 0          # camera-only Gaussian initialisation
    python train.py --variant dense --seed 0         # ConvGRU dense latent-transition world model (old way)
    python train.py --variant dense_cam --seed 0     # the old way with camera-only perception
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from evogauss.models import (ConvGRUWorld, EvoGaussLite, bce_from_log1m, chamfer, lc_pairs, local_consistency,
                             occ_from_log1m, render)
from evogauss.sim import G, NC, make_sample, make_scene

ROOT = Path(__file__).resolve().parent
SPLITS = dict(train=(4000, 10_000), val=(400, 20_000), test=(1000, 30_000))
POS_W = torch.tensor([3.0, 6.0, 1.0])
VARIANTS = dict(full=("evo", "fusion", 1.0), nolc=("evo", "fusion", 0.0), cam=("evo", "camera", 1.0),
                dense=("dense", "fusion", 0.0), dense_cam=("dense", "camera", 0.0))
KEYS = ("raster", "gpos", "gcls", "gopa", "goid", "gmask", "gvel", "gfut", "occ", "ego_hist", "ego_fut")


def T(x):
    return torch.from_numpy(np.ascontiguousarray(x))


# ------------------------------------------------------------------------------------------------- data
def _gen(seed):
    rng = np.random.default_rng(seed)
    sc = make_scene(rng)
    return make_sample(sc, 0.0, np.random.default_rng(seed + 7)), make_sample(sc, 0.0, np.random.default_rng(seed + 11), "camera")


def gen_data():
    (ROOT / "data").mkdir(exist_ok=True)
    for split, (n, base) in SPLITS.items():
        t0 = time.time()
        with Pool(2) as p:
            out = p.map(_gen, [base * 10 + i for i in range(n)], chunksize=20)
        for j, sensor in enumerate(("fusion", "camera")):
            arr = {k: np.stack([o[j][k] for o in out]) for k in KEYS}
            arr["occ"] = np.packbits(arr["occ"], axis=-1)
            np.savez_compressed(ROOT / f"data/{sensor}_{split}.npz", **arr)
        print(split, n, f"{time.time() - t0:.0f}s", flush=True)


def load_split(sensor, split):
    z = np.load(ROOT / f"data/{sensor}_{split}.npz")
    d = {k: z[k] for k in KEYS}
    d["occ"] = np.unpackbits(d["occ"], axis=-1)[..., :G]
    return d


def batch(d, idx):
    b = {k: T(d[k][idx]) for k in KEYS}
    b["raster"] = b["raster"].float() / 255.0
    b["occ"] = b["occ"].float()
    return b


# ------------------------------------------------------------------------------------------------- model
def build(kind):
    return EvoGaussLite() if kind == "evo" else ConvGRUWorld()


def run_model(model, kind, b):
    """Returns dict with occ probabilities (B, S, C, G, G) and ego (B, S, 2) [+ mu, alpha for evo]."""
    if kind == "evo":
        mu, al, ego = model(b["raster"], b["gpos"], b["gcls"], b["gopa"], b["gmask"], b["ego_hist"])
        B, S, N, _ = mu.shape
        occ = []
        for s in range(S):
            occ.append(occ_from_log1m(render(mu[:, s], al[:, s], b["gcls"], b["gmask"].float())))
        return dict(occ=torch.stack(occ, 1).view(B, S, NC, G, G), ego=ego, mu=mu, alpha=al)
    logits, ego = model(b["raster"], b["ego_hist"])
    return dict(occ=torch.sigmoid(logits), ego=ego)


def loss_fn(model, kind, b, lam_lc, lam_ch=1.0, lam_ego=0.2):
    tgt = b["occ"][:, 1:].flatten(3)                                                  # (B, S, C, G*G)
    if kind == "evo":
        mu, al, ego = model(b["raster"], b["gpos"], b["gcls"], b["gopa"], b["gmask"], b["ego_hist"])
        mask = b["gmask"]
        l_bce, l_ch = 0.0, 0.0
        for s in range(mu.shape[1]):
            l1m = render(mu[:, s], al[:, s], b["gcls"], mask.float())
            l_bce = l_bce + bce_from_log1m(l1m, tgt[:, s], POS_W)
            l_ch = l_ch + chamfer(mu[:, s], b["gcls"], mask, tgt[:, s])
        l_bce, l_ch = l_bce / mu.shape[1], l_ch / mu.shape[1]
        A, d0 = lc_pairs(b["gpos"], b["gcls"], b["gopa"], mask)
        l_lc = local_consistency(mu, A, d0)
    else:
        logits, ego = model(b["raster"], b["ego_hist"])
        w = POS_W.view(1, 1, NC, 1)
        l_bce = torch.nn.functional.binary_cross_entropy_with_logits(logits.flatten(3), tgt, pos_weight=w)
        l_ch, l_lc = torch.zeros(()), torch.zeros(())
    l_ego = (ego - b["ego_fut"]).abs().mean()
    total = l_bce + lam_ch * l_ch + lam_lc * l_lc + lam_ego * l_ego
    return total, {k: float(v.detach()) for k, v in dict(bce=l_bce, ch=l_ch, lc=l_lc, ego=l_ego).items()}


@torch.no_grad()
def val_iou(model, kind, d, bs=50):
    """Mean over 1 / 2 / 3 s of the binary (any class) occupancy IoU, accumulated over scenes."""
    model.eval()
    inter, union = np.zeros(6), np.zeros(6)
    for i in range(0, len(d["occ"]), bs):
        b = batch(d, np.arange(i, min(i + bs, len(d["occ"]))))
        o = run_model(model, kind, b)["occ"].amax(2) > 0.5                            # (B, S, G, G)
        g = b["occ"][:, 1:].amax(2) > 0.5
        inter += (o & g).sum((0, 2, 3)).numpy()
        union += (o | g).sum((0, 2, 3)).numpy()
    model.train()
    iou = 100 * inter / np.maximum(union, 1)
    return float(iou[[1, 3, 5]].mean())


def model_from_ckpt(name):
    ck = torch.load(ROOT / f"results/ckpt/{name}.pt", map_location="cpu", weights_only=False)
    m = build(ck["kind"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def train(variant, seed, epochs, bs, lr):
    kind, sensor, lam_lc = VARIANTS[variant]
    torch.manual_seed(seed), np.random.seed(seed)
    tr, va = load_split(sensor, "train"), load_split(sensor, "val")
    model = build(kind)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr["occ"]) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    name = f"{variant}_s{seed}"
    log = open(ROOT / f"results/logs/{name}.log", "w")
    print(f"{name}: {n_par:,} params, {steps} steps", file=log, flush=True)
    best, rng, t0 = -1.0, np.random.default_rng(seed), time.time()
    for ep in range(epochs):
        perm = rng.permutation(len(tr["occ"]))
        agg = {}
        for it in range(len(perm) // bs):
            b = batch(tr, perm[it * bs:(it + 1) * bs])
            loss, parts = loss_fn(model, kind, b, lam_lc)
            if not torch.isfinite(loss):
                print("non-finite loss, skipped", file=log, flush=True)
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v
            if it % 25 == 0:
                print(f"ep {ep} it {it} loss {float(loss):.4f} " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                      + f" {time.time() - t0:.0f}s", file=log, flush=True)
        v = val_iou(model, kind, va)
        print(f"== ep {ep} val mean IoU(1/2/3 s) {v:.2f}  " + " ".join(f"{k} {a / (it + 1):.4f}" for k, a in agg.items())
              + f"  {time.time() - t0:.0f}s", file=log, flush=True)
        if v > best:
            best = v
            torch.save(dict(state=model.state_dict(), kind=kind, sensor=sensor, lam_lc=lam_lc, variant=variant,
                            seed=seed, epoch=ep, val=v, params=n_par), ROOT / f"results/ckpt/{name}.pt")
    print(f"done best val {best:.2f} in {time.time() - t0:.0f}s", file=log, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="train", choices=["data", "train"])
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.run == "data":
        gen_data()
    else:
        train(a.variant, a.seed, a.epochs, a.bs, a.lr)
