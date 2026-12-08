"""Data generation and training.

    python train.py --run data                      # train 30k / val 3k / test 4k synthetic snapshots (~1 min)
    python train.py --model vla  --seed 0           # autoregressive "VLA-lite" planner
    python train.py --model diff --seed 0           # truncated-diffusion planner

Both planners are trained ONCE for all sensor configurations: each training sample uses a random config
(front + any subset of tele / left / right), and the config flags are part of the ego token. So the same weights run
with the front camera only or with the extra cameras switched on, as in the paper's acquisition loop.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lookorwait.models import TruncDiffLite, VLALite
from lookorwait.world import build_dataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SPLITS = dict(train=(30000, 1), val=(3000, 2), test=(4000, 3))


def make_data():
    DATA.mkdir(exist_ok=True)
    for name, (n, seed) in SPLITS.items():
        t = time.time()
        D = build_dataset(n, seed)
        np.savez_compressed(DATA / f"{name}.npz", **D)
        print(name, n, f"{time.time() - t:.0f}s", flush=True)
    G = np.load(DATA / "train.npz")["gt"].reshape(-1, 12)
    np.save(DATA / "anchors.npy", kmeans(G, 20, seed=0).reshape(20, 6, 2))


def kmeans(X, k, seed=0, iters=60):
    rng = np.random.default_rng(seed)
    w = X / np.array([2.0, 20.0] * 6)                                        # same normalisation as the planner
    C = w[rng.choice(len(w), k, replace=False)]
    for _ in range(iters):
        lab = ((w[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                C[j] = w[lab == j].mean(0)
    return C * np.array([2.0, 20.0] * 6)


def load(name):
    z = np.load(DATA / f"{name}.npz")
    return {k: torch.from_numpy(z[k]) for k in z.files}


def pick(D, idx, cfg):
    """Gather (tok, msk, ego) for scenes idx under per-sample configs cfg (both LongTensors)."""
    return D["tok"][idx, cfg], D["msk"][idx, cfg], D["ego"][idx, cfg]


def build(model, seed=0):
    torch.manual_seed(seed)
    if model == "vla":
        return VLALite()
    return TruncDiffLite(torch.from_numpy(np.load(DATA / "anchors.npy")))


def load_model(run):
    ck = torch.load(ROOT / f"results/ckpt/{run}.pt", map_location="cpu", weights_only=False)
    m = build(ck["model"])
    m.load_state_dict(ck["state"])
    return m.eval()


def train(model, seed, epochs, bs=256, lr=1e-3):
    torch.set_num_threads(1)
    tr, va = load("train"), load("val")
    net = build(model, seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["gt"])
    steps = epochs * (n // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    vcfg = torch.randint(0, 8, (len(va["gt"]),), generator=torch.Generator().manual_seed(123))
    run = f"{model}_s{seed}"
    log, best = [], 1e9
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(n, generator=g)
        for b in range(n // bs):
            idx = perm[b * bs:(b + 1) * bs]
            cfg = torch.randint(0, 8, (bs,), generator=g)
            loss = net.loss(*pick(tr, idx, cfg), tr["gt"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item()
        net.eval()
        with torch.no_grad():
            torch.manual_seed(0)
            vl = np.mean([net.loss(*pick(va, torch.arange(i, min(i + 500, 3000)), vcfg[i:i + 500]),
                                   va["gt"][i:i + 500]).item() for i in range(0, 3000, 500)])
        log.append(dict(epoch=ep, train=tot / (n // bs), val=float(vl), sec=time.time() - t0))
        print(run, log[-1], flush=True)
        if vl < best:
            best = vl
            torch.save(dict(model=model, seed=seed, state=net.state_dict(), epoch=ep, val=float(vl)),
                       ROOT / f"results/ckpt/{run}.pt")
    json.dump(log, open(ROOT / f"results/logs/{run}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="train")
    ap.add_argument("--model", default="vla")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    if a.run == "data":
        make_data()
    else:
        train(a.model, a.seed, a.epochs)
