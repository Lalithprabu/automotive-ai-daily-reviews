"""Data generation and detector training.

    python train.py --run data
    python train.py --run model --family S --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scenecp.models import BoxRefiner, axis_excess, decode, losses
from scenecp.world import make_split

ROOT = Path(__file__).resolve().parent
SPLITS = {"train": (4000, 1), "val": (500, 2), "cal": (1500, 3), "test": (2000, 4)}
FAMILIES = {"S": dict(width=32, depth=1), "L": dict(width=96, depth=3)}
EPOCHS, BS, LR = 30, 512, 2e-3


def load(split):
    d = np.load(ROOT / f"data/{split}.npz")
    return {k: d[k] for k in d.files}


def to_t(d, idx=None):
    keys = ("pts", "mask", "glob", "prop", "gt")
    return {k: torch.from_numpy(d[k] if idx is None else d[k][idx]) for k in keys}


def load_model(family, seed):
    m = BoxRefiner(**FAMILIES[family])
    m.load_state_dict(torch.load(ROOT / f"results/ckpt/{family}_seed{seed}.pt", weights_only=True))
    return m.eval()


@torch.no_grad()
def predict(model, d, bs=8192):
    """-> pred boxes (N, 5), sigma (N, 2), axis excess (N, 2) as numpy."""
    P, S, E = [], [], []
    n = len(d["cls"])
    for i in range(0, n, bs):
        b = to_t(d, slice(i, i + bs))
        res, sig = model(b["pts"], b["mask"], b["glob"])
        pred = decode(b["prop"], res)
        P.append(pred)
        S.append(sig)
        E.append(axis_excess(pred, b["gt"]))
    return torch.cat(P).numpy(), torch.cat(S).numpy(), torch.cat(E).numpy()


def run_data():
    (ROOT / "data").mkdir(exist_ok=True)
    for name, (n, seed) in SPLITS.items():
        t = time.time()
        d = make_split(n, 1000 + seed)
        np.savez_compressed(ROOT / f"data/{name}.npz", **d)
        print(f"{name}: {n} scenes, {len(d['cls'])} objects, {time.time() - t:.1f}s", flush=True)


def run_model(family, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = load("train"), load("val")
    model = BoxRefiner(**FAMILIES[family])
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    n = len(tr["cls"])
    steps = EPOCHS * (n // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    T = to_t(tr)
    log = []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        lb = ls = 0.0
        for i in range(n // BS):
            idx = perm[i * BS:(i + 1) * BS]
            batch = {k: v[idx] for k, v in T.items()}
            l_box, l_sig = losses(model, batch)
            opt.zero_grad()
            (l_box + l_sig).backward()
            opt.step()
            sched.step()
            lb += l_box.item()
            ls += l_sig.item()
        model.eval()
        _, sig, e = predict(model, va)
        cov = float(((e <= sig).all(1)).mean())
        row = dict(epoch=ep, l_box=lb / (n // BS), l_sig=ls / (n // BS), val_mean_excess_long=float(e[:, 0].mean()),
                   val_mean_excess_lat=float(e[:, 1].mean()), val_inside_sigma=cov, t=time.time() - t0)
        log.append(row)
        print(json.dumps(row), flush=True)
    torch.save(model.state_dict(), ROOT / f"results/ckpt/{family}_seed{seed}.pt")
    json.dump(dict(family=family, seed=seed, params=n_par, log=log), open(ROOT / f"results/logs/train_{family}_seed{seed}.json", "w"), indent=1)
    print(f"done {family} seed {seed}: {n_par} params, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="data")
    ap.add_argument("--family", default="S")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.run == "data":
        run_data()
    else:
        run_model(a.family, a.seed)
