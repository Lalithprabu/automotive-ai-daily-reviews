"""Data generation and training.

    python train.py --run data                         # simulate the intersection, cut windows -> data/*.npz
    python train.py --run gmm --K 8 --seed 0 [--n 1000] # EM fit of the behaviour-mode GMM
    python train.py --run cfm --seed 0 [--n 1000]       # conditional flow matching (baseline + STL probabilities)
    python train.py --run mtp --seed 0 [--n 1000]       # deep multi-modal regressor baseline (WTA, K = 6)
--n limits the number of training windows (data-efficiency runs); the subset is drawn with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from pc.model import CFMNet, DeepMTP, F_DIM, H_DIM, fit_gmm
from pc.sim import features, simulate, windows

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CK = ROOT / "results/ckpt"
SPLITS = dict(train=([100, 101, 102], 1800.0), val=([200], 900.0), test=([300], 1800.0))


def make_data():
    DATA.mkdir(exist_ok=True)
    for name, (seeds, dur) in SPLITS.items():
        parts = []
        for s in seeds:
            veh, _ = simulate(s, duration=dur)
            parts.append(windows(veh, np.random.default_rng(s + 7)))
        d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez_compressed(DATA / f"{name}.npz", **d)
        print(name, {k: v.shape for k, v in d.items()}, "runner share", d["meta"][:, 0].mean().round(3))


def load(name, n=None, seed=1234):
    d = dict(np.load(DATA / f"{name}.npz"))
    if n is not None and n < len(d["hist"]):
        idx = np.random.default_rng(seed).choice(len(d["hist"]), n, replace=False)
        d = {k: v[idx] for k, v in d.items()}
    d["h"] = features(d["hist"], d["cond"])
    d["f"] = d["fut"] - d["hist"][:, -1:, :]                    # displacements from the (noisy) current point
    return d


def tag(kind, seed, n=None, K=None):
    s = kind + (f"_K{K}" if K else "") + f"_s{seed}"
    return s + (f"_n{n}" if n else "")


def scaler(d):
    z = np.concatenate([d["h"], d["f"].reshape(len(d["f"]), -1)], 1)
    return torch.tensor(z.mean(0), dtype=torch.float32), torch.tensor(z.std(0) + 1e-6, dtype=torch.float32)


def run_gmm(K, seed, n):
    d = load("train", n)
    t0 = time.time()
    gmm, g = fit_gmm(d["h"], d["f"], K, seed=seed, reg=1e-2 if n and n < 5000 else 1e-3)
    torch.save(gmm.state_dict() | {"K": K}, CK / f"{tag('gmm', seed, n, K)}.pt")
    print(tag("gmm", seed, n, K), f"converged={g.converged_} iters={g.n_iter_} {time.time() - t0:.0f}s")


def train_net(kind, seed, n, steps, bs=256, lr=1e-3):
    torch.manual_seed(seed)
    d = load("train", n)
    mu, sd = scaler(d)
    hs = (torch.from_numpy(d["h"]) - mu[:H_DIM]) / sd[:H_DIM]
    f = torch.from_numpy(d["f"].reshape(len(d["f"]), -1))
    fs = (f - mu[H_DIM:]) / sd[H_DIM:]
    net = CFMNet() if kind == "cfm" else DeepMTP()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    log, t0 = [], time.time()
    g = torch.Generator().manual_seed(seed)
    for it in range(steps):
        idx = torch.randint(0, len(hs), (bs,), generator=g)
        if kind == "cfm":
            loss = net.loss(fs[idx], hs[idx])
        else:
            tr, lg = net(hs[idx])                                          # (B, K, F) standardised
            trm = (tr * sd[H_DIM:] + mu[H_DIM:]).view(bs, net.K, -1, 2)
            err = (trm - f[idx].view(bs, 1, -1, 2)).norm(dim=-1).mean(-1)  # (B, K) ADE per mode, metres
            best = err.argmin(1)
            loss = err.gather(1, best[:, None]).mean() + torch.nn.functional.cross_entropy(lg, best)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == steps - 1:
            log.append((it, float(loss)))
            print(kind, seed, n, it, f"{float(loss):.4f}", f"{time.time() - t0:.0f}s", flush=True)
    t = tag(kind, seed, n)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd), CK / f"{t}.pt")
    json.dump(log, open(ROOT / f"results/logs/{t}.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["data", "gmm", "cfm", "mtp"])
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    CK.mkdir(parents=True, exist_ok=True)
    (ROOT / "results/logs").mkdir(parents=True, exist_ok=True)
    if a.run == "data":
        make_data()
    elif a.run == "gmm":
        run_gmm(a.K, a.seed, a.n)
    else:
        train_net(a.run, a.seed, a.n, a.steps if not a.n else min(a.steps, 4000))


if __name__ == "__main__":
    main()
