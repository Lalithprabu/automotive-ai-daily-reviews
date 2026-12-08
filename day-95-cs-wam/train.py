"""Data generation and training of the toy latent world-action model (in-distribution data only).

    python train.py --run data                 # ID train / val / cal windows + ID / OOD test streams
    python train.py --run model --seed 0       # train one WorldActionModel, fit sigma_k and calibration scores
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from cswam.models import WorldActionModel, scores
from cswam.world import rollout_dataset

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CK = ROOT / "results/ckpt"
T_EP = 150


def make_data():
    DATA.mkdir(exist_ok=True)
    t0 = time.time()
    spec = dict(train=(1500, False, 1, 3), val=(200, False, 2, 3), cal=(300, False, 3, 3),
                test_id=(120, False, 4, 1), test_ood=(120, True, 5, 1))
    for name, (n, ood, seed, stride) in spec.items():
        d = rollout_dataset(n, T_EP, ood, seed=1000 + seed, stride=stride)
        np.savez_compressed(DATA / f"{name}.npz", **d)
        print(f"{name:9s} {len(d['gap']):7d} windows  ({time.time() - t0:.1f} s)")


def load(name):
    z = np.load(DATA / f"{name}.npz")
    return {k: z[k] for k in z.files}


@torch.no_grad()
def predict(net, d, bs=4096):
    out = []
    for i in range(0, len(d["gap"]), bs):
        out.append(net(torch.from_numpy(d["obs"][i:i + bs]), torch.from_numpy(d["act"][i:i + bs])).numpy())
    return np.concatenate(out)


def train_model(seed, epochs=14, bs=256, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, ca = load("train"), load("val"), load("cal")
    net = WorldActionModel()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr["gap"])
    steps = epochs * (n // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    O, A, G = (torch.from_numpy(tr[k]) for k in ("obs", "act", "gap"))
    best, log = 1e9, []
    for ep in range(epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(n // bs):
            j = perm[i * bs:(i + 1) * bs]
            loss = net.loss(O[j], A[j], G[j])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item()
        net.eval()
        pv = predict(net, va)
        mae = float(np.abs(pv - va["gap"]).mean())
        log.append(dict(epoch=ep, train=tot / (n // bs), val_mae=mae, sec=time.time() - t0))
        print(json.dumps(log[-1]))
        if mae < best:
            best = mae
            torch.save(net.state_dict(), CK / f"wam_s{seed}.pt")
    net.load_state_dict(torch.load(CK / f"wam_s{seed}.pt"))
    pv = predict(net, va)
    sigma = np.abs(pv - va["gap"]).mean(0) + 0.05                                   # (K,) per-step scale
    pc = predict(net, ca)
    cal = scores(pc, ca["gap"], sigma)
    np.savez(CK / f"wam_s{seed}_conformal.npz", sigma=sigma, cal_scores=cal)
    json.dump(dict(log=log, best_val_mae=best, mae_by_step=np.abs(pv - va["gap"]).mean(0).tolist()),
              open(ROOT / f"results/logs/train_s{seed}.json", "w"), indent=1)
    print("best val MAE", best, "sigma_k", np.round(sigma, 2))


def load_model(seed):
    net = WorldActionModel()
    net.load_state_dict(torch.load(CK / f"wam_s{seed}.pt"))
    net.eval()
    c = np.load(CK / f"wam_s{seed}_conformal.npz")
    return net, c["sigma"], c["cal_scores"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["data", "model"], default="model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=14)
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.run == "data":
        make_data()
    else:
        train_model(a.seed, a.epochs)
