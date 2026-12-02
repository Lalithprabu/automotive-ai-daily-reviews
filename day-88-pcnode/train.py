"""Data generation and training.

    python train.py --run data                                   # all splits for both worlds (~1 min)
    python train.py --run fit --world first --model pcnode --seed 0 [--n_train 48]

Training signal: ONLY the camera entry/exit timestamps and the 1 Hz probe GPS. The loss is the squared error
between the observed exit timestamps and the Neural ODE's differentiable exit times; the true trajectories are
never used for training or model selection (validation also uses only exit-time error).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pcnode.model import build, rollout
from pcnode.sim import DT, L_SEG, make_split

ROOT = Path(__file__).resolve().parent
SPLITS = dict(train=(1000, 48), val=(2000, 12), test=(3000, 64))


def data_path(world, split):
    return ROOT / "data" / f"{world}_{split}.npz"


WORLD_SEED = dict(first=0, second=50000, second_h=90000)


def make_data(worlds=("first", "second", "second_h")):
    for world in worlds:
        for split, (seed, n) in SPLITS.items():
            s = make_split(seed + WORLD_SEED[world], n, world)
            np.savez_compressed(data_path(world, split), **s)
            print(world, split, s["x"].shape, f"max exit {s['exit_true'].max():.1f} s", flush=True)


def load(world, split):
    return dict(np.load(data_path(world, split)))


def tensors(d, idx=None):
    sl = slice(None) if idx is None else idx
    return (torch.from_numpy(d["entry"][sl]).float(), torch.from_numpy(d["exit"][sl]).float(),
            torch.from_numpy(d["probe"][sl]).float())


def ckpt_path(world, model, seed, n_train):
    tag = "" if n_train == SPLITS["train"][1] else f"_n{n_train}"
    return ROOT / "results" / "ckpt" / f"{world}_{model}_s{seed}{tag}.pt"


def fit(world, model, seed, n_train, steps, lr):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = load(world, "train"), load(world, "val")
    idx = np.random.default_rng(seed).permutation(len(tr["entry"]))[:n_train]
    e_tr, x_tr, p_tr = tensors(tr, idx)
    e_va, x_va, p_va = tensors(va)
    V = build(model)
    opt = torch.optim.Adam([p for p in V.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state, log = 1e9, None, []
    t0 = time.time()
    for it in range(steps):
        _, ex, _ = rollout(V, e_tr, p_tr, DT, L_SEG, record=False)
        loss = torch.nn.functional.huber_loss(ex, x_tr, delta=2.0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(V.parameters(), 5.0)
        opt.step()
        sched.step()
        if it % 25 == 0 or it == steps - 1:
            with torch.no_grad():
                _, exv, _ = rollout(V, e_va, p_va, DT, L_SEG, record=False)
                val = float((exv - x_va).abs().mean())
            log.append(dict(it=it, loss=float(loss), val_exit_mae=val, sec=time.time() - t0))
            if val < best:
                best, best_state = val, {k: v.detach().clone() for k, v in V.state_dict().items()}
            print(f"{world} {model} s{seed} n{n_train} it {it} loss {float(loss):.3f} val exit MAE {val:.3f} s "
                  f"({time.time() - t0:.0f}s)", flush=True)
    torch.save(dict(state=best_state, model=model, world=world, seed=seed, n_train=n_train, val_exit_mae=best,
                    log=log), ckpt_path(world, model, seed, n_train))


def load_model(world, model, seed, n_train=None):
    n_train = n_train or SPLITS["train"][1]
    ck = torch.load(ckpt_path(world, model, seed, n_train), weights_only=False)
    V = build(model)
    V.load_state_dict(ck["state"])
    V.eval()
    return V


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="fit", choices=["data", "fit"])
    ap.add_argument("--world", default="first", help="first | second | second_h (| all for --run data)")
    ap.add_argument("--model", default="pcnode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_train", type=int, default=SPLITS["train"][1])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2e-2)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.run == "data":
        make_data() if a.world == "all" else make_data((a.world,))
    else:
        fit(a.world, a.model, a.seed, a.n_train, a.steps, a.lr)
