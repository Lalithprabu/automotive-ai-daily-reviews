"""Cascade training, as in the paper: stage 1 = BEV projector, stage 2 = GRU forecaster on the projector's output.

    python train.py --run data
    python train.py --run proj --loss overlap --views both --seed 0      # stage 1 (also l2 / l1, views A)
    python train.py --run fc --hist proj --seed 0                        # stage 2, cascade (frozen projector)
    python train.py --run fc --hist gt --seed 0                          # stage 2 trained on perfect BEV histories
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from octr.model import BEVProjector, GRUForecaster, point_loss
from octr.sim import T_FUT, T_OBS, make_split, windows

ROOT = Path(__file__).resolve().parent
DATA, CKPT = ROOT / "data", ROOT / "results/ckpt"
SPLITS = dict(train=[(1, 600.0), (2, 600.0), (3, 600.0)], val=[(11, 300.0)], test=[(21, 600.0)])


def load(split):
    return [dict(np.load(DATA / f"{split}_{s}.npz")) for s, _ in SPLITS[split]]


def frame_samples(Ds):
    """All (agent, frame) observations -> tokens (M, 2, TOK), detected class (M,), GT centre (M, 2), mismatch (M,)."""
    tok, cls, gt, mm = [], [], [], []
    for D in Ds:
        i, t = np.where(D["obs"])
        tok.append(D["tok"][i, t]), cls.append(D["dcls"][i, t]), gt.append(D["X"][i, t, :2]), mm.append(D["mism"][i, t])
    return [torch.from_numpy(np.concatenate(x)) for x in (tok, cls, gt, mm)]


def view_mask(views, n):
    m = torch.ones(n, 2, dtype=torch.bool)
    if views == "A":
        m[:, 1] = False
    return m


@torch.no_grad()
def project_split(D, net, views="both", bs=8192):
    """Run the projector on every observed agent-frame of one split -> P (N, n, 2) (NaN where unobserved)."""
    i, t = np.where(D["obs"])
    tok, cls = torch.from_numpy(D["tok"][i, t]), torch.from_numpy(D["dcls"][i, t])
    out = []
    for k in range(0, len(tok), bs):
        out.append(net(tok[k:k + bs], cls[k:k + bs], view_mask(views, len(tok[k:k + bs]))))
    P = np.full(D["obs"].shape + (2,), np.nan, np.float32)
    P[i, t] = torch.cat(out).numpy()
    return P


def window_tensors(D, P, stride):
    """(history from P, class, GT history, GT future) for every forecasting window of one split."""
    W = windows(D, stride)
    ii, tt = W[:, 0:1], W[:, 1:2] + np.arange(T_OBS + T_FUT)[None]
    hist = P[ii, tt[:, :T_OBS]]
    gt = D["X"][ii, tt, :2]
    cls = D["cls"][W[:, 0]]
    return W, hist, cls, gt[:, :T_OBS], gt[:, T_OBS:]


def cosine(opt, step, total, lr, warm=200):
    for g in opt.param_groups:
        g["lr"] = lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / total))


def train_proj(a):
    torch.manual_seed(a.seed)
    tok, cls, gt, _ = frame_samples(load("train"))
    vt, vc, vg, _ = frame_samples(load("val"))
    net = BEVProjector()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(a.seed)
    log, t0 = [], time.time()
    for step in range(a.steps):
        idx = torch.randint(0, len(tok), (a.bs,), generator=g)
        cosine(opt, step, a.steps, a.lr)
        loss = point_loss(net(tok[idx], cls[idx], view_mask(a.views, a.bs)), gt[idx], a.loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            with torch.no_grad():
                e = (net(vt, vc, view_mask(a.views, len(vt))) - vg).norm(dim=-1)
            log.append(dict(step=step, loss=loss.item(), val_mean=float(e.mean()), val_median=float(e.median())))
            print(log[-1], f"{time.time() - t0:.0f}s", flush=True)
    name = f"proj_{a.loss}_{a.views}_s{a.seed}"
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), CKPT / f"{name}.pt")
    json.dump(log, open(ROOT / f"results/logs/{name}.json", "w"), indent=1)


def load_proj(loss="overlap", views="both", seed=0):
    net = BEVProjector()
    net.load_state_dict(torch.load(CKPT / f"proj_{loss}_{views}_s{seed}.pt"))
    return net.eval()


def train_fc(a):
    torch.manual_seed(a.seed)
    tr, va = load("train"), load("val")
    proj = load_proj(seed=a.seed) if a.hist == "proj" else None

    def build(Ds, stride):
        H, C, F = [], [], []
        for D in Ds:
            P = project_split(D, proj) if proj is not None else D["X"][..., :2]
            _, h, c, _, f = window_tensors(D, P, stride)
            H.append(h), C.append(c), F.append(f)
        return [torch.from_numpy(np.concatenate(x)) for x in (H, C, F)]
    H, C, Fu = build(tr, 2)
    vH, vC, vF = build(va, 4)
    print("train windows", len(H), "val", len(vH), flush=True)
    net = GRUForecaster()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(a.seed)
    log, t0 = [], time.time()
    for step in range(a.steps):
        idx = torch.randint(0, len(H), (a.bs,), generator=g)
        cosine(opt, step, a.steps, a.lr)
        pred = net(H[idx], C[idx])
        loss = (pred - Fu[idx]).norm(dim=-1).mean()          # ADE loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            with torch.no_grad():
                e = (net(vH, vC) - vF).norm(dim=-1)
            log.append(dict(step=step, loss=loss.item(), val_ade=float(e.mean()), val_fde=float(e[:, -1].mean())))
            print(log[-1], f"{time.time() - t0:.0f}s", flush=True)
    name = f"fc_{a.hist}_s{a.seed}"
    torch.save(net.state_dict(), CKPT / f"{name}.pt")
    json.dump(log, open(ROOT / f"results/logs/{name}.json", "w"), indent=1)


def load_fc(hist="proj", seed=0):
    net = GRUForecaster()
    net.load_state_dict(torch.load(CKPT / f"fc_{hist}_s{seed}.pt"))
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["data", "proj", "fc"])
    ap.add_argument("--loss", default="overlap", choices=["overlap", "l2", "l1"])
    ap.add_argument("--views", default="both", choices=["both", "A"])
    ap.add_argument("--hist", default="proj", choices=["proj", "gt"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    (ROOT / "results/logs").mkdir(parents=True, exist_ok=True)
    if a.run == "data":
        DATA.mkdir(exist_ok=True)
        for split, items in SPLITS.items():
            for s, dur in items:
                D = make_split(s, dur)
                np.savez_compressed(DATA / f"{split}_{s}.npz", **D)
                print(split, s, "agents", len(D["X"]), "obs", int(D["obs"].sum()), "dup", int(D["dup"]), "mismatch",
                      round(float(D["mism"][D["obs"]].mean()), 4), "windows", len(windows(D)), flush=True)
    elif a.run == "proj":
        train_proj(a)
    else:
        train_fc(a)


if __name__ == "__main__":
    main()
