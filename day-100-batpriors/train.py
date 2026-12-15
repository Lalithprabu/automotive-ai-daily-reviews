"""Data generation and training.

    python train.py --run data                         # synthetic scenes -> data/*.npz (2 processes)
    python train.py --run model --variant bat_full --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from batpriors.models import build_model, kmeans_anchors, loss_fn, n_params, nearest_anchor
from batpriors.scenes import generate

ROOT = Path(__file__).resolve().parent
SPLITS = {"train": (24000, 1000), "val": (2000, 2000), "test": (4000, 3000)}   # n scenes, seed
EPOCHS, BATCH, LR = 5, 64, 1e-3


def _gen(args):
    n, seed = args
    return generate(n, seed)


def make_data():
    (ROOT / "data").mkdir(exist_ok=True)
    jobs = [(SPLITS["train"][0] // 2, 1000), (SPLITS["train"][0] // 2, 1001), (2000, 2000), (4000, 3000)]
    t = time.time()
    with Pool(2) as p:
        parts = p.map(_gen, jobs)
    tr = {k: np.concatenate([parts[0][k], parts[1][k]]) for k in parts[0]}
    for name, D in (("train", tr), ("val", parts[2]), ("test", parts[3])):
        np.savez_compressed(ROOT / f"data/{name}.npz", **D)
        print(name, len(D["label"]), "labels", np.bincount(D["label"], minlength=9).tolist())
    anchors = kmeans_anchors(tr["demo"])
    np.save(ROOT / "data/anchors.npy", anchors)
    print(f"data done in {time.time() - t:.0f} s")


def load_split(name):
    D = dict(np.load(ROOT / f"data/{name}.npz"))
    return D


def tensors(D, idx):
    r = torch.from_numpy(D["raster"][idx].astype(np.float32) / 255.0)
    e = torch.from_numpy(D["ego"][idx])
    return r, e


@torch.no_grad()
def predict(model, D, bs=256):
    model.eval()
    outs = {"select": [], "cands": [], "cand_logp": []}
    for i in range(0, len(D["label"]), bs):
        idx = np.arange(i, min(i + bs, len(D["label"])))
        o = model(*tensors(D, idx))
        for k in outs:
            outs[k].append(o[k].numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def train_model(variant, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    tr, va = load_split("train"), load_split("val")
    anchors = np.load(ROOT / "data/anchors.npy")
    model = build_model(variant, anchors)
    aidx = torch.from_numpy(nearest_anchor(anchors, tr["demo"]))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    n = len(tr["label"])
    steps = EPOCHS * (n // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(seed)
    log = []
    best, t0, step = 1e9, time.time(), 0
    demo_all, lab_all = torch.from_numpy(tr["demo"]), torch.from_numpy(tr["label"]).long()
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for b in range(n // BATCH):
            idx = perm[b * BATCH:(b + 1) * BATCH]
            out = model(*tensors(tr, idx))
            loss = loss_fn(variant, out, demo_all[idx], lab_all[idx], aidx[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        p = predict(model, va)
        ade = np.linalg.norm(p["select"] - va["demo"], axis=-1).mean()
        mn = np.linalg.norm(p["cands"] - va["demo"][:, None], axis=-1).mean(-1).min(1).mean()
        log.append(dict(epoch=ep, loss=tot / (n // BATCH), val_ade=float(ade), val_minade=float(mn),
                        sec=time.time() - t0))
        print(variant, seed, log[-1], flush=True)
        if ade < best:                                                  # checkpoint choice on val ADE of the pick
            best = ade
            torch.save(model.state_dict(), ROOT / f"results/ckpt/{variant}_s{seed}.pt")
    json.dump(dict(variant=variant, seed=seed, params=n_params(model), log=log),
              open(ROOT / f"results/logs/{variant}_s{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["data", "model"], required=True)
    ap.add_argument("--variant", default="bat_full")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.run == "data":
        make_data()
    else:
        train_model(a.variant, a.seed)
