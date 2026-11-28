"""Training.

    python train.py --run estimator               # (1) history estimator, then frozen; caches estimated histories
    python train.py --run clean     --seed 0      # predictor trained on CLEAN teacher histories ("impute, then forecast")
    python train.py --run est       --seed 0      # trained on estimated histories from step 0 (no curriculum)
    python train.py --run curr      --seed 0      # agent-wise curriculum clean -> estimated, no adapter
    python train.py --run est_ad    --seed 0      # estimated from step 0 + geometry adapter (curriculum ablation)
    python train.py --run obsbridge --seed 0      # curriculum + geometry adapter (ObsBridge-style)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ob.model import HistoryEstimator, ObsBridgeNet, curriculum_mix, curriculum_p, n_params
from ob.scene import make_dataset

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
RUNS = {  # name: (curriculum mode, adapter)
    "clean": ("clean", False), "est": ("est", False), "curr": ("curr", False),
    "est_ad": ("est", True), "obsbridge": ("curr", True),
}


def data(split):
    d = ROOT / "data" / split
    if not (d / "mask.npy").exists():
        d.mkdir(parents=True, exist_ok=True)
        n, seed = (CFG["n_train"], 1) if split == "train" else (CFG["n_test"], 2)
        t = time.time()
        for k, v in make_dataset(n, seed).items():
            np.save(d / f"{k}.npy", v)
        print(f"generated {split}: {n} scenes in {time.time() - t:.0f}s")
    return {p.stem: np.load(p, mmap_mode="r") for p in d.glob("*.npy")}


def T(x):
    return torch.from_numpy(np.array(x))


def train_estimator():
    torch.manual_seed(0)
    tr = data("train")
    m = HistoryEstimator()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    steps, bs = CFG["est_steps"], CFG["batch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    n = len(tr["mask"])
    t = time.time()
    for s in range(steps):
        i = np.sort(rng.choice(n, bs, replace=False))
        f, h, msk = T(tr["feats"][i]), T(tr["hist"][i]), T(tr["mask"][i])
        loss = (m(f) - h).abs().sum(-1).mean(-1)[msk].mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 500 == 0 or s == steps - 1:
            print(f"est step {s} loss {loss.item():.3f} ({time.time() - t:.0f}s)", flush=True)
    torch.save(m.state_dict(), ROOT / "results/ckpt/estimator.pt")
    m.eval()
    for split in ("train", "test"):                                               # frozen -> cache its output once
        d = data(split)
        out = []
        with torch.no_grad():
            for a in range(0, len(d["mask"]), 512):
                out.append(m(T(d["feats"][a:a + 512])).numpy())
        np.save(ROOT / "data" / split / "est.npy", np.concatenate(out).astype(np.float32))
    te = data("test")
    e = np.linalg.norm(te["est"] - te["hist"], axis=-1)[te["mask"]]
    print(f"estimator test history error: mean {e.mean():.3f} m, last step {e[:, -1].mean():.3f} m")


def train_predictor(run, seed):
    mode, adapter = RUNS[run]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = data("train")
    m = ObsBridgeNet(d=CFG["d"], adapter=adapter)
    steps, bs = CFG["steps"], CFG["batch"]
    opt = torch.optim.AdamW(m.parameters(), CFG["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, CFG["lr"], total_steps=steps, pct_start=0.05)
    n = len(tr["mask"])
    log, t = [], time.time()
    for s in range(steps):
        i = np.sort(rng.choice(n, bs, replace=False))
        f, clean, est = T(tr["feats"][i]), T(tr["hist"][i]), T(tr["est"][i])
        fut, msk = T(tr["fut"][i]), T(tr["mask"][i])
        p = {"clean": 0.0, "est": 1.0, "curr": curriculum_p(s, steps)}[mode]
        hist = curriculum_mix(clean, est, p)
        loss = m.loss(hist, f, fut, msk)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        if s % 250 == 0 or s == steps - 1:
            log.append(dict(step=s, loss=loss.item(), p_est=p))
            print(f"{run} s{seed} step {s} loss {loss.item():.4f} p_est {p:.2f} ({time.time() - t:.0f}s)", flush=True)
    torch.save(m.state_dict(), ROOT / f"results/ckpt/{run}_s{seed}.pt")
    json.dump(dict(run=run, seed=seed, params=n_params(m), minutes=(time.time() - t) / 60, log=log),
              open(ROOT / f"results/logs/{run}_s{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["estimator"] + list(RUNS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train_estimator() if a.run == "estimator" else train_predictor(a.run, a.seed)
