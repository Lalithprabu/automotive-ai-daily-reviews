"""Data generation and training.

    python train.py --run data                       # synthetic scenes (train / val / test), ~1 min
    python train.py --variant clean --seed 0         # clean-trained MTR-lite
    python train.py --variant mix --seed 0           # paper's mitigation: 50 % clean / 50 % corrupted (lambda = 1)
    python train.py --variant aug --seed 0           # always corrupted (q = 1)
    python train.py --variant novel --seed 0         # clean-trained, NO velocity / acceleration inputs

Training noise is drawn fresh for every sample, every epoch (as in the paper's MTR patch).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tracknoise.features import build_batch, sample_index
from tracknoise.model import MTRLite, kmeans_anchors
from tracknoise.noise import corrupt
from tracknoise.sim import T_HIST, make_split

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))
VARIANTS = {"clean": dict(p_noisy=0.0, drop_vel=False), "mix": dict(p_noisy=0.5, drop_vel=False),
            "aug": dict(p_noisy=1.0, drop_vel=False), "novel": dict(p_noisy=0.0, drop_vel=True)}


def load(split):
    return dict(np.load(ROOT / f"data/{split}.npz"))


def make_data():
    for split, (n, seed) in CFG["data"].items():
        t = time.time()
        d = make_split(n, seed)
        np.savez_compressed(ROOT / f"data/{split}.npz", **d)
        print(split, n, "scenes", int((d["target"] >= 0).sum()), "targets", f"{time.time() - t:.0f}s", flush=True)


def batch_from(d, s_idx, a_idx, rng, p_noisy, level, drop_vel, noise_cfg=None):
    """Corrupt each sample's scene independently (with prob p_noisy), then build target-centric features."""
    tr, ty = d["trajs"][s_idx], d["types"][s_idx]
    past = tr[:, :, :T_HIST].copy()
    noisy = rng.random(len(s_idx)) < p_noisy
    if noisy.any():
        prot = np.zeros(ty.shape, bool)
        prot[np.arange(len(s_idx)), a_idx] = True
        cfg = dict(noise_cfg or {}, LEVEL=level)
        past[noisy] = corrupt(past[noisy], ty[noisy], cfg, rng, protect=prot[noisy])
    ar = np.arange(len(s_idx))
    return build_batch(tr, past, ty, d["poly"][s_idx], d["pmask"][s_idx], ar, a_idx, drop_velocity=drop_vel)


def model_from_ckpt(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MTRLite(**ck["model_args"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="train")
    ap.add_argument("--variant", default="clean", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=CFG["train"]["epochs"])
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.run == "data":
        return make_data()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(1000 + a.seed)
    V, tc = VARIANTS[a.variant], CFG["train"]
    tr, va = load("train"), load("val")
    s_tr, a_tr = sample_index(tr["target"])
    s_va, a_va = sample_index(va["target"])
    # intention anchors: k-means of clean GT endpoints in the (clean) target frame
    clean = build_batch(tr["trajs"], tr["trajs"][:, :, :T_HIST], tr["types"], tr["poly"], tr["pmask"],
                        s_tr[:6000], a_tr[:6000])
    anchors = kmeans_anchors(clean["gt"][:, -1].numpy(), clean["target_type"].numpy(), K=tc["K"])
    args = dict(d=tc["d"], K=tc["K"], anchors=anchors.tolist())
    m = MTRLite(**args)
    opt = torch.optim.AdamW(m.parameters(), lr=tc["lr"], weight_decay=0.01)
    steps = a.epochs * (len(s_tr) // tc["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, tc["lr"], total_steps=steps, pct_start=0.1)
    # fixed validation batch set: half clean, half corrupted at lambda = 1 (same noise every epoch)
    vrng = np.random.default_rng(7)
    vb = [batch_from(va, s_va[i:i + 512], a_va[i:i + 512], vrng, 0.5, 1.0, V["drop_vel"])
          for i in range(0, len(s_va), 512)]
    best, log, t0 = 1e9, [], time.time()
    for ep in range(a.epochs):
        m.train()
        perm = rng.permutation(len(s_tr))
        tot = 0.0
        for i in range(len(s_tr) // tc["batch"]):
            idx = perm[i * tc["batch"]:(i + 1) * tc["batch"]]
            b = batch_from(tr, s_tr[idx], a_tr[idx], rng, V["p_noisy"], 1.0, V["drop_vel"])
            traj, logit = m(b)
            loss, _ = m.loss(traj, logit, b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        m.eval()
        with torch.no_grad():
            ades = []
            for b in vb:
                traj, _ = m(b)
                ades.append((traj - b["gt"][:, None]).norm(dim=-1).mean(-1).min(-1).values)
            vade = torch.cat(ades).mean().item()
        log.append(dict(epoch=ep, train_loss=tot / (i + 1), val_minADE=vade, t=time.time() - t0))
        print(f"{a.variant} s{a.seed} ep {ep} loss {tot / (i + 1):.3f} val minADE {vade:.3f} {time.time() - t0:.0f}s",
              flush=True)
        if vade < best:
            best = vade
            torch.save(dict(state=m.state_dict(), model_args=args, variant=a.variant, seed=a.seed, epoch=ep,
                            drop_vel=V["drop_vel"]), ROOT / f"results/ckpt/{a.variant}_s{a.seed}.pt")
    json.dump(log, open(ROOT / f"results/logs/{a.variant}_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
