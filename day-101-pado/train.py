"""Train one variant: python train.py --variant pado --seed 0 [--epochs 8]."""
import argparse
import json
import math
import time

import numpy as np
import torch

from pado.models import PanopticOcc, compute_loss, n_params


def load(split):
    d = np.load(f"data/{split}.npz")
    return {k: d[k] for k in d.files}


def to_batch(d, idx):
    return dict(imgs=torch.as_tensor(d["imgs"][idx]).permute(0, 1, 4, 2, 3).float() / 255 - 0.5,
                sem=torch.as_tensor(d["sem"][idx]), inst=torch.as_tensor(d["inst"][idx]),
                boxes=torch.as_tensor(d["boxes"][idx]), n_obj=torch.as_tensor(d["n_obj"][idx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only this many training scenes")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr = load("train")
    n = a.limit or len(tr["n_obj"])
    model = PanopticOcc(a.variant)
    align_w = 0.0 if a.variant == "pado_noalign" else 1.0
    steps = a.epochs * (n // a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    log = open(f"results/logs/train_{a.variant}_s{a.seed}.log", "w")
    print(f"{a.variant} seed {a.seed}: {n_params(model)} params, {steps} steps", file=log, flush=True)
    t0, step, hist = time.time(), 0, {}
    model.train()
    for ep in range(a.epochs):
        perm = rng.permutation(n)
        for i in range(n // a.bs):
            batch = to_batch(tr, np.sort(perm[i * a.bs:(i + 1) * a.bs]))
            out = model(batch["imgs"])
            L = compute_loss(model, out, batch, align_w=align_w)
            loss = sum(L.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            for k, v in L.items():
                hist.setdefault(k, []).append(float(v.detach()))
            if step % 50 == 0:
                msg = " ".join(f"{k} {np.mean(v[-50:]):.3f}" for k, v in hist.items())
                print(f"ep {ep} step {step}/{steps} {time.time() - t0:.0f}s {msg}", file=log, flush=True)
    torch.save(model.state_dict(), f"results/ckpt/{a.variant}_s{a.seed}.pt")
    json.dump(dict(variant=a.variant, seed=a.seed, params=n_params(model), steps=steps,
                   train_min=(time.time() - t0) / 60, final={k: float(np.mean(v[-200:])) for k, v in hist.items()}),
              open(f"results/logs/train_{a.variant}_s{a.seed}.json", "w"), indent=1)
    print("done", (time.time() - t0) / 60, "min", file=log, flush=True)


if __name__ == "__main__":
    main()
