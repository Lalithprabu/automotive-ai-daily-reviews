"""Data generation and training for the toy PAMR study.

    python train.py --run data              # synthetic episodes -> data/{train,val,test}.npz
    python train.py --run model --seed 0 --family joint      # frozen base K-mode predictor + precedence net
    python train.py --run model --seed 0 --family marginal   # per-agent K modes combined into K joint pairs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pamr.models import BasePredictor, MarginalPredictor, PrecedenceNet
from pamr.world import make_windows, simulate

ROOT = Path(__file__).resolve().parent
SPLITS = dict(train=(4000, 11), val=(800, 22), test=(1600, 33))
K = 6


def load(split):
    z = np.load(ROOT / f"data/{split}.npz")
    return {k: z[k] for k in z.files}


def run_data():
    (ROOT / "data").mkdir(exist_ok=True)
    for name, (n, seed) in SPLITS.items():
        ep = simulate(n, np.random.default_rng(seed))
        w = make_windows(ep)
        np.savez_compressed(ROOT / f"data/{name}.npz", **w, P=ep["P"], delta=ep["delta"], man=ep["man"],
                            a_first=ep["a_first"])
        print(name, n, "episodes", len(w["X"]), "windows", "order mix", np.bincount(w["O"], minlength=3) / len(w["O"]),
              "contested", round(float(w["contested"].mean()), 3))


def run_model(seed, epochs=25, family="joint"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    tr, va = load("train"), load("val")
    X, Y, O = map(torch.from_numpy, (tr["X"], tr["Y"], tr["O"]))
    Xv, Yv, Ov = map(torch.from_numpy, (va["X"], va["Y"], va["O"]))
    base = BasePredictor(K) if family == "joint" else MarginalPredictor(K)
    prec = PrecedenceNet()
    ob = torch.optim.AdamW(base.parameters(), 1e-3, weight_decay=1e-4)
    op = torch.optim.AdamW(prec.parameters(), 1e-3, weight_decay=1e-4)
    sb = torch.optim.lr_scheduler.CosineAnnealingLR(ob, epochs)
    sp = torch.optim.lr_scheduler.CosineAnnealingLR(op, epochs)
    log = []
    t0 = time.time()
    for ep in range(epochs):
        base.train(), prec.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            b = perm[i:i + 256]
            if family == "joint":
                loss, _ = BasePredictor.wta_loss(*base(X[b]), Y[b])
            else:
                loss = MarginalPredictor.wta_loss(base.marginal(X[b]), Y[b])
            ob.zero_grad(), loss.backward(), ob.step()
            lp = torch.nn.functional.cross_entropy(prec(X[b]), O[b])
            op.zero_grad(), lp.backward(), op.step()
        sb.step(), sp.step()
        base.eval(), prec.eval()
        with torch.no_grad():
            modes, logits = base(Xv)
            _, minade = BasePredictor.wta_loss(modes, logits, Yv)
            pl = prec(Xv)
            acc = (pl.argmax(1) == Ov).float().mean()
            nll = torch.nn.functional.cross_entropy(pl, Ov)
        log.append(dict(epoch=ep, val_minADE=float(minade), prec_acc=float(acc), prec_nll=float(nll),
                        sec=round(time.time() - t0, 1)))
        print(log[-1], flush=True)
    (ROOT / "results/ckpt").mkdir(parents=True, exist_ok=True)
    torch.save(dict(base=base.state_dict(), prec=prec.state_dict(), k=K, family=family),
               ROOT / f"results/ckpt/{family}_seed{seed}.pt")
    json.dump(log, open(ROOT / f"results/logs/train_{family}_seed{seed}.json", "w"), indent=1)
    print("params base", sum(p.numel() for p in base.parameters()), "prec", sum(p.numel() for p in prec.parameters()))


def load_models(seed, family="joint"):
    ck = torch.load(ROOT / f"results/ckpt/{family}_seed{seed}.pt")
    base = BasePredictor(ck["k"]) if family == "joint" else MarginalPredictor(ck["k"])
    prec = PrecedenceNet()
    base.load_state_dict(ck["base"]), prec.load_state_dict(ck["prec"])
    return base.eval(), prec.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["data", "model"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--family", choices=["joint", "marginal"], default="joint")
    a = ap.parse_args()
    run_data() if a.run == "data" else run_model(a.seed, a.epochs, a.family)
