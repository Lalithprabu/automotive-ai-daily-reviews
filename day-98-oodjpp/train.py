"""Data generation and training.

    python train.py --run data                         # real (id) + counterfactual (adv) windows, ~1 min
    python train.py --run model --family real --seed 0 # predictor + contrastive scorer + anchor AE (+ thresholds)
    python train.py --run model --family aug  --seed 0 # same, trained on real + counterfactual windows
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oodjpp.models import AnchorAE, ContrastScorer, JointPredictor, predictor_loss, residual_repr, target_repr
from oodjpp.world import outcomes, run_episodes, sample_params, windows

ROOT = Path(__file__).resolve().parent
DATA, CKPT = ROOT / "data", ROOT / "results/ckpt"
N_EP = dict(real_train=6000, real_val=600, cf_train=3000, cf_val=300)
REJECT = 0.02                                   # per-score rejection rate on real validation windows


def make_data():
    DATA.mkdir(parents=True, exist_ok=True)
    stats = {}
    for i, (name, n) in enumerate(N_EP.items()):
        kind = "id" if name.startswith("real") else "adv"
        p = sample_params(np.random.default_rng(100 + i), n, kind)
        rec = run_episodes(p)
        X, Y, C = windows(rec, p)
        o = outcomes(rec)
        np.savez_compressed(DATA / f"{name}.npz", X=X, Y=Y, C=C)
        stats[name] = dict(episodes=n, windows=len(X), cut_in=float(o["cut"].mean()), expert_collisions=int(o["coll"].sum()))
        print(name, stats[name], flush=True)
    json.dump(stats, open(DATA / "stats.json", "w"), indent=1)


def load(names):
    d = [np.load(DATA / f"{n}.npz") for n in names]
    return [torch.from_numpy(np.concatenate([x[k] for x in d])) for k in ("X", "Y", "C")]


def train_loop(params, step_fn, n, epochs, bs, lr, seed, log=None, tag=""):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        tot, cnt = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = step_fn(idx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            tot, cnt = tot + loss.item() * len(idx), cnt + len(idx)
        if log is not None and (ep % 5 == 4 or ep == epochs - 1):
            print(f"{tag} epoch {ep + 1}/{epochs} loss {tot / cnt:.4f}", file=log, flush=True)


@torch.no_grad()
def val_metrics(pred, X, Y, C):
    acc, J, lg = pred.candidates(X, C)
    Jt = target_repr(Y, C[:, 1]).unsqueeze(1)
    d = ((J - Jt) * torch.tensor([50.0, 50.0, 50.0, 3.5]).view(1, 1, 4, 1))      # metres
    ade = d.abs().mean(-1)                                                      # (B, K, 4)
    joint = ade.mean(-1)
    best = joint.argmin(1)
    top = lg.argmax(1)
    i = torch.arange(len(best))
    return dict(min_joint_ade=float(joint[i, best].mean()), top1_joint_ade=float(joint[i, top].mean()),
                top1_ego_ade=float(ade[i, top, 0].mean()), min_ego_ade=float(ade[i, best, 0].mean()),
                top1_first_acc_err=float((acc[i, top, 0] - Y[:, 0, 0]).abs().mean()))


def load_model(family, seed):
    ck = torch.load(CKPT / f"{family}_seed{seed}.pt", weights_only=False)
    pred, con, ae = JointPredictor(), ContrastScorer(), AnchorAE()
    pred.load_state_dict(ck["pred"]); con.load_state_dict(ck["contrast"]); ae.load_state_dict(ck["ae"])
    return pred.eval(), con.eval(), ae.eval(), ck["meta"]


def train_model(family, seed, epochs):
    torch.manual_seed(seed)
    CKPT.mkdir(parents=True, exist_ok=True)
    (ROOT / "results/logs").mkdir(parents=True, exist_ok=True)
    log = open(ROOT / f"results/logs/{family}_seed{seed}.log", "w")
    names = ["real_train"] + (["cf_train"] if family == "aug" else [])
    X, Y, C = load(names)
    Xr, Yr, Cr = load(["real_train"])
    t0 = time.time()
    pred = JointPredictor()
    train_loop(list(pred.parameters()), lambda i: predictor_loss(pred, X[i], C[i], Y[i])[0], len(X), epochs, 256, 2e-3,
               seed, log, "pred")
    con = ContrastScorer()
    J = residual_repr(target_repr(Y, C[:, 1]), C)
    train_loop(list(con.parameters()), lambda i: con.loss(X[i], J[i]), len(X), max(10, epochs // 2), 512, 2e-3, seed + 1,
               log, "contrast")
    ae = AnchorAE()
    Jr = residual_repr(target_repr(Yr, Cr[:, 1]), Cr)                                   # anchors: REAL futures only (both families)
    train_loop(list(ae.parameters()), lambda i: ((ae(Jr[i]) - Jr[i]) ** 2).mean(), len(Jr), max(10, epochs // 2), 512,
               2e-3, seed + 2, log, "ae")
    pred.eval(); con.eval(); ae.eval()
    # thresholds on REAL validation windows, top-1 candidate
    Xv, Yv, Cv = load(["real_val"])
    with torch.no_grad():
        acc, Jv, lg = pred.candidates(Xv, Cv)
        top = lg.argmax(1)
        i = torch.arange(len(top))
        Rv = residual_repr(Jv, Cv)
        sc = con.score(Xv, Rv)[i, top]
        sr = ae.score(Rv)[i, top]
    tau_c, tau_r = float(torch.quantile(sc, REJECT)), float(torch.quantile(sr, 1 - REJECT))
    Xa, Ya, Ca = load(["cf_val"])
    meta = dict(family=family, seed=seed, tau_c=tau_c, tau_r=tau_r, train_windows=len(X),
                params=dict(pred=sum(p.numel() for p in pred.parameters()), contrast=sum(p.numel() for p in con.parameters()),
                            ae=sum(p.numel() for p in ae.parameters())),
                val_real=val_metrics(pred, Xv, Yv, Cv), val_cf=val_metrics(pred, Xa, Ya, Ca), train_s=time.time() - t0)
    torch.save(dict(pred=pred.state_dict(), contrast=con.state_dict(), ae=ae.state_dict(), meta=meta),
               CKPT / f"{family}_seed{seed}.pt")
    print(json.dumps(meta, indent=1), file=log, flush=True)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["data", "model"], required=True)
    ap.add_argument("--family", choices=["real", "aug"], default="real")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    make_data() if a.run == "data" else train_model(a.family, a.seed, a.epochs)
