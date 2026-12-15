"""Data generation and training for the toy BEM-SOH rebuild.

    python train.py --run data                          # synthetic fleet -> data/fleet.npz (~20 s)
    python train.py --run model --variant bem_evid --seed 0
Variants: lstm, cnn, bem_point, bem_gauss, bem_uni_evid, bem_evid (see bemsoh/models.py).
Cell-wise splits (no cell appears in two splits): train 128 / val 24 (checkpoint choice) / cal 24 (isotonic
calibration) / test 48 cells, plus 24 'shift' cells (8-15 degC ambient, 6.5-8C protocols) never used for training.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bemsoh.cells import build_fleet, normalise
from bemsoh.models import Y_MID, Y_SCALE, build_model, loss_fn, n_params

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/fleet.npz"
SPLITS = dict(train=(0, 128), val=(128, 152), cal=(152, 176), test=(176, 224))
FLEET_SEED, SHIFT_SEED, N_ID, N_SHIFT = 99, 7, 224, 24
EPOCHS, PER_EPOCH, BATCH, LR = 10, 16384, 256, 2e-3


def make_data():
    t = time.time()
    f = build_fleet(FLEET_SEED, N_ID, "id")
    g = build_fleet(SHIFT_SEED, N_SHIFT, "shift")
    out = {}
    for name, fl in (("id", f), ("shift", g)):
        for k in ("x", "y", "cell", "cycle", "sig_v", "soc0", "eol"):
            out[f"{name}_{k}"] = fl[k]
        for k in ("crate", "tamb"):
            out[f"{name}_{k}"] = fl["params"][k]
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **out)
    print(f"id samples {len(f['y'])}, shift samples {len(g['y'])}, {time.time() - t:.1f} s")


def load_split(split: str):
    d = np.load(DATA)
    if split == "shift":
        m = np.ones(len(d["shift_y"]), bool)
        pre = "shift"
    else:
        lo, hi = SPLITS[split]
        m = (d["id_cell"] >= lo) & (d["id_cell"] < hi)
        pre = "id"
    keys = ("x", "y", "cell", "cycle", "sig_v", "soc0")
    out = {k: d[f"{pre}_{k}"][m] for k in keys}
    out["xn"] = normalise(out["x"])
    return out


def predict(model, xn, bs=1024):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(xn), bs):
            outs.append(model(torch.from_numpy(xn[i:i + bs])))
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def mean_of(out, kind):
    return Y_MID + Y_SCALE * (out["gamma"] if kind == "evidential" else out["mu"]).numpy()


def train(variant: str, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    tr, va = load_split("train"), load_split("val")
    rng = np.random.default_rng(seed)
    vi = rng.choice(len(va["y"]), min(3000, len(va["y"])), replace=False)
    xv, yv = va["xn"][vi], va["y"][vi]
    model = build_model(variant)
    kind = model.head_kind
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps = EPOCHS * (PER_EPOCH // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)
    X = torch.from_numpy(tr["xn"])
    Y = torch.from_numpy((tr["y"] - Y_MID) / Y_SCALE)
    best, log, t0 = 1e9, [], time.time()
    ck = ROOT / f"results/ckpt/{variant}_s{seed}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(EPOCHS):
        model.train()
        idx = torch.from_numpy(rng.choice(len(Y), PER_EPOCH, replace=False))
        tot = 0.0
        for i in range(0, PER_EPOCH - BATCH + 1, BATCH):
            b = idx[i:i + BATCH]
            loss = loss_fn(model(X[b]), Y[b], kind)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        mae = float(np.abs(mean_of(predict(model, xv), kind) - yv).mean())
        log.append(dict(epoch=ep, loss=tot / (PER_EPOCH // BATCH), val_mae=mae, t=time.time() - t0))
        print(f"{variant} s{seed} ep{ep} loss {log[-1]['loss']:.4f} val MAE {mae:.3f} %  {time.time() - t0:.0f}s", flush=True)
        if mae < best:
            best = mae
            torch.save(model.state_dict(), ck)
    json.dump(dict(variant=variant, seed=seed, params=n_params(model), best_val_mae=best, log=log),
              open(ROOT / f"results/logs/{variant}_s{seed}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["data", "model"], required=True)
    ap.add_argument("--variant", default="bem_evid")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.run == "data":
        make_data()
    else:
        train(a.variant, a.seed)
