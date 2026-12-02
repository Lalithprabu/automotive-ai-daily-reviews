"""Data generation and offline training.

    python train.py --run data                                   # simulate + EKF, both chemistries (~1 min)
    python train.py --chem lco --variant full --feats ecm --seed 0
        --variant full | gru | itr      --feats ecm | raw      --future load | none
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from batt.model import BLOCK, ECMiTGRU, masked_mse
from batt.sim import ekf, sample_cells, simulate

ROOT = Path(__file__).resolve().parent
L, H, STRIDE, T_PROF = 300, 300, 10, 3600
SPLITS = dict(train=(24, False, 1), val=(6, False, 2), test=(10, True, 3), valaged=(6, True, 4))  # n cells, aged?, seed
# valaged: separate aged cells used ONLY to choose the online-LoRA learning rate / steps (never the test cells)
PAST_NAMES = ["I", "V", "Ts-Ts_now", "Ts", "Ta-Ts_now", "z_hat", "V1_hat", "V2_hat", "h_hat", "q_hat"]
FUT_NAMES = ["I", "I^2", "Ta-Ts_now"]
ECM_IDX = [5, 6, 7, 8, 9]


# ------------------------------------------------------------------------------------------------ data
def make_data():
    for ci, chem in enumerate(("lco", "nmc")):
        for split, (n, aged, off) in SPLITS.items():
            rng = np.random.default_rng(1000 * ci + 89 * off)
            cells = sample_cells(chem, n, rng, aged=aged)
            d = simulate(chem, cells, 2, T_PROF, rng)
            e = ekf(chem, d["meas"], rng=rng)
            m = d["meas"]
            np.savez_compressed(ROOT / f"data/{chem}_{split}.npz", I=m["I"], V=m["V"], Ts=m["Ts"], Ta=m["Ta"],
                                z=e["z"], v1=e["v1"], v2=e["v2"], h=e["h"], q=e["q"], Ts_true=d["true"]["Ts"],
                                Tc_true=d["true"]["Tc"], z_true=d["true"]["z"], cell=d["cell"],
                                **{f"cell_{k}": v for k, v in cells.items()})
            print(chem, split, m["I"].shape, f"Ts {m['Ts'].min():.1f}..{m['Ts'].max():.1f} degC")


def load(chem, split):
    z = np.load(ROOT / f"data/{chem}_{split}.npz")
    return {k: z[k] for k in z.files}


def origins(d, stride=STRIDE):
    P, T = d["I"].shape
    t0 = np.arange(L - 1, T - H, stride)
    return np.repeat(np.arange(P), len(t0)), np.tile(t0, P)


def windows(d, p, t0, future="load"):
    """Gather model inputs for forecast origins (p, t0): t0 is the LAST observed second.
    Returns past (N, 10, L), fut (N, 3, H), y (N, K) measured target, Ts_now (N,)."""
    ti = t0[:, None] + np.arange(-L + 1, 1)[None]
    tf = t0[:, None] + np.arange(1, H + 1)[None]
    pp = p[:, None]
    Ts_now = d["Ts"][p, t0]
    g = lambda k, t: d[k][pp, t]
    past = np.stack([g("I", ti), g("V", ti), g("Ts", ti) - Ts_now[:, None], g("Ts", ti), g("Ta", ti) - Ts_now[:, None],
                     g("z", ti), g("v1", ti), g("v2", ti), g("h", ti), g("q", ti)], 1)
    If = g("I", tf)
    if future == "none":                       # no load plan: only the ambient forecast is known
        If = np.zeros_like(If)
    fut = np.stack([If, If ** 2, g("Ta", tf) - Ts_now[:, None]], 1)
    tk = t0[:, None] + BLOCK * np.arange(1, H // BLOCK + 1)[None]
    y = d["Ts"][pp, tk] - Ts_now[:, None]
    return past.astype(np.float32), fut.astype(np.float32), y.astype(np.float32), Ts_now


class Norm:
    def __init__(self, mu_p, sd_p, mu_f, sd_f, feats="ecm"):
        self.mu_p, self.sd_p, self.mu_f, self.sd_f, self.feats = mu_p, sd_p, mu_f, sd_f, feats

    @classmethod
    def fit(cls, d, feats):
        p, t0 = origins(d, 60)
        past, fut, y, _ = windows(d, p, t0)
        sd_f = fut.std((0, 2)) + 1e-6
        return cls(past.mean((0, 2)), past.std((0, 2)) + 1e-6, np.zeros(3, np.float32), sd_f, feats), float(y[:, -1].std())

    def __call__(self, past, fut):
        past = (past - self.mu_p[None, :, None]) / self.sd_p[None, :, None]
        if self.feats == "raw":
            past = past.copy()
            past[:, ECM_IDX] = 0.0                 # ablation: the model never sees the ECM/EKF channels
        fut = (fut - self.mu_f[None, :, None]) / self.sd_f[None, :, None]
        return torch.from_numpy(past.astype(np.float32)), torch.from_numpy(fut.astype(np.float32))

    def state(self):
        return dict(mu_p=self.mu_p.tolist(), sd_p=self.sd_p.tolist(), mu_f=self.mu_f.tolist(), sd_f=self.sd_f.tolist(),
                    feats=self.feats)

    @classmethod
    def from_state(cls, s):
        a = lambda k: np.array(s[k], np.float32)
        return cls(a("mu_p"), a("sd_p"), a("mu_f"), a("sd_f"), s["feats"])


def tag(chem, variant, feats, future, seed):
    return f"{chem}|{variant}|{feats}|{future}|s{seed}"


def ckpt_path(t):
    return ROOT / "results/ckpt" / (t.replace("|", "_") + ".pt")


def load_model(chem, variant="full", feats="ecm", future="load", seed=0):
    ck = torch.load(ckpt_path(tag(chem, variant, feats, future, seed)), weights_only=False)
    m = ECMiTGRU(10, 3, L, H, variant=variant, y_scale=ck["y_scale"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, Norm.from_state(ck["norm"]), ck


# ------------------------------------------------------------------------------------------------ train
def fit(chem, variant, feats, future, seed, epochs=20, bs=128, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = load(chem, "train"), load(chem, "val")
    norm, y_scale = Norm.fit(tr, feats)
    p, t0 = origins(tr)
    past, fut, y, _ = windows(tr, p, t0, future)
    Xp, Xf = norm(past, fut)
    Y = torch.from_numpy(y)
    # per-horizon scale: without it the loss is dominated by the 300 s point and the 10 s forecast is
    # worse than persistence (seen in a first 2-epoch run: 0.16 vs 0.07 degC)
    sd_k = Y.std(0) + 1e-3                                        # (K,)
    pv, tv = origins(va, 30)
    vp, vf, vy, _ = windows(va, pv, tv, future)
    Vp, Vf = norm(vp, vf)
    Vy = torch.from_numpy(vy)
    model = ECMiTGRU(10, 3, L, H, variant=variant, y_scale=y_scale)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Y) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    best, log, t_start = 1e9, [], time.time()
    t = tag(chem, variant, feats, future, seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Y))
        tot = 0.0
        for i in range(0, len(Y), bs):
            b = perm[i:i + bs]
            loss = masked_mse(model(Xp[b], Xf[b]) / sd_k, Y[b] / sd_k)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(b)
        model.eval()
        with torch.no_grad():
            pr = torch.cat([model(Vp[i:i + 512], Vf[i:i + 512]) for i in range(0, len(Vy), 512)])
            rm = ((pr - Vy) ** 2).mean(0).sqrt()
        val = float(((pr - Vy) ** 2).mean().sqrt())
        log.append(dict(ep=ep, train=tot / len(Y), val_rmse=val, val_10=float(rm[1]), val_100=float(rm[19]),
                        val_300=float(rm[59]), sec=round(time.time() - t_start, 1)))
        print(t, json.dumps(log[-1]), flush=True)
        if val < best:
            best = val
            torch.save(dict(model=model.state_dict(), norm=norm.state(), y_scale=y_scale, variant=variant, feats=feats,
                            future=future, epoch=ep, sd_k=sd_k.tolist(), val=val, n_params=sum(q.numel() for q in model.parameters())),
                       ckpt_path(t))
    json.dump(log, open(ROOT / "results/logs" / (t.replace("|", "_") + ".json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="fit")
    ap.add_argument("--chem", default="lco")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--feats", default="ecm")
    ap.add_argument("--future", default="load")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.run == "data":
        make_data()
    else:
        fit(a.chem, a.variant, a.feats, a.future, a.seed, a.epochs)
