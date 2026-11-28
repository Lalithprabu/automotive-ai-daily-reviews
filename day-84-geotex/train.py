"""Training for the Day-84 GeoTex toy.

    python train.py --run data                     # generate train / test sequences (~10 s)
    python train.py --run ae_chan | ae_geo         # autoencoders (representation stage)
    python train.py --run fc --ae chan --cfg ar  --seed 0     # forecasters on frozen latents
                                 cfg: ar | mem | res | full
    python train.py --run adapt --ae geo --cfg full --seed 0  # decoder-only adaptation on predicted latents
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gt.model import ChannelAE, Forecaster, GeoTexAE, n_params
from gt.scene import N_CLS, T_FUT, T_OBS, make_dataset

ROOT = Path(__file__).resolve().parent
DATA, CK, LOG = ROOT / "data", ROOT / "results/ckpt", ROOT / "results/logs"
N_TRAIN, T_TRAIN = 1200, 20
N_TEST, T_TEST = 400, T_OBS + T_FUT
W = T_OBS + T_FUT
CFG = {"ar": dict(memory=False, residual=False), "mem": dict(memory=True, residual=False),
       "res": dict(memory=False, residual=True), "full": dict(memory=True, residual=True)}
AE = {"chan": ChannelAE, "geo": GeoTexAE}
FC_WIDTH = 64


def load_data(split):
    """occ stays uint8 (N, T, Z, X, Y) to keep memory low; batches are cast to int64 when used."""
    d = np.load(DATA / f"{split}.npz")
    return torch.from_numpy(d["occ"]), torch.from_numpy(d["dx"])


def class_weights(occ):
    f = torch.from_numpy(np.bincount(occ.numpy().ravel(), minlength=N_CLS)).double() / occ.numel()
    w = f.clamp(min=1e-5) ** -0.5
    return (w / w.mean()).float()


def ae_path(ae):
    return CK / f"ae_{ae}.pt"


def load_ae(ae):
    m = AE[ae]()
    m.load_state_dict(torch.load(ae_path(ae), map_location="cpu"))
    return m.eval()


@torch.no_grad()
def latents(ae, occ, bs=256):
    """(N, T, Z, X, Y) -> (N, T, D, h, w), cached on disk per AE."""
    p = DATA / f"lat_{ae}.pt"
    if p.exists():
        return torch.load(p)
    m = load_ae(ae)
    flat = occ.flatten(0, 1)
    out = torch.cat([m.encode(flat[i:i + bs].long()) for i in range(0, len(flat), bs)])
    out = out.view(*occ.shape[:2], *out.shape[1:])
    torch.save(out, p)
    return out


def sched(opt, total, lr):
    return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.05)


def run_data():
    DATA.mkdir(exist_ok=True)
    t = time.time()
    occ, dx, ex = make_dataset(N_TRAIN, T_TRAIN, seed=1)
    np.savez_compressed(DATA / "train.npz", occ=occ, dx=dx, ex=ex)
    occ, dx, ex = make_dataset(N_TEST, T_TEST, seed=2)
    np.savez_compressed(DATA / "test.npz", occ=occ, dx=dx, ex=ex)
    print(f"data in {time.time() - t:.1f} s")


def run_ae(ae, steps, bs, lr, seed=0):
    torch.manual_seed(seed)
    occ, _ = load_data("train")
    frames = occ.flatten(0, 1)                                 # (N*T, Z, X, Y)
    wts = class_weights(frames)
    m = AE[ae]()
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-4)
    sc = sched(opt, steps, lr)
    log, t0 = [], time.time()
    for s in range(steps):
        x = frames[torch.randint(len(frames), (bs,))].long()
        loss = F.cross_entropy(m.decode(m.encode(x)), x, weight=wts)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sc.step()
        if s % 100 == 0 or s == steps - 1:
            log.append(dict(step=s, loss=loss.item(), t=time.time() - t0))
            print(ae, s, f"{loss.item():.4f}", f"{time.time() - t0:.0f}s", flush=True)
    torch.save(m.state_dict(), ae_path(ae))
    json.dump(dict(params=n_params(m), log=log), open(LOG / f"ae_{ae}.json", "w"))


def batch_windows(lat, dx, idx, s0):
    """lat (N, T, D, h, w); idx (B,) rollout, s0 (B,) start -> obs, fut, dx window."""
    ar = torch.arange(W)
    tt = s0[:, None] + ar[None]                                # (B, W)
    L = lat[idx[:, None], tt]                                  # (B, W, D, h, w)
    return L[:, :T_OBS], L[:, T_OBS:], dx[idx[:, None], tt]


def run_fc(ae, cfg, seed, steps, bs, lr):
    torch.manual_seed(seed)
    occ, dx = load_data("train")
    lat = latents(ae, occ)
    del occ
    f = Forecaster(c=FC_WIDTH, **CFG[cfg])
    opt = torch.optim.AdamW(f.parameters(), lr, weight_decay=1e-4)
    sc = sched(opt, steps, lr)
    log, t0 = [], time.time()
    N, T = lat.shape[:2]
    for s in range(steps):
        idx, s0 = torch.randint(N, (bs,)), torch.randint(T - W + 1, (bs,))
        obs, fut, d = batch_windows(lat, dx, idx, s0)
        d = d.clone()
        d[:, 0] = 0.0
        loss = F.mse_loss(f(obs, d), fut)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(f.parameters(), 1.0)
        opt.step()
        sc.step()
        if s % 100 == 0 or s == steps - 1:
            log.append(dict(step=s, loss=loss.item(), t=time.time() - t0))
            print(ae, cfg, seed, s, f"{loss.item():.5f}", f"{time.time() - t0:.0f}s", flush=True)
    name = f"fc_{ae}_{cfg}_s{seed}"
    torch.save(f.state_dict(), CK / f"{name}.pt")
    json.dump(dict(params=n_params(f), log=log), open(LOG / f"{name}.json", "w"))


def load_fc(ae, cfg, seed):
    f = Forecaster(c=FC_WIDTH, **CFG[cfg])
    f.load_state_dict(torch.load(CK / f"fc_{ae}_{cfg}_s{seed}.pt", map_location="cpu"))
    return f.eval()


def run_adapt(ae, cfg, seed, steps, bs, lr, weighted=True):
    """(5) Decoder-only adaptation: the AE encoder and the forecaster are frozen; only AE.decode's modules are
    trained, on PREDICTED future latents, against the true future voxels."""
    torch.manual_seed(seed)
    occ, dx = load_data("train")
    lat = latents(ae, occ)
    m, f = load_ae(ae), load_fc(ae, cfg, seed)
    wts = class_weights(occ[:200].flatten(0, 1))
    dec_mods = [m.dec] if ae == "chan" else [m.up, m.unfold, m.geo]
    params = [p for mod in dec_mods for p in mod.parameters()]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    m.train()
    opt = torch.optim.AdamW(params, lr, weight_decay=1e-4)
    sc = sched(opt, steps, lr)
    N, T = lat.shape[:2]
    log, t0 = [], time.time()
    for s in range(steps):
        idx, s0 = torch.randint(N, (bs,)), torch.randint(T - W + 1, (bs,))
        obs, _, d = batch_windows(lat, dx, idx, s0)
        d = d.clone()
        d[:, 0] = 0.0
        with torch.no_grad():
            pred = f(obs, d)                                   # (B, T_FUT, D, h, w)
        tt = s0[:, None] + torch.arange(T_OBS, W)[None]
        gt = occ[idx[:, None], tt].flatten(0, 1).long()        # (B*T_FUT, Z, X, Y)
        loss = F.cross_entropy(m.decode(pred.flatten(0, 1)), gt, weight=wts if weighted else None)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sc.step()
        if s % 50 == 0 or s == steps - 1:
            log.append(dict(step=s, loss=loss.item(), t=time.time() - t0))
            print("adapt", ae, cfg, seed, s, f"{loss.item():.4f}", f"{time.time() - t0:.0f}s", flush=True)
    sfx = "" if weighted else "_uw"
    torch.save(m.state_dict(), CK / f"ae_{ae}_adapt_{cfg}_s{seed}{sfx}.pt")
    json.dump(dict(log=log), open(LOG / f"adapt_{ae}_{cfg}_s{seed}{sfx}.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ae", default="geo")
    ap.add_argument("--cfg", default="full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--unweighted", action="store_true", help="adapt: plain CE instead of class-weighted CE")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    CK.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    if a.run == "data":
        run_data()
    elif a.run.startswith("ae_"):
        run_ae(a.run[3:], a.steps or 2500, a.bs, 2e-3)
    elif a.run == "fc":
        run_fc(a.ae, a.cfg, a.seed, a.steps or 1500, a.bs, 1e-3)
    elif a.run == "adapt":
        run_adapt(a.ae, a.cfg, a.seed, a.steps or 300, 8, 3e-4, weighted=not a.unweighted)


if __name__ == "__main__":
    main()
