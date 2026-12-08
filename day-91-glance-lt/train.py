"""Data generation and training for the GLANCE-LT toy.

    python train.py --run data                          # pretrain / train / val / test sets (~4 min)
    python train.py --run pretrain                      # "foundation model" on generic perception questions
    python train.py --run glance --cues all --seed 0    # LoRA + cue prompt (GLANCE-LT, VLM only)
    python train.py --run glance --cues none --seed 0   # LoRA, no cues (paper's no-cue prompt)
    python train.py --run glance --cues=-head --seed 0  # leave one cue out
    python train.py --run scratch --seed 0              # same network, no pretraining, all weights trained
    python train.py --run geo --pose 0 --seed 0         # TrEP-like (box + ego speed)
    python train.py --run geo --pose 1 --seed 0         # PVIM-like (box + ego speed + pose)
Every crossing model is trained on TTE 2-4 s windows (as the paper retrains all baselines), selected by
validation AUC (val TTE 2-4 s).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from pedcross.models import CUES, PRETRAIN, GlanceLite, TrEPLite, VLMLite
from pedcross.sim import generate

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CKPT = ROOT / "results/ckpt"
SIZES = dict(pretrain=(2500, "pretrain", 1), train=(4000, "train", 2), val=(600, "train", 3), test=(2000, "test", 4))


def load(split):
    z = np.load(DATA / f"{split}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def batches(n, bs, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def T(x, dtype=torch.float32):
    return torch.as_tensor(x).to(dtype)


def img_t(d, j):
    return T(d["img"][j]).permute(0, 1, 4, 2, 3).contiguous()       # (B, F, 3, 48, 48) BGR, 0..255


def cue_list(spec):
    if spec == "all":
        return CUES
    if spec == "none":
        return ()
    if spec.startswith("-"):
        return tuple(c for c in CUES if c != spec[1:])
    raise ValueError(spec)


# ----------------------------------------------------------------------------------------------- pretraining
def run_pretrain(a):
    d, v = load("pretrain"), load("val")
    torch.manual_seed(0)
    m = VLMLite()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.01)
    steps = a.epochs * int(np.ceil(len(d["y"]) / a.bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(0)
    log = []
    for ep in range(a.epochs):
        m.train()
        t0, tot = time.time(), 0.0
        for j in batches(len(d["y"]), a.bs, rng):
            out = m.pretrain_logits(img_t(d, j), T(d["speed"][j]))
            att = torch.as_tensor(d["attr"][j]).long()
            loss = sum(F.cross_entropy(lg, att[:, int(k.split("_")[-1])]) for k, lg in out.items())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            tot += loss.item() * len(j)
        acc = probe_acc(m, v)
        log.append(dict(epoch=ep, loss=tot / len(d["y"]), sec=time.time() - t0, **acc))
        print(json.dumps(log[-1]), flush=True)
    torch.save(dict(state=m.state_dict(), log=log), CKPT / "vlm_pretrained.pt")


@torch.no_grad()
def probe_acc(m, d, n=2000):
    m.eval()
    accs = {}
    j = np.arange(min(n, len(d["y"])))
    outs = {}
    for b in batches(len(j), 256):
        o = m.pretrain_logits(img_t(d, j[b]), T(d["speed"][j[b]]))
        for k, lg in o.items():
            outs.setdefault(k, []).append(lg.argmax(-1))
    for k, v in outs.items():
        accs[k] = round(float((torch.cat(v).numpy() == d["attr"][j, int(k.split("_")[-1])]).mean()), 4)
    return accs


def load_vlm(path=CKPT / "vlm_pretrained.pt"):
    m = VLMLite()
    m.load_state_dict(torch.load(path, weights_only=False)["state"])
    return m


# ----------------------------------------------------------------------------------------------- crossing models
def make_model(kind, cues="all", pose=0, pretrained=True):
    if kind == "glance":
        return GlanceLite(load_vlm(), cue_list(cues), r=4, alpha=8.0, freeze=True)
    if kind == "scratch":
        return GlanceLite(VLMLite(), CUES, freeze=False)
    if kind == "geo":
        return TrEPLite(c_in=5 + (6 if pose else 0))
    raise ValueError(kind)


def forward(m, kind, d, j, pose=0):
    if kind == "geo":
        x = d["geo"][j] if not pose else np.concatenate([d["geo"][j], d["pose"][j]], -1)
        return m(T(x))
    return m(img_t(d, j), T(d["speed"][j]))


@torch.no_grad()
def predict(m, kind, d, pose=0, bs=256):
    m.eval()
    out = [torch.sigmoid(forward(m, kind, d, j, pose)) for j in batches(len(d["y"]), bs)]
    return torch.cat(out).numpy()


def subsample(d, frac, seed=100):
    """Keep a fraction of the training PEDESTRIANS (all their windows)."""
    tracks = np.unique(d["track"])
    keep = np.random.default_rng(seed).choice(tracks, int(round(frac * len(tracks))), replace=False)
    m = np.isin(d["track"], keep)
    return {k: v[m] for k, v in d.items()}


def run_crossing(a):
    tr, va = load("train"), load("val")
    if a.frac < 1:
        tr = subsample(tr, a.frac)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    m = make_model(a.run, a.cues, a.pose)
    if a.run == "geo":
        x = tr["geo"] if not a.pose else np.concatenate([tr["geo"], tr["pose"]], -1)
        m.set_norm(T(x))
    params = [p for p in m.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in m.parameters())
    lr = dict(glance=3e-3, scratch=2e-3, geo=1e-3)[a.run]
    epochs = a.epochs or dict(glance=8, scratch=14, geo=30)[a.run]
    opt = torch.optim.AdamW(params, lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(tr["y"]) / a.bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    y = torch.as_tensor(tr["y"]).float()
    best, log = (-1, None), []
    for ep in range(epochs):
        m.train()
        t0, tot = time.time(), 0.0
        for j in batches(len(y), a.bs, rng):
            loss = F.binary_cross_entropy_with_logits(forward(m, a.run, tr, j, a.pose), y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
            tot += loss.item() * len(j)
        auc = roc_auc_score(va["y"], predict(m, a.run, va, a.pose))
        log.append(dict(epoch=ep, loss=round(tot / len(y), 4), val_auc=round(auc, 4), sec=round(time.time() - t0, 1)))
        print(json.dumps(log[-1]), flush=True)
        if auc > best[0]:
            best = (auc, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1])
    name = model_name(a)
    torch.save(dict(state=best[1], log=log, args=vars(a), n_train=n_train, n_total=n_total), CKPT / f"{name}.pt")
    print(name, "best val AUC", round(best[0], 4), "trainable", n_train, "of", n_total)


def model_name(a):
    suf = f"_f{int(round(100 * a.frac))}" if a.frac < 1 else ""
    return _model_name(a).replace(f"_s{a.seed}", f"{suf}_s{a.seed}")


def _model_name(a):
    if a.run == "glance":
        return f"glance_{a.cues.replace('-', 'no')}_s{a.seed}"
    if a.run == "geo":
        return f"{'pvim' if a.pose else 'trep'}_s{a.seed}"
    return f"{a.run}_s{a.seed}"


def model_from_ckpt(name):
    ck = torch.load(CKPT / f"{name}.pt", weights_only=False)
    a = ck["args"]
    m = make_model(a["run"], a.get("cues", "all"), a.get("pose", 0))
    m.load_state_dict(ck["state"])
    m.eval()
    return m, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=["data", "pretrain", "glance", "scratch", "geo"])
    ap.add_argument("--cues", default="all")
    ap.add_argument("--pose", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--split", default="")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training pedestrians (low-label runs)")
    a = ap.parse_args()
    torch.set_num_threads(1 if a.run != "pretrain" else 2)
    DATA.mkdir(exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    if a.run == "data":
        for split in ([a.split] if a.split else SIZES):
            n, mode, seed = SIZES[split]
            t0 = time.time()
            d = generate(n, mode, seed)
            np.savez(DATA / f"{split}.npz", **d)
            print(split, len(d["y"]), "windows", f"crossers {d['y'].mean():.2f}", f"{time.time() - t0:.0f}s", flush=True)
    elif a.run == "pretrain":
        a.epochs = a.epochs or 10
        run_pretrain(a)
    else:
        run_crossing(a)


if __name__ == "__main__":
    main()
