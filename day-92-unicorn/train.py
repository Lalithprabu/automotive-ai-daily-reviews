"""Data generation and training for the toy UniCORN.

    python train.py --run data                                  # train / val / test scenes (~4 min on 2 CPUs)
    python train.py --run train --variant full --seed 0         # joint occupancy + QA (the paper's model)
    variants: full | occonly | qaonly | nointer | base | nohist
        full     semantic-guided interaction, LLM refines occupancy, joint losses
        occonly  same network, occupancy loss only           (paper ablation "Occ.-only")
        qaonly   same network, QA loss only                  (paper ablation "QA-only")
        nointer  text-agnostic 2x2 pooled tokens             (paper ablation "w/o Interaction")
        base     occupancy head without LLM refinement, occupancy loss only (an OCFNet-like forecaster)
        nohist   full model fed the current frame only (history zeroed): a 3D VLM without 4D input
        fullqa025  full model with the QA loss weighted 0.25 (sensitivity check on the task balance)
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from unicorn.models import UniCORNLite, occ_loss
from unicorn.qa import QLEN, TYPES, make_questions
from unicorn.sim import make_scene, sample

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CKPT = ROOT / "results/ckpt"
SPLITS = {"train": (6000, 1000), "val": (500, 2000), "test": (1500, 3000)}      # n scenes, seed offset
VARIANTS = {
    "full": dict(interaction="sgi", llm_occ=True, w_occ=1.0, w_qa=1.0, hist=True),
    "occonly": dict(interaction="sgi", llm_occ=True, w_occ=1.0, w_qa=0.0, hist=True),
    "qaonly": dict(interaction="sgi", llm_occ=True, w_occ=0.0, w_qa=1.0, hist=True),
    "nointer": dict(interaction="pool", llm_occ=True, w_occ=1.0, w_qa=1.0, hist=True),
    "base": dict(interaction="sgi", llm_occ=False, w_occ=1.0, w_qa=0.0, hist=True),
    "nohist": dict(interaction="sgi", llm_occ=True, w_occ=1.0, w_qa=1.0, hist=False),
    "fullqa025": dict(interaction="sgi", llm_occ=True, w_occ=1.0, w_qa=0.25, hist=True),
}


def T(x):
    return torch.as_tensor(np.asarray(x))


def _gen(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sc = make_scene(rng)
        d = sample(sc, 0.0, rng)
        qs = make_questions(d["states"], rng)
        qt = np.full((4, QLEN), 0, np.int64)
        qa = np.full(4, -1, np.int64)
        qy = np.full(4, -1, np.int64)
        for typ, tok, ans in qs:
            j = TYPES.index(typ)
            qt[j], qa[j], qy[j] = tok, ans, j
        out.append((d["obs"], d["gmo"], d["gso"], d["flow"], qt, qa, qy, sc["ve"], sc["Y0"] is not None))
    return out


def make_data():
    DATA.mkdir(exist_ok=True)
    for split, (n, off) in SPLITS.items():
        t = time.time()
        chunks = [(off * 1000 + i, 100) for i in range(n // 100)]
        with Pool(2) as p:
            res = [r for part in p.map(_gen, chunks) for r in part]
        cols = list(zip(*res))
        np.savez(DATA / f"{split}.npz", obs=np.stack(cols[0]), gmo=np.stack(cols[1]), gso=np.stack(cols[2]),
                 flow=np.stack(cols[3]), q_tok=np.stack(cols[4]), q_ans=np.stack(cols[5]),
                 q_type=np.stack(cols[6]), ve=np.array(cols[7]), inter=np.array(cols[8]))
        print(split, n, f"{time.time() - t:.0f}s", flush=True)


def load(split, frac=1.0):
    z = np.load(DATA / f"{split}.npz")
    d = {k: z[k] for k in z.files}
    if frac < 1:
        n = int(len(d["obs"]) * frac)
        d = {k: v[:n] for k, v in d.items()}
    return d


def pick_questions(d, idx, rng):
    """One answerable question per scene (random type among those available)."""
    qy = d["q_type"][idx]                                                    # (b, 4)
    ok = qy >= 0
    j = np.array([rng.choice(np.nonzero(o)[0]) for o in ok])
    return d["q_tok"][idx, j], d["q_ans"][idx, j], qy[np.arange(len(idx)), j]


def prep_obs(obs, hist=True):
    x = T(obs).float()
    if not hist:
        x = x.clone()
        x[:, :-1] = 0
    return x


def build(variant, **kw):
    v = VARIANTS[variant]
    return UniCORNLite(interaction=v["interaction"], llm_occ=v["llm_occ"], **kw)


def model_from_ckpt(name):
    ck = torch.load(CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
    m = build(ck["variant"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


@torch.no_grad()
def quick_val(m, d, v, n=500):
    """Validation: GMO avg future IoU (if trained for occupancy) + QA accuracy (if trained for QA)."""
    m.eval()
    rng = np.random.default_rng(0)
    inter = uni = 0.0
    corr = tot = 0
    for i in range(0, min(n, len(d["obs"])), 100):
        idx = np.arange(i, min(i + 100, n))
        q, a, y = pick_questions(d, idx, rng)
        out = m(prep_obs(d["obs"][idx], v["hist"]), T(q), T(y), occ=v["w_occ"] > 0)
        if v["w_occ"] > 0:
            p = out["occ"][:, 1:, 0] > 0
            g = T(d["gmo"][idx][:, 1:])
            inter += (p & g).sum().item()
            uni += (p | g).sum().item()
        corr += (out["ans"].argmax(1) == T(a)).sum().item()
        tot += len(idx)
    m.train()
    iou = inter / max(uni, 1)
    acc = corr / tot
    return iou, acc


def train(variant, seed, epochs, bs=32, lr=2e-3, frac=1.0, tag=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    v = VARIANTS[variant]
    tr, va = load("train", frac), load("val")
    m = build(variant)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    n = len(tr["obs"])
    steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    name = f"{variant}{tag}_s{seed}"
    log = open(ROOT / f"results/logs/{name}.log", "w")
    best, best_state, t0 = -1, None, time.time()
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = dict(occ=0.0, flow=0.0, qa=0.0)
        for b in range(n // bs):
            idx = np.sort(perm[b * bs:(b + 1) * bs])
            q, a, y = pick_questions(tr, idx, rng)
            obs = prep_obs(tr["obs"][idx], v["hist"])
            out = m(obs, T(q) if v["w_qa"] > 0 else None, T(y), occ=v["w_occ"] > 0)
            loss = 0.0
            if v["w_occ"] > 0:
                lo, a_occ, a_flow = occ_loss(out, T(tr["gmo"][idx]), T(tr["gso"][idx]), T(tr["flow"][idx]).float())
                loss = loss + v["w_occ"] * lo
                tot["occ"] += a_occ
                tot["flow"] += a_flow
            if v["w_qa"] > 0:
                lq = F.cross_entropy(out["ans"], T(a))
                loss = loss + v["w_qa"] * lq
                tot["qa"] += lq.item()
            if not torch.isfinite(loss):                                       # guard (never triggered after the gate fix)
                print(name, "non-finite loss, step skipped", flush=True)
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        iou, acc = quick_val(m, va, v)
        score = (iou if v["w_occ"] > 0 else 0) + (acc if v["w_qa"] > 0 else 0)
        msg = (f"ep {ep} loss occ {tot['occ'] / (n // bs):.4f} flow {tot['flow'] / (n // bs):.3f} "
               f"qa {tot['qa'] / (n // bs):.3f} | val GMO avg-future IoU {iou:.4f} QA acc {acc:.4f} "
               f"| {time.time() - t0:.0f}s")
        print(name, msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if score > best:
            best, best_state = score, {k: x.clone() for k, x in m.state_dict().items()}
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, variant=variant, seed=seed, epochs=epochs, frac=frac,
                    n_params=sum(p.numel() for p in m.parameters())), CKPT / f"{name}.pt")
    log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="train", choices=["data", "train"])
    ap.add_argument("--variant", default="full", choices=list(VARIANTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.run == "data":
        make_data()
    else:
        train(a.variant, a.seed, a.epochs, frac=a.frac, tag="" if a.frac == 1 else f"_f{int(a.frac * 100)}")
