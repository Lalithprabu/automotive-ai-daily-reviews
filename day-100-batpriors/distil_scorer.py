"""EXTENSION (not in the paper's abstract): distil the toy PDM score into a per-candidate scorer on top of a frozen
BATPriors (bat_full). Targets = rule-based sub-scores of the model's own 36 refined candidates on training scenes.

    python distil_scorer.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from batpriors.models import PDMSScorer
from batpriors.scenes import scene_at, score
from evaluate import load
from train import ROOT, load_split, tensors

N_TRAIN, EPOCHS = 8000, 4


@torch.no_grad()
def features(m, D, idx, bs=256):
    H, C = [], []
    for i in range(0, len(idx), bs):
        o = m(*tensors(D, idx[i:i + bs]))
        H.append(o["cand_hidden"])
        C.append(o["cands"].numpy())
    return torch.cat(H), np.concatenate(C)


def targets(D, idx, cands):
    Y = np.zeros((len(idx), cands.shape[1], 5), np.float32)
    for j, i in enumerate(idx):
        s = score(cands[j], scene_at(D, i))
        Y[j] = np.stack([s["nc"], s["dac"], s["ttc"], s["comf"], s["ep"]], -1)
    return torch.from_numpy(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    t0 = time.time()
    tr = load_split("train")
    m = load("bat_full", a.seed)
    idx = np.random.default_rng(a.seed).permutation(len(tr["label"]))[:N_TRAIN]
    H, cands = features(m, tr, idx)
    Y = targets(tr, idx, cands)
    sc = PDMSScorer(H.shape[-1])
    opt = torch.optim.AdamW(sc.parameters(), 1e-3, weight_decay=1e-4)
    log = []
    for ep in range(EPOCHS):
        perm = torch.randperm(len(idx))
        tot = 0.0
        for b in range(0, len(idx), 64):
            j = perm[b:b + 64]
            loss = F.binary_cross_entropy_with_logits(sc(H[j]), Y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(j)
        log.append(dict(epoch=ep, bce=tot / len(idx), sec=time.time() - t0))
        print(log[-1], flush=True)
    torch.save(sc.state_dict(), ROOT / f"results/ckpt/scorer_s{a.seed}.pt")
    json.dump(dict(seed=a.seed, n_scenes=N_TRAIN, log=log, target_mean=Y.mean((0, 1)).tolist()),
              open(ROOT / f"results/logs/scorer_s{a.seed}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
