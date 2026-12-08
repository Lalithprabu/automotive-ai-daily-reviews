"""GLANCE-LT's evaluation protocol (supplementary C.1), ported.

For every TTE: split the test windows into two halves stratified by the label; on the first half choose the
threshold theta in 0.05:0.025:0.95 (and, for a fusion, beta in 0:0.05:1) that maximises F1, ties -> smallest beta,
then smallest theta; score the other half with these values. Repeat for split seeds 0..19 and report the mean AUC,
F1 and accuracy over the 20 scored halves.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

THETAS = np.round(np.arange(0.05, 0.95 + 1e-9, 0.025), 4)
BETAS = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 4)


def f1_at(y, s, th):
    p = s >= th
    tp = (p & (y == 1)).sum()
    fp = (p & (y == 0)).sum()
    fn = (~p & (y == 1)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _best(y, s):
    """Best theta on one half: vectorised over THETAS. Returns (f1, theta)."""
    P = s[None, :] >= THETAS[:, None]                       # (n_theta, n)
    tp = (P & (y[None] == 1)).sum(1)
    fp = (P & (y[None] == 0)).sum(1)
    fn = (~P & (y[None] == 1)).sum(1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    i = int(np.argmax(f1))                                   # first max = smallest theta
    return f1[i], THETAS[i]


def stratified_halves(y, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros(len(y), bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        a[idx[: len(idx) // 2]] = True
    return a                                                 # True = tuning half


def evaluate(y, s_a, s_b=None, n_splits=20):
    """y (n,), s_a scores in [0, 1]; s_b optional second stream for a fusion beta*s_a + (1-beta)*s_b.
    Returns dict of mean / sd AUC, F1, Acc over the 20 scored halves and the chosen betas."""
    y = np.asarray(y).astype(int)
    out = {"AUC": [], "F1": [], "Acc": [], "beta": [], "theta": []}
    for seed in range(n_splits):
        tune = stratified_halves(y, seed)
        best = (-1, None, None)
        for beta in (BETAS if s_b is not None else [1.0]):
            s = s_a if s_b is None else beta * s_a + (1 - beta) * s_b
            f1, th = _best(y[tune], s[tune])
            if f1 > best[0] + 1e-12:                         # strict: ties keep the smaller beta
                best = (f1, beta, th)
        _, beta, th = best
        s = s_a if s_b is None else beta * s_a + (1 - beta) * s_b
        ys, ss = y[~tune], s[~tune]
        out["AUC"].append(roc_auc_score(ys, ss))
        out["F1"].append(f1_at(ys, ss, th))
        out["Acc"].append(float(((ss >= th) == (ys == 1)).mean()))
        out["beta"].append(beta)
        out["theta"].append(th)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}
