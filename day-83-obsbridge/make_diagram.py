"""assets/architecture.png - block diagram of the ObsBridge-style pipeline vs the clean-trained baseline."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent


def box(ax, x, y, w, h, t, fc, ec="#333", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, c="#444", ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=c, lw=1.3, ls=ls))


fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")
ax.text(0.2, 5.9, "ObsBridge-style forecaster (toy re-implementation from the abstract of arXiv 2611.32447)", fontsize=12, weight="bold")
box(ax, 0.2, 3.6, 2.0, 1.4, "raw ego-view detections\n(t0-frame xy, per-step\nego xy, bearing, 1/depth,\nvisibility) 8 steps", "#eeeeee")
box(ax, 2.7, 3.9, 1.8, 0.8, "FROZEN estimator\n(BiGRU)", "#d9d9d9")
box(ax, 2.7, 2.5, 1.8, 0.8, "clean teacher history\n(training only)", "#e3f2e3")
box(ax, 5.0, 3.1, 1.9, 1.2, "agent-wise curriculum\np(estimated) 0 -> 1\n(10% -> 60% of steps)", "#fff2cc")
box(ax, 7.3, 3.5, 1.6, 0.8, "motion encoder\nMLP -> m", "#dbe8f7")
box(ax, 7.3, 1.6, 1.6, 1.1, "observation\nevidence MLP -> o\n(raw, re-centred)", "#dbe8f7")
box(ax, 9.3, 2.6, 1.6, 1.4, "residual geometry\nadapter\nm + g(m,o)·W o\n(W zero-init)", "#f8d7c4")
box(ax, 11.2, 3.7, 1.6, 0.9, "social attention\n2 layers over agents", "#e5dbf5")
box(ax, 11.2, 1.9, 1.6, 1.2, "flow head\nv(x_t, t | c)\n10 Euler steps\n20 samples", "#e5dbf5")
arrow(ax, (2.2, 4.3), (2.7, 4.3)); arrow(ax, (4.5, 4.3), (5.0, 3.9)); arrow(ax, (4.5, 2.9), (5.0, 3.4))
arrow(ax, (6.9, 3.8), (7.3, 3.9)); arrow(ax, (8.9, 3.9), (9.3, 3.5)); arrow(ax, (8.9, 2.2), (9.3, 2.9))
ax.plot([1.2, 1.2, 6.0], [3.6, 2.1, 2.1], color="#c0504d", ls="--", lw=1.3)
arrow(ax, (6.0, 2.1), (7.3, 2.1), c="#c0504d", ls="--")
arrow(ax, (10.9, 3.4), (11.2, 4.0)); arrow(ax, (12.0, 3.7), (12.0, 3.1))
ax.text(1.4, 1.85, "raw evidence bypasses the estimator", color="#c0504d", fontsize=8.5)
box(ax, 11.2, 0.5, 1.6, 0.9, "20 futures (4.8 s)\nminADE / minFDE@20", "#e3f2e3")
arrow(ax, (12.0, 1.9), (12.0, 1.4))
ax.text(0.2, 1.15, "Baseline (impute, then forecast): the same network, no adapter, trained only on CLEAN histories,\n"
        "then given the estimator's recovered history at test time. Every row in the results table sees the recovered history.",
        fontsize=9, color="#555")
ax.text(0.2, 0.35, "Ablations: trained on estimated history from step 0 | + curriculum | + adapter only | both (ObsBridge-style).",
        fontsize=9, color="#555")
fig.savefig(ROOT / "assets/architecture.png", dpi=130, bbox_inches="tight")
print("assets/architecture.png")
