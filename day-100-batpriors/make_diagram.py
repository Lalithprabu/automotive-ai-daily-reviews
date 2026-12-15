"""assets/architecture.png (my diagram of the toy, not the paper's figure) and assets/results_tiles.png (my toy numbers)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from evaluate import VARIANTS
from train import ROOT

INK, MUTED, ACC, GREY, SURF = "#1f2328", "#6a737d", "#0a84c6", "#b8c0c8", "#ffffff"


def box(ax, x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec=INK, lw=1.2))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8, color=INK, wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=INK))


def architecture():
    fig, ax = plt.subplots(figsize=(14, 5.2), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    box(ax, 0.2, 2.0, 1.9, 1.3, "BEV raster", "4 x 36 x 128\n+ ego speed", "#eef1f4")
    box(ax, 2.6, 2.0, 2.1, 1.3, "Scene encoder", "conv stem -> 72 tokens\n4 transformer layers\n(stand-in for the VLM)", "#eef1f4")
    box(ax, 5.2, 3.3, 2.3, 1.4, "9 behaviour queries", "{left, keep, right} x\n{accel, cruise, decel}\nattend to ALL 4 layers", "#d6ecf8")
    box(ax, 8.0, 3.3, 2.2, 1.4, "Prior decoder", "p(behaviour)\n+ 4 scene-conditioned\ncandidates each (36)", "#d6ecf8")
    box(ax, 8.0, 0.5, 2.2, 1.6, "Geometry-aware\nrefiner", "sample local map at 6\nfootprint points per pose\n-> residual + score", "#d6ecf8")
    box(ax, 11.0, 2.0, 2.7, 1.3, "Pick", "argmax log p(b) + log softmax over\nall 36 candidate scores\n-> 6 waypoints, 3 s", "#eef1f4")
    arrow(ax, (2.1, 2.65), (2.6, 2.65))
    arrow(ax, (4.7, 2.9), (5.2, 3.8))
    arrow(ax, (7.5, 4.0), (8.0, 4.0))
    arrow(ax, (9.1, 3.3), (9.1, 2.1))
    arrow(ax, (4.7, 2.3), (8.0, 1.2))
    ax.text(5.0, 1.05, "local map F1 (1 m / cell)", fontsize=8, color=MUTED, rotation=-14)
    arrow(ax, (10.2, 1.3), (11.0, 2.3))
    arrow(ax, (10.2, 4.0), (11.0, 3.0))
    ax.text(0.2, 4.85, "Toy BATPriors (my diagram of this repo's model, not the paper's figure)", fontsize=12, weight="bold", color=INK)
    ax.text(0.2, 0.15, "Training: CE on the demonstrated behaviour + min-of-4 L1 for THAT behaviour's prior and refined candidates "
            "+ CE over all 36 candidate scores. The other 8 queries learn from scenes where they were demonstrated.",
            fontsize=8.5, color=MUTED)
    fig.savefig(ROOT / "assets/architecture.png", bbox_inches="tight", facecolor=SURF)


def tiles():
    S = json.load(open(ROOT / "results/summary.json"))
    V = S["variants"]
    b, r, a = V["bat_full"], V["regress"], V["anchors"]
    fig = plt.figure(figsize=(14, 5.4), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[0.7, 1.6], hspace=0.25, wspace=0.3)
    stats = [(f"{b['pdms'] * 100:.1f}", f"toy PDMS BATPriors\nvs regression {r['pdms'] * 100:.1f}, anchors {a['pdms'] * 100:.1f}"),
             (f"{b['straddle'] * 100:.1f} %", f"plans ending between lanes\nvs regression {r['straddle'] * 100:.1f} %"),
             (f"{b['coverage'] * 100:.0f} %", f"feasible behaviours covered (2 m)\nvs anchors {a['coverage'] * 100:.0f} %, regression {r['coverage'] * 100:.0f} %"),
             (f"{b['fidelity'] * 100:.0f} %", "behaviour-query fidelity\n(top plan of query b does b)")]
    for j, (big, small) in enumerate(stats):
        ax = fig.add_subplot(gs[0, j])
        ax.axis("off")
        ax.text(0.0, 0.62, big, fontsize=26, weight="bold", color=INK, transform=ax.transAxes)
        ax.text(0.0, 0.12, small, fontsize=9.5, color=MUTED, transform=ax.transAxes)
    ax = fig.add_subplot(gs[1, :])
    names = list(V)
    vals = [V[v]["pdms"] * 100 for v in names]
    cols = [ACC if v == "bat_full" else GREY for v in names]
    y = range(len(names))[::-1]
    ax.barh(list(y), vals, color=cols, height=0.62, edgecolor=SURF, linewidth=2)
    lo = min(vals) - 3
    ax.set_xlim(lo, 98)
    for yy, v, n in zip(y, vals, names):
        seeds = " / ".join(f"{x * 100:.1f}" for x in V[n]["per_seed_pdms"])
        ax.text(v + 0.15, yy, f"{v:.1f}  ({seeds})", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels([VARIANTS[n] for n in names], fontsize=9, color=INK)
    ax.set_xlabel("toy PDMS x 100 on 4,000 held-out synthetic scenes (mean of 2 seeds; per seed in brackets)", fontsize=9, color=MUTED)
    ax.axvline(S["reference"]["expert (demonstration)"]["pdms"] * 100, color=MUTED, lw=1, ls="--")
    ax.text(S["reference"]["expert (demonstration)"]["pdms"] * 100, len(names) - 0.55, " expert demo", fontsize=8, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e5e8eb", lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle("Day 100 - BATPriors toy rebuild: MY synthetic-world numbers, not the paper's NAVSIM results", fontsize=12,
                 weight="bold", color=INK, x=0.01, ha="left")
    fig.savefig(ROOT / "assets/results_tiles.png", bbox_inches="tight", facecolor=SURF)


if __name__ == "__main__":
    architecture()
    tiles()
