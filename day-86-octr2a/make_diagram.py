"""assets/architecture.png: the IPM baseline vs the OCTR2A cascade (matplotlib)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BG, TXT, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
RED, BLUE, GRN, ORG = "#f05050", "#28aaff", "#5ae65a", "#ffb347"


def box(ax, x, y, w, h, text, col, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=BG, ec=col, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=TXT, fontsize=fs)


def arrow(ax, a, b, col):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=col, lw=1.4))


def main():
    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(0.2, 5.3, "Day 86 - OCTR2A: opposite-corner RGB cameras -> BEV trajectories -> forecasts", color=TXT,
            fontsize=13, weight="bold")
    # shared front end
    box(ax, 0.2, 2.9, 1.6, 0.8, "camera A\n(SW corner)", DIM)
    box(ax, 0.2, 1.6, 1.6, 0.8, "camera B\n(NE corner)", DIM)
    box(ax, 2.2, 2.25, 1.7, 1.1, "per-view\n2-D detection\n+ tracking", DIM)
    box(ax, 4.3, 2.25, 1.7, 1.1, "cross-camera\nmatching\n(Hungarian)", DIM)
    for y in (3.3, 2.0):
        arrow(ax, (1.8, y), (2.2, 2.8), DIM)
    arrow(ax, (3.9, 2.8), (4.3, 2.8), DIM)
    # baseline
    ax.text(6.4, 4.75, "OLD WAY", color=RED, fontsize=10, weight="bold")
    box(ax, 6.4, 3.9, 2.2, 0.75, "IPM: box bottom -> ground\n(+ class-size shift), average", RED, 8.5)
    box(ax, 9.0, 3.9, 1.8, 0.75, "constant\nvelocity", RED)
    arrow(ax, (6.0, 3.1), (6.4, 4.2), RED)
    arrow(ax, (8.6, 4.27), (9.0, 4.27), RED)
    # OCTR2A
    ax.text(6.4, 1.9, "OCTR2A (as I rebuilt it)", color=BLUE, fontsize=10, weight="bold")
    box(ax, 6.4, 0.55, 2.2, 1.2, "Transformer BEV projector\n[BEV query | view A | view B]\nmissing view = masked\n"
        "out = IPM prior + residual", BLUE, 8)
    box(ax, 9.0, 0.55, 1.8, 1.2, "GRU forecaster\n12 frames -> 12\n(1.2 s -> 1.2 s)", BLUE, 8.5)
    arrow(ax, (6.0, 2.5), (6.4, 1.3), BLUE)
    arrow(ax, (8.6, 1.15), (9.0, 1.15), BLUE)
    box(ax, 11.2, 0.55, 1.6, 1.2, "BEV track\n+ forecast", GRN)
    box(ax, 11.2, 3.9, 1.6, 0.75, "BEV track\n+ forecast", GRN)
    arrow(ax, (10.8, 1.15), (11.2, 1.15), BLUE)
    arrow(ax, (10.8, 4.27), (11.2, 4.27), RED)
    ax.text(6.4, 0.18, "Stage 1 loss: soft multi-scale overlap  1 - mean_s exp(-d^2 / 8s^2),  s = 0.25 ... 4 m",
            color=ORG, fontsize=8.5)
    ax.text(6.4, 2.95, "Stage 2 trained in CASCADE on the frozen projector's tracks (not on clean GT)",
            color=ORG, fontsize=8.5)
    out = Path(__file__).resolve().parent / "assets/architecture.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, facecolor=BG, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
