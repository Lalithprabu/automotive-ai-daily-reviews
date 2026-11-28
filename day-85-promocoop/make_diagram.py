"""assets/architecture.png: the baseline (one network regresses 6 trajectories) vs the ProMo-CoOp pipeline."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent
BG, FG, DIM = "#16181d", "#e6e6e6", "#9aa0a6"
RED, BLUE, ORANGE, GREEN = "#f05050", "#28aaff", "#ffa028", "#5ae65a"


def box(ax, x, y, w, h, text, col, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=BG, ec=col, lw=1.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=FG, fontsize=fs, wrap=True)


def arrow(ax, a, b, col=DIM):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=col, lw=1.4))


def main():
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.2, 5.9, "OLD: one neural network regresses K trajectories", color=RED, fontsize=11, weight="bold")
    box(ax, 0.2, 4.6, 2.3, 0.9, "history (2 s) +\nposition + signal\n+ leader", DIM)
    box(ax, 3.1, 4.6, 2.6, 0.9, "MLP / Transformer\nwinner-takes-all", RED)
    box(ax, 6.3, 4.6, 2.6, 0.9, "6 trajectories +\nprobabilities", RED)
    box(ax, 9.5, 4.6, 3.3, 0.9, "rules only as well as\nthe data taught them;\nno guarantee", RED, 8.5)
    for a, b in (((2.5, 5.05), (3.1, 5.05)), ((5.7, 5.05), (6.3, 5.05)), ((8.9, 5.05), (9.5, 5.05))):
        arrow(ax, a, b, RED)
    ax.text(0.2, 3.9, "NEW: ProMo-CoOp - probabilistic modes + constrained optimisation", color=BLUE, fontsize=11,
            weight="bold")
    box(ax, 0.2, 2.4, 2.3, 1.1, "history (2 s) +\nposition + signal\n+ leader", DIM)
    box(ax, 3.1, 2.4, 2.6, 1.1, "GMM over\n[history, future]\np(k | h), E[f | h, k]", BLUE)
    box(ax, 6.3, 2.4, 2.6, 1.1, "one convex QP per mode\nMahalanobis to mode mean\n+ acceleration", BLUE, 8.5)
    box(ax, 9.5, 2.4, 3.3, 1.1, "top-6 trajectories\n(QP optimum per mode,\nGMM probabilities)", BLUE, 8.5)
    for a, b in (((2.5, 2.95), (3.1, 2.95)), ((5.7, 2.95), (6.3, 2.95)), ((8.9, 2.95), (9.5, 2.95))):
        arrow(ax, a, b, BLUE)
    box(ax, 3.1, 0.4, 2.6, 1.2, "Conditional Flow\nMatching: 64 future\nsamples given h", ORANGE)
    box(ax, 6.3, 0.4, 2.6, 1.2, "STL rule\nG[0,T_green] y <= stop line\nP(phi) = share of samples", ORANGE, 8.5)
    box(ax, 9.5, 0.4, 3.3, 1.2, "if P(phi) >= 0.5: add the\nrule as linear bounds in\nevery mode's QP (ADMM)", ORANGE, 8.5)
    arrow(ax, (1.35, 2.4), (3.1, 1.0), ORANGE)
    arrow(ax, (5.7, 1.0), (6.3, 1.0), ORANGE)
    arrow(ax, (8.9, 1.0), (9.5, 1.0), ORANGE)
    arrow(ax, (9.5, 1.45), (8.4, 2.4), ORANGE)
    fig.savefig(ROOT / "assets/architecture.png", facecolor=BG, bbox_inches="tight")
    print("assets/architecture.png")


if __name__ == "__main__":
    main()
