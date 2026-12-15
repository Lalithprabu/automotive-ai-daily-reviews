"""assets/architecture.png: training data, joint predictor-planner, the two filters and the contingency branch."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
BG, FG, DIM = "#16181c", "#e8e8e8", "#9aa0a6"
C = dict(data="#4c7bd9", model="#2f9e8f", filt="#d9a441", bad="#d9534f", ok="#5cb85c")


def box(ax, x, y, w, h, text, col, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col + "33", ec=col, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=FG, fontsize=fs, wrap=True)


def arrow(ax, a, b, col=DIM, txt=None, dy=0.12):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=col, lw=1.4))
    if txt:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, txt, ha="center", color=DIM, fontsize=8)


def main():
    fig, ax = plt.subplots(figsize=(14.4, 5.6), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(0.2, 5.3, "OOD-aware joint prediction & planning (toy of arXiv 2612.15629)", color=FG, fontsize=13, weight="bold")
    # training data
    box(ax, 0.2, 3.7, 2.4, 1.0, "REAL logs\n(polite cut-ins,\nmild braking)", C["data"])
    box(ax, 0.2, 2.3, 2.4, 1.1, "COUNTERFACTUALS\nStackelberg: ego (leader)\nannounces plan, neighbour\n(follower) best-responds", C["data"], 8.5)
    ax.text(0.25, 2.05, "paper adds diffusion sampling (omitted here)", color=DIM, fontsize=7.5)
    box(ax, 3.2, 3.0, 2.4, 1.4, "JOINT PREDICTOR\nhistory (3 cars x 2 s)\n-> MLP trunk -> K = 6 modes:\nego plan + lead + neighbour", C["model"], 8.8)
    arrow(ax, (2.6, 4.2), (3.2, 3.9))
    arrow(ax, (2.6, 2.85), (3.2, 3.3))
    ax.text(3.25, 2.75, "trained on real + CF", color=DIM, fontsize=8)
    box(ax, 6.2, 3.0, 1.8, 1.4, "K joint\ncandidates\n(sorted by\nprobability)", C["model"])
    arrow(ax, (5.6, 3.7), (6.2, 3.7))
    box(ax, 8.6, 3.9, 2.2, 0.95, "CONTRASTIVE score\ncos(f(history), g(candidate))\n>= tau_c ?", C["filt"], 8.5)
    box(ax, 8.6, 2.6, 2.2, 0.95, "RECONSTRUCTION error\nanchor AE fitted on\nREAL futures  <= tau_r ?", C["filt"], 8.5)
    arrow(ax, (8.0, 3.9), (8.6, 4.35))
    arrow(ax, (8.0, 3.4), (8.6, 3.05))
    box(ax, 11.25, 3.3, 1.0, 0.8, "both\npass?", C["filt"], 9)
    arrow(ax, (10.8, 4.35), (11.25, 3.95))
    arrow(ax, (10.8, 3.05), (11.25, 3.45))
    box(ax, 12.7, 4.0, 1.6, 0.85, "yes: execute the\nfirst (most likely)\npassing candidate", C["ok"], 8.3)
    box(ax, 12.7, 2.5, 1.6, 0.95, "no candidate\npasses -> CONTIN-\nGENCY -6 m/s^2", C["bad"], 8.3)
    arrow(ax, (12.25, 3.85), (12.7, 4.3), C["ok"])
    arrow(ax, (12.25, 3.55), (12.7, 3.05), C["bad"])
    ax.text(8.6, 2.2, "thresholds: 2 % rejection each on real validation windows", color=DIM, fontsize=8)
    # closed loop
    box(ax, 3.2, 0.5, 11.1, 1.0, "CLOSED LOOP (10 Hz, replan every 0.5 s): ID traffic | adversarial cut-ins | OOD emergency brake | OOD fast-benign\n"
        "success = no collision, no unnecessary stop, progress >= 80 % of a privileged expert", "#777777", 9)
    arrow(ax, (13.5, 2.5), (13.5, 1.5))
    box(ax, 0.2, 0.5, 2.4, 1.0, "what both filters see:\ncandidate minus constant-\nvelocity extrapolation", "#777777", 8.5)
    fig.savefig(ROOT / "assets/architecture.png", facecolor=BG, bbox_inches="tight")


if __name__ == "__main__":
    (ROOT / "assets").mkdir(exist_ok=True)
    main()
