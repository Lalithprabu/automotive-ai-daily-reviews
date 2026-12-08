"""assets/architecture.png: UniCORN (paper) and the toy's mapping, as a block diagram."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
C = dict(vis="#3b82c4", sgi="#c04ba8", llm="#8a63d2", out="#2f9e6e", base="#6b7280")

fig, ax = plt.subplots(figsize=(14, 6.6), dpi=150)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.6)
ax.axis("off")


def box(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=col, ec="none", alpha=0.9))
    ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", color="white", fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.62, sub, ha="center", va="top", color="white", fontsize=8.2, linespacing=1.35)


def arrow(a, b, col=FG, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, color=col, lw=1.4, ls=ls))


ax.text(0.2, 6.5, "UniCORN: one model forecasts 4D occupancy AND answers future-oriented questions (arXiv 2612.05416)",
        color=FG, fontsize=13, weight="bold", va="top")
ax.text(0.2, 6.08, "box titles and first lines: the paper; 'toy:' lines: this repo's CPU-sized stand-in", color=DIM, fontsize=9, va="top")

box(0.2, 2.6, 2.2, 2.3, "Multi-view history", "6 cameras, past frames\n\ntoy: 4 keyframes (1.5 s)\nray-cast + depth-smeared\nBEV evidence, 5 ch", C["vis"])
box(2.8, 2.6, 2.3, 2.3, "Lift + temporal fusion", "voxels aligned to the\ncurrent ego frame\n\ntoy: conv stem per frame,\nframes stacked, ResBlock\n-> F 24x24, 144 tokens", C["vis"])
box(5.5, 3.6, 2.6, 1.9, "Semantic-guided\ninteraction", "\ntext scores tokens -> top-k\ncross-attn restores context\ntoy: k = 36 of 144", C["sgi"])
box(5.5, 0.6, 2.6, 1.7, "Question / task text", "\"In 2.0 s will a vehicle be\nin the front-left near zone?\"\ntoy: 5 tokens | OCC", C["base"])
box(8.6, 2.6, 2.2, 2.3, "Shared LLM", "7B in the paper\n\ntoy: 3-layer Transformer\n[visual ; text ; ANS]", C["llm"])
box(11.3, 3.75, 2.5, 1.55, "Answer (+ CoT)", "TE / SE / TC / Behavior\ntoy: 8-way masked head", C["out"])
box(11.3, 1.2, 2.5, 2.1, "Future occupancy\n+ flow", "\nLLM features projected\nback to voxels: refine\ntoy: 5 frames x GMO/GSO", C["out"])

arrow((2.4, 3.75), (2.8, 3.75))
arrow((5.1, 4.2), (5.5, 4.45))
arrow((6.8, 2.3), (6.8, 3.6))
arrow((8.1, 4.45), (8.6, 4.1))
arrow((8.1, 1.45), (9.3, 2.6), col=DIM)
arrow((10.8, 4.2), (11.3, 4.45))
arrow((10.8, 3.0), (11.3, 2.6))
arrow((5.1, 3.0), (11.3, 1.6), col=DIM, ls="--")
ax.text(8.75, 1.25, "BEV features -> occupancy head\n(dashed; OCFNet-style path)", color=DIM, fontsize=8)
ax.text(0.2, 0.25, "Ablations in the repo: Occ.-only, QA-only, w/o Interaction (text-agnostic 2x2 pooled tokens), "
        "no LLM refinement (OCFNet-lite), current frame only (no 4D).", color=DIM, fontsize=8.5)
plt.savefig("assets/architecture.png", facecolor=BG, bbox_inches="tight")
print("saved assets/architecture.png")
