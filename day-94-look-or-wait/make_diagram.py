"""assets/architecture.png: the Look-or-Wait loop (toy)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from train import ROOT

fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.2)
ax.axis("off")
fig.patch.set_facecolor("#16181c")


def box(x, y, w, h, txt, fc, ec="#dddddd", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", color="white", fontsize=fs)


def arr(a, b, col="#bbbbbb", txt=None, dy=0.12):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=col, lw=1.4))
    if txt:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, txt, ha="center", color=col, fontsize=8)


box(0.2, 3.3, 1.7, 1.2, "FRONT camera\n(always on)\n|theta|<=35 deg, 45 m", "#7a4a12")
box(0.2, 1.6, 1.7, 1.2, "tele 120 m\nleft / right side\n(OFF by default)", "#2c5a2c")
box(2.4, 2.6, 2.0, 1.6, "Scene encoder\nego + map + sensor flags\n+ perceived agents\n(Transformer)", "#2b3b55")
box(4.9, 2.6, 2.2, 1.6, "Stochastic planner\nVLA-lite: 12 AR tokens\nTruncDiff-lite: anchors +\n2-step denoise", "#3b2b55")
box(7.6, 3.5, 2.0, 1.0, "half A (8 samples)\ndispersion D", "#5a4b10")
box(7.6, 2.2, 2.0, 1.0, "half B (8 samples)\nmedoid = plan", "#5a1f55")
box(10.2, 3.5, 2.6, 1.0, "D > tau (val. 30 %) ?\nLOOK: cameras ON, replan\nor WAIT: defer", "#2c5a2c")
box(10.2, 2.2, 2.6, 1.0, "D <= tau:\nexecute front-only plan", "#444444")
arr((1.9, 3.9), (2.4, 3.6))
arr((1.9, 2.2), (2.4, 3.0), "#78c878", "only if LOOK", dy=-0.35)
arr((4.4, 3.4), (4.9, 3.4))
arr((7.1, 3.7), (7.6, 4.0))
arr((7.1, 3.1), (7.6, 2.7))
arr((9.6, 4.0), (10.2, 4.0))
arr((9.6, 2.7), (10.2, 2.7))
ax.add_patch(FancyArrowPatch((11.5, 3.5), (1.05, 1.55), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>",
                             mutation_scale=12, color="#78c878", lw=1.3, ls="--"))
ax.text(6.5, 0.55, "split-half: dispersion never sees the samples it is scored against  ->  no order-statistics artefact",
        ha="center", color="#cccccc", fontsize=9)
ax.text(6.5, 4.95, "Look or Wait (toy of arXiv 2612.04672): the planner's own sampling dispersion gates sensor "
        "acquisition", ha="center", color="white", fontsize=11, weight="bold")
fig.savefig(ROOT / "assets/architecture.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
print("saved")
