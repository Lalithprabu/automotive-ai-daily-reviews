"""assets/architecture.png: the toy pipeline (my diagram, not the paper's figure)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent


def box(ax, x, y, w, h, text, fc, ec="#333333", fs=8.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, a, b, col="#444444"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=col, lw=1.3))


fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
ax.set_xlim(0, 13.3)
ax.set_ylim(0, 5.2)
ax.axis("off")
ax.text(6.5, 5.0, "Toy scene-level conformal BEV boxes (after arXiv 2612.12332; my construction)", ha="center", fontsize=12, weight="bold")
box(ax, 0.1, 2.5, 2.1, 1.1, "LiDAR returns of\none object (<= 64 pts,\nproposal frame)\n+ range, bearing, class", "#e8eef7")
box(ax, 2.5, 2.5, 2.0, 1.1, "PointNet refiner\nshared MLP -> masked\nmax + mean pool -> MLP", "#dbe7f5")
box(ax, 4.9, 3.25, 2.0, 0.8, "refined box\n(x, y, l, w, yaw)", "#d6f0f7")
box(ax, 4.9, 2.05, 2.0, 0.8, "per-axis scales\n(sigma_long, sigma_lat)\n= learned 90 % quantile", "#fde9cf")
box(ax, 7.2, 2.5, 2.3, 1.1, "score per object\ns = max(e_long / sigma_long,\ne_lat / sigma_lat)", "#f3f3f3")
box(ax, 9.8, 3.4, 3.3, 1.0, "OBJECT-level CP (baseline)\nq = 90 % quantile of all object scores\n-> 90 % of objects, on average", "#ffe3c4")
box(ax, 9.8, 1.85, 3.3, 1.3, "SCENE-level CP\nS_j = ceil(0.9 n_j)-th score of scene j\nq = ceil((J+1)0.9)-th smallest S_j\n-> P(>= 90 % of a scene covered) >= 90 %", "#d7f2d7")
box(ax, 7.2, 0.35, 5.9, 1.1, "expanded box: half-length + q * sigma_long, half-width + q * sigma_lat\n"
    "per-axis: long boxes grow mostly along their length\nunscaled: one margin in metres for every object and axis", "#eeeeee", fs=8.5)
arrow(ax, (2.2, 3.05), (2.5, 3.05))
arrow(ax, (4.5, 3.25), (4.9, 3.6))
arrow(ax, (4.5, 2.85), (4.9, 2.45))
arrow(ax, (6.9, 3.6), (7.2, 3.2))
arrow(ax, (6.9, 2.45), (7.2, 2.85))
arrow(ax, (9.5, 3.2), (9.8, 3.8))
arrow(ax, (9.5, 2.9), (9.8, 2.5))
arrow(ax, (11.4, 1.85), (11.4, 1.45))
ax.text(0.2, 1.6, "Why the scene matters: weather and a shared sensor bias\nhit every object of a scene at once, so misses cluster.\n"
        "Object-level CP is right on average, wrong in bad scenes.", fontsize=8.5, color="#a33")
ax.text(0.2, 0.5, "e_long, e_lat = how far the TRUE box sticks out of the\npredicted box along / across its heading (metres)", fontsize=8.5, color="#333")
fig.savefig(ROOT / "assets/architecture.png", bbox_inches="tight")
print("saved")
