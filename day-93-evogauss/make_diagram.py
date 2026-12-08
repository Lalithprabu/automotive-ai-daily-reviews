"""assets/architecture.png - EvoGauss-lite vs the dense latent-transition baseline."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
MAG, CY, OR, GR = "#e86ee6", "#38d0e8", "#ffa040", "#9a9a9a"

fig, ax = plt.subplots(figsize=(14, 6.4), dpi=150)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 14)
ax.set_ylim(0, 6.4)
ax.axis("off")


def box(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc="#20232a", ec=col, lw=1.6))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", color=col, fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h - 0.62, sub, ha="center", va="top", color=FG, fontsize=8.2, linespacing=1.35)


def arrow(x0, y0, x1, y1, col=FG, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, color=col, lw=1.4, ls=ls))


ax.text(0.2, 6.15, "EvoGauss-lite (toy of arXiv 2612.00716): evolve the scene's Gaussians, render occupancy", color=FG,
        fontsize=13, weight="bold", va="top")

box(0.2, 3.0, 2.3, 2.5, "Perception", "camera-LiDAR (or camera)\nsemantic 2D Gaussians\n(mean, class, opacity)\n+ 3 history rasters\n(-1 / -0.5 / 0 s)", CY)
box(2.9, 3.0, 2.4, 2.5, "Gaussian tokens", "encoder features sampled\nat each mean (dilated CNN)\n+ 2 kNN EdgeConv layers\nk = 8", CY)
box(5.7, 3.0, 3.1, 2.5, "Recurrent evolution x 6", "m_i = EdgeConv(h, mu)\nh_i = GRU([m_i, f(mu_i), e], h_i)\nmu_i += D(h_i)   alpha_i update\n0.5 s per step -> 3 s", MAG)
box(9.2, 4.05, 2.3, 1.45, "Ego trajectory", "e = GRU(pool h, e)\nego += D_e(e)", MAG)
box(9.2, 2.35, 2.3, 1.5, "Splat renderer", "O_c = 1 - prod(1 - a g_i)\n48 x 48 BEV, 3 classes", MAG)
box(11.9, 2.35, 1.95, 3.15, "Losses", "BCE (occupancy)\n+ Chamfer\n(dynamic classes)\n+ ego L1\n+ LOCAL\nCONSISTENCY", OR)

arrow(2.5, 4.25, 2.9, 4.25)
arrow(5.3, 4.25, 5.7, 4.25)
arrow(8.8, 4.6, 9.2, 4.75)
arrow(8.8, 3.6, 9.2, 3.1)
arrow(11.5, 3.1, 11.9, 3.4)
arrow(11.5, 4.75, 11.9, 4.6)

ax.text(0.2, 2.75, "Local consistency:  L_lc = mean | |mu_i(t) - mu_j(t)| - |mu_i(0) - mu_j(0)| |\nover pairs < 1.8 m at the SOURCE frame, same class,"
        " both reliable (opacity > 0.5).\nA common translation + rotation costs nothing; stretching or scattering an object does.", color=OR, fontsize=8.6, va="top")

# old way
ax.plot([0.2, 13.8], [1.35, 1.35], color="#333", lw=1)
ax.text(0.2, 1.2, "Old way (dense latent transition):", color=GR, fontsize=10, weight="bold", va="top")
ax.text(0.2, 0.8, "history rasters -> conv encoder -> ConvGRU latent rolled 6 x 0.5 s -> decoder -> occupancy.  No objects, no "
        "correspondence:\nthe future is a convolutional transition of a latent map, so there is no object to keep rigid.",
        color=DIM, fontsize=8.8, va="top")
fig.savefig("assets/architecture.png", facecolor=BG, bbox_inches="tight")
print("assets/architecture.png")
