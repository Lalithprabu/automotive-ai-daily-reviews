"""Render assets/architecture.png: baseline (height channelization + plain AR) vs GeoTex-style pipeline."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GREY, RED = "#2f6db5", "#e08a1e", "#3a9a4a", "#7a7a7a", "#c0392b"


def box(ax, x, y, w, h, text, col, dashed=False, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col + "22", ec=col,
                                lw=1.6, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#111")


def arrow(ax, a, b, col="#333", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=col, lw=1.3, ls=ls))


def main():
    fig, ax = plt.subplots(figsize=(15, 7.6))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.text(0.2, 7.3, "Day 84 - GeoTex-style 4D occupancy forecasting (toy re-implementation of arXiv 2611.33693)",
            fontsize=13, weight="bold")

    # baseline row
    ax.text(0.2, 6.65, "BASELINE: height channelization + plain autoregressive forecaster", fontsize=10, color=RED,
            weight="bold")
    box(ax, 0.2, 5.4, 1.9, 1.0, "occupancy\n(Z=8, X=32, Y=32)\n10 classes", GREY)
    box(ax, 2.5, 5.4, 2.2, 1.0, "(1) fold Z into channels\n(B, Z*E, X, Y)\n2D CNN -> latent", RED)
    box(ax, 5.1, 5.4, 2.3, 1.0, "plain AR: raw concat of\nlast 3 latents + ego plan\n-> next latent", RED)
    box(ax, 7.8, 5.4, 2.2, 1.0, "2D CNN -> Z*C logits\n(height = channel order)", RED)
    box(ax, 10.4, 5.4, 1.9, 1.0, "6 future frames\n0.5 ... 3.0 s", GREY)
    for x0, x1 in ((2.1, 2.5), (4.7, 5.1), (7.4, 7.8), (10.0, 10.4)):
        arrow(ax, (x0, 5.9), (x1, 5.9))
    arrow(ax, (6.6, 5.4), (6.0, 5.4), RED)
    ax.text(6.3, 5.2, "roll out 6x on its own outputs", fontsize=7.5, color=RED, ha="center")

    # geotex row
    ax.text(0.2, 4.5, "GeoTex-style", fontsize=10, color=BLUE, weight="bold")
    box(ax, 0.2, 2.9, 1.9, 1.2, "observed\noccupancy\nt-1.0 s ... t", GREY)
    box(ax, 2.5, 2.7, 2.3, 1.6, "(2) JOINT encoding\n3D convs: within-column\n(z) + cross-column (x,y)\nTHEN compress column\n-> latent (16, 16, 16)",
        BLUE, fs=8)
    box(ax, 5.3, 3.55, 2.6, 0.85, "(3) relational MEMORY\nbuilt once from all 3 obs, fixed", ORANGE, fs=8)
    box(ax, 5.3, 2.55, 2.6, 0.85, "(4) target-referenced residuals\nz_t - ego-shift(z_t-j)", ORANGE, fs=8)
    box(ax, 8.4, 2.7, 2.1, 1.6, "AR step\nz_t+1 = shift(z_t)\n+ CNN(z_t, residuals)\n+ cross-attn(memory)", BLUE, fs=8)
    box(ax, 11.0, 2.7, 2.4, 1.6, "(2) decoder: content-\ndependent HEIGHT UNFOLD\n(K slots -> 8 heights)\n+ 3D geometric interaction",
        BLUE, fs=8)
    box(ax, 13.6, 2.9, 1.25, 1.2, "6 future\nframes", GREY)
    arrow(ax, (2.1, 3.5), (2.5, 3.5))
    arrow(ax, (4.8, 3.9), (5.3, 3.95))
    arrow(ax, (4.8, 3.1), (5.3, 3.0))
    arrow(ax, (7.9, 3.95), (8.4, 3.75), ORANGE)
    arrow(ax, (7.9, 3.0), (8.4, 3.2), ORANGE)
    arrow(ax, (10.5, 3.5), (11.0, 3.5))
    arrow(ax, (13.4, 3.5), (13.6, 3.5))
    arrow(ax, (9.9, 2.7), (9.0, 2.7), BLUE)
    ax.text(9.45, 2.45, "x6 rollout; memory never rewritten", fontsize=7.5, color=BLUE, ha="center")
    box(ax, 11.0, 1.35, 2.4, 0.8, "(5) decoder-only adaptation\non PREDICTED latents", GREEN, dashed=True, fs=8)
    arrow(ax, (12.2, 2.15), (12.2, 2.7), GREEN, "--")

    ax.text(0.2, 0.75, "Ego plan (future displacement) is given to both models; both start each step from the ego-shifted "
            "current latent, so ego-motion compensation itself is not compared.", fontsize=8.5, color="#333")
    ax.text(0.2, 0.35, "Numbers (1)-(5) = mechanisms named in the abstract. Sizes, kernels, slot form, ego alignment and "
            "losses are my construction. SYNTHETIC data.", fontsize=8.5, color="#333")
    out = ROOT / "assets/architecture.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
