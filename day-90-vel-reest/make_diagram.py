"""assets/architecture.png: where the tracking error enters, how it is amplified, and the MTR-lite forecaster."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from tracknoise.noise import theory  # noqa: E402

BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
C = dict(trk="#f0f0f0", vel="#ff9628", acc="#ff5a3c", net="#5aa0ff", mix="#3cc8ff", gt="#5ae15a")


def box(ax, x, y, w, h, text, col, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=BG, ec=col, lw=1.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=FG, fontsize=fs, wrap=True)


def arrow(ax, p, q, col=DIM, text=None, dy=0.12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=col, lw=1.6))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", color=col, fontsize=7.5)


def main():
    th = theory()
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.2, 5.9, "Velocity re-estimation under tracking noise (arXiv 2612.02303) - toy re-implementation",
            color=FG, fontsize=12, weight="bold")
    # amplification chain
    box(ax, 0.2, 3.9, 2.1, 1.2, "tracked positions\nAR(1) jitter\nsigma 0.15 m (+0.5 %/m)\nrho 0.8", C["trk"])
    box(ax, 3.4, 3.9, 2.1, 1.2, f"velocity\n(p_t - p_t-1) / 0.1 s\nerror sd {th['vel']:.2f} m/s", C["vel"])
    box(ax, 6.6, 3.9, 2.1, 1.2, f"acceleration\n(v_t - v_t-1) / 0.1 s\nerror sd {th['acc']:.0f} m/s^2", C["acc"])
    arrow(ax, (2.3, 4.5), (3.4, 4.5), C["vel"], "x 6.3 / s", dy=-0.3)
    arrow(ax, (5.5, 4.5), (6.6, 4.5), C["acc"], "x 15 / s", dy=-0.3)
    ax.text(0.2, 3.55, f"constant-velocity extrapolation over 8 s: error sd {th['cv']:.1f} m from a 0.15 m position error",
            color=C["vel"], fontsize=8.5)
    ax.text(0.2, 3.25, "offline-refined benchmark histories hide this: their velocities are smooth", color=DIM, fontsize=8.5)
    # MTR-lite
    box(ax, 0.2, 1.2, 2.3, 1.6, "agent histories\n(B, 14, 11, 25)\nxy, size, class, time,\nsin/cos h, v*, a*\n* re-estimated online", C["trk"], 8.5)
    box(ax, 0.2, 0.15, 2.3, 0.85, "lane polylines (B, 32, 5, 4)", DIM, 8.5)
    box(ax, 3.0, 0.6, 2.0, 1.8, "PointNet\npolyline encoders\n(B, 14+32, 64)", C["net"])
    box(ax, 5.5, 0.6, 2.2, 1.8, "Transformer encoder\n2 layers, global attn\n+ positional MLP(xy)", C["net"])
    box(ax, 8.2, 0.6, 2.4, 1.8, "6 intention queries\n(k-means anchors\n+ target token)\nTransformer decoder", C["net"])
    box(ax, 11.1, 0.6, 2.6, 1.8, "6 trajectories x 8 s\n(B, 6, 80, 2)\n+ mode probabilities\nminADE / miss / mAP-lite",
        C["gt"])
    arrow(ax, (2.5, 2.0), (3.0, 1.7))
    arrow(ax, (2.5, 0.6), (3.0, 1.1))
    arrow(ax, (5.0, 1.5), (5.5, 1.5))
    arrow(ax, (7.7, 1.5), (8.2, 1.5))
    arrow(ax, (10.6, 1.5), (11.1, 1.5))
    # mitigation
    box(ax, 9.1, 3.75, 4.8, 1.5, "mitigation (paper): train on an equal mix of\nclean and corrupted histories "
        "(lambda 1),\nno architecture change. WOMD: mAP at lambda 1\n0.087 -> 0.163, clean-input 0.277 kept", C["mix"], 8.5)
    ax.text(9.1, 3.0, "paired interventions (WOMD, lambda 0.5):\nvelocity re-estimated, positions clean: -28.1 % mAP\n"
            "positions jittered, velocity clean: -4.0 %", color=DIM, fontsize=8)
    fig.savefig("assets/architecture.png", facecolor=BG, bbox_inches="tight")


if __name__ == "__main__":
    main()
