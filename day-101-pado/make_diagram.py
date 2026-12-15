"""assets/architecture.png (PaDO toy architecture) and assets/results_tiles.png (my toy test numbers)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SURF, INK, INK2 = "#191919", "#efefef", "#9c9c9c"
BLUE, ORANGE, AQUA, VIOLET = "#338ced", "#e76624", "#00a888", "#9887ef"


def box(ax, x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=SURF, ec=col, lw=2))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", color=INK, fontsize=10.5, weight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", color=INK2, fontsize=8)


def arrow(ax, a, b, col=INK2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, color=col, lw=1.6, linestyle=ls))


def architecture():
    fig, ax = plt.subplots(figsize=(13, 6.2), facecolor=SURF)
    ax.set_facecolor(SURF)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.2, 5.85, "PaDO (toy): sparse detection queries and dense occupancy queries, updated together",
            color=INK, fontsize=14, weight="bold")
    box(ax, 0.2, 3.9, 1.9, 1.1, "4 cameras", "RGB 40 x 96 each", INK2)
    box(ax, 2.5, 3.9, 2.0, 1.1, "Image encoder", "features + depth bins", INK2)
    box(ax, 4.9, 3.9, 2.0, 1.1, "Lift (LSS-style)", "64 x 64 x 8 voxels, 0.5 m", INK2)
    box(ax, 7.3, 3.9, 2.0, 1.1, "BEV encoder", "16 x 16 occupancy queries", INK2)
    box(ax, 7.3, 2.6, 2.0, 0.95, "Centre heatmap", "top-20 peaks -> det. queries", ORANGE)
    box(ax, 9.8, 3.05, 3.0, 1.4, "Query interaction x2", "D <- self, D <- O\nO <- D  (same layer)", BLUE)
    box(ax, 9.8, 0.9, 3.0, 1.3, "Interaction tokens (8)", "gather [D; O] -> image pixels\nattend -> lift again -> refresh O", AQUA)
    box(ax, 4.9, 0.9, 4.3, 1.3, "Heads + panoptic", "voxel class + embedding e_v | box, class, m_q\nthing voxel -> argmax_q <e_v, m_q>", VIOLET)
    box(ax, 0.2, 0.9, 4.2, 1.3, "Alignment loss", "| a_q(v) * p_class(v) - inside_box_q(v) |\nties voxels to boxes, both ways", ORANGE)
    for a, b in [((2.1, 4.45), (2.5, 4.45)), ((4.5, 4.45), (4.9, 4.45)), ((6.9, 4.45), (7.3, 4.45)),
                 ((9.3, 4.45), (9.8, 3.9)), ((8.3, 3.9), (8.3, 3.55)), ((9.3, 3.05), (9.8, 3.45)),
                 ((11.3, 3.05), (11.3, 2.2)), ((9.8, 1.55), (9.2, 1.55)), ((4.9, 1.55), (4.4, 1.55))]:
        arrow(ax, a, b)
    ax.plot([9.8, 9.55, 3.5], [1.95, 2.4, 2.4], color=AQUA, lw=1.6, ls="--")
    arrow(ax, (3.5, 2.4), (3.5, 3.9), AQUA, ls="--")
    ax.text(3.65, 2.5, "context fed back to image features", color=AQUA, fontsize=8.5)
    ax.text(0.2, 0.3, "Baselines in the repo: bottom-up occupancy + centre offsets (no queries) | separate decoding + "
            "late fusion (O never reads D, no tokens, no alignment). Sizes and losses are mine (abstract-only rebuild).",
            color=INK2, fontsize=8.5)
    fig.savefig("assets/architecture.png", dpi=150, facecolor=SURF, bbox_inches="tight")


def tiles():
    s = json.load(open("results/summary.json"))
    order = [v for v in ["occ_center", "separate", "pado_nointer", "pado_notok", "pado_noalign", "pado"] if v in s]
    names = {"occ_center": "Bottom-up occupancy", "separate": "Separate + late fusion", "pado_nointer": "PaDO, no interaction",
             "pado_notok": "PaDO, no tokens", "pado_noalign": "PaDO, no alignment", "pado": "PaDO (full)"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURF)
    panels = [("PQ, things (car + ped)", lambda e: 100 * e["all"]["PQ_th"], "higher is better"),
              ("PQ, tight-parked-car scenes", lambda e: 100 * e["tight"]["PQ_th"], "higher is better"),
              ("Fused instances per 100", lambda e: e["all"]["merges_per100"], "lower is better")]
    for ax, (title, f, note) in zip(axes, panels):
        ax.set_facecolor(SURF)
        vals = [f(s[v]) for v in order]
        cols = [BLUE if v == "pado" else "#5a5a5a" for v in order]
        y = range(len(order))
        ax.barh(y, vals, color=cols, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v + max(vals) * 0.02, yi, f"{v:.1f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(list(y))
        ax.set_yticklabels([names[v] + (" (2 seeds)" if len(s[v]["seeds"]) > 1 else " (1 seed)") for v in order],
                           color=INK, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.2)
        ax.tick_params(axis="x", colors=INK2, labelsize=8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{title} ({note})", color=INK, fontsize=10, loc="left")
        ax.set_xticks([])
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle("My toy rebuild: synthetic 4-camera street scenes, 1,000 test scenes (not Occ3D-nuScenes)",
                 color=INK2, fontsize=9, x=0.01, ha="left", y=0.06, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig("assets/results_tiles.png", dpi=150, facecolor=SURF)


if __name__ == "__main__":
    architecture()
    tiles()
