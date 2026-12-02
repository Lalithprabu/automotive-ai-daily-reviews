"""assets/architecture.png: the PC-NODE pipeline + learned speed-density curves (world A, seed 0)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from pcnode.sim import v_true
from train import ROOT, load_model

BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
BLUE, RED, GREEN, YEL, GREY = "#2ea0ff", "#eb5050", "#5ae15a", "#f5dc28", "#aaaaaa"


def box(ax, x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc="#20232a", ec=col, lw=1.6))
    ax.text(x + 0.012, y + h - 0.035, title, color=col, fontsize=10.5, weight="bold", va="top")
    ax.text(x + 0.012, y + h - 0.085, body, color=FG, fontsize=8.6, va="top", linespacing=1.45)


def arrow(ax, a, b, col=DIM):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=col, lw=1.4))


def main():
    fig = plt.figure(figsize=(13.5, 6.2), facecolor=BG)
    ax = fig.add_axes([0, 0, 0.66, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.96, "PC-NODE: learning traffic dynamics from entry/exit timestamps (toy re-implementation of arXiv 2611.30577)",
            color=FG, fontsize=11.5, weight="bold")
    box(ax, 0.02, 0.58, 0.27, 0.30, "INPUTS (all that is observed)",
        "camera at 0 m: entry time e_i of every car\ncamera at 125 m: exit time of every car\n"
        "probe car leading the platoon:\n  GPS x_0(t) at 1 Hz\n\nnothing in between", YEL)
    box(ax, 0.36, 0.52, 0.30, 0.36, "FOLLOW-THE-LEADER NEURAL ODE",
        "x_i = 0 until e_i, then\n  dx_i/dt = V_theta(rho_i)\n  rho_i = 1 / (x_{i-1} - x_i)\n"
        "  (local density approximation)\n\nexplicit Euler, dt = 0.2 s,\n24 cars x 500 steps, fully differentiable",
        BLUE)
    box(ax, 0.73, 0.58, 0.25, 0.30, "LOSS: exit timestamps only",
        "soft exit time =\n  dt * sum_k sigmoid((125 - x_k)/eps)\nHuber(soft exit, observed exit)\n\n"
        "true trajectories never used\nfor training or selection", GREEN)
    box(ax, 0.36, 0.06, 0.30, 0.38, "V_theta ADMISSIBLE BY DESIGN",
        "z = clip((rho - rho_c)/(rho_max - rho_c), 0, 1)\n"
        "V = vmax * (1 - (h(z) - h(0)) / (h(1) - h(0)))\n\n"
        "h: monotone MLP (softplus weights, tanh)\n=> V(0) = vmax, V(rho_max) = 0,\n   0 <= V <= vmax, non-increasing\n"
        "learned: vmax, rho_max, rho_c (regime change)", BLUE)
    box(ax, 0.02, 0.06, 0.27, 0.38, "BASELINE: unconstrained MLP",
        "V = MLP(rho), nothing enforced\n(warm-started on a generic\n decreasing prior, else it\n collapses to constant speed)\n\n"
        "Greenshields: V = vmax (1 - rho/rho_max)\nadmissible but rigid", RED)
    box(ax, 0.73, 0.06, 0.25, 0.38, "OUTPUT",
        "every car's trajectory\nthrough the section\n\nthe speed-density relation\n(fundamental diagram)\n\n"
        "metric: mean over cars of the\nmax position error (m)", GREEN)
    arrow(ax, (0.29, 0.73), (0.36, 0.73))
    arrow(ax, (0.66, 0.73), (0.73, 0.73))
    arrow(ax, (0.51, 0.44), (0.51, 0.52), BLUE)
    arrow(ax, (0.29, 0.25), (0.36, 0.25), RED)
    arrow(ax, (0.66, 0.25), (0.73, 0.25))
    arrow(ax, (0.85, 0.58), (0.85, 0.44), GREEN)
    ax2 = fig.add_axes([0.71, 0.14, 0.27, 0.72], facecolor="#20232a")
    rho = np.linspace(0, 0.24, 300)
    ax2.axhspan(-6, 0, color="#3a1f3a")
    ax2.plot(rho, v_true(rho), color=GREEN, lw=2.2, label="truth V*")
    for m, col, lab in (("pcnode", BLUE, "PC-NODE"), ("mlp", RED, "unconstrained MLP"), ("greenshields", GREY, "Greenshields")):
        try:
            V = load_model("first", m, 0)
            with torch.no_grad():
                ax2.plot(rho, V(torch.from_numpy(rho).float()).numpy(), color=col, lw=1.8, label=lab)
        except FileNotFoundError:
            pass
    ax2.axvline(1 / 7, color=DIM, lw=0.8, ls="--")
    ax2.text(1 / 7 + 0.003, 16.5, "true jam\n(7 m)", color=DIM, fontsize=8)
    ax2.axvline(1 / 4.5, color=DIM, lw=0.8, ls=":")
    ax2.text(0.165, -4.5, "V < 0: inadmissible", color="#e070e0", fontsize=8)
    ax2.set_ylim(-6, 19)
    ax2.set_xlabel("density rho (veh/m)", color=FG)
    ax2.set_ylabel("speed V (m/s)", color=FG)
    ax2.set_title("learned V(rho), world A, seed 0", color=FG, fontsize=10)
    ax2.tick_params(colors=DIM)
    for s in ax2.spines.values():
        s.set_color(DIM)
    ax2.legend(facecolor="#20232a", edgecolor=DIM, labelcolor=FG, fontsize=8, loc="center right")
    fig.savefig(ROOT / "assets" / "architecture.png", dpi=110, facecolor=BG)
    print("assets/architecture.png")


if __name__ == "__main__":
    main()
