"""Render assets/architecture.png (BEM-SOH data flow) and assets/results_tiles.png (toy held-out numbers)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from train import ROOT

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"


def box(ax, x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=col + "22", ec=col, lw=2))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=9.5, color=INK2)


def arrow(ax, a, b, label="", col=INK2, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=col, lw=1.8,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.17, label, ha="center", fontsize=8.8, color=MUTED)


def architecture():
    fig, ax = plt.subplots(figsize=(15, 6.2), dpi=110)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.3, 5.85, "BEM-SOH: Bidirectional Evidential Mamba for battery state of health (toy rebuild of arXiv 2612.17076)",
            fontsize=14, weight="bold", color=INK)
    box(ax, 0.3, 3.4, 2.1, 1.4, "Charge window", "V, I, T, Ah\n128 x 4", AQUA)
    box(ax, 2.9, 3.4, 2.3, 1.4, "Multi-scale stem", "Conv1d k = 3 | 9 | 27\nstride-4 mix: 128 -> 32", BLUE)
    box(ax, 5.7, 3.4, 2.6, 1.4, "Bi-Mamba block x2", "fwd SSM  +  bwd SSM\n(selective scan), residual", BLUE)
    box(ax, 8.8, 3.4, 2.0, 1.4, "Attention pool", "softmax over 32 steps\n-> 36-d vector", BLUE)
    box(ax, 11.3, 3.4, 3.3, 1.4, "Evidential head", "Normal-Inverse-Gamma\n(gamma, nu, alpha, beta)", ORANGE)
    for a, b in [((2.4, 4.1), (2.9, 4.1)), ((5.2, 4.1), (5.7, 4.1)), ((8.3, 4.1), (8.8, 4.1)), ((10.8, 4.1), (11.3, 4.1))]:
        arrow(ax, a, b)
    # outputs
    box(ax, 9.1, 1.2, 1.9, 1.3, "SOH", "gamma", ORANGE)
    box(ax, 11.2, 1.2, 1.7, 1.3, "Aleatoric", "beta / (alpha-1)", ORANGE)
    box(ax, 13.1, 1.2, 1.7, 1.3, "Epistemic", "beta / (nu(alpha-1))", ORANGE)
    for x in (10.05, 12.05, 13.95):
        arrow(ax, (12.95, 3.4), (x, 2.5), col=ORANGE)
    box(ax, 4.6, 1.2, 3.6, 1.3, "Isotonic calibration", "Student-t CDF -> recalibrated CDF\nfitted on 24 held-out cells", YELLOW)
    box(ax, 0.3, 1.2, 3.4, 1.3, "Calibrated 90 % band", "what the BMS / dashboard shows", YELLOW)
    arrow(ax, (9.1, 1.85), (8.2, 1.85), col=YELLOW)
    ax.text(8.65, 0.95, "Student-t,\n2 alpha d.o.f.", ha="center", fontsize=8.8, color=MUTED)
    arrow(ax, (4.6, 1.85), (3.7, 1.85), col=YELLOW)
    ax.text(5.7, 3.05, "every step sees the past AND the future of the window", fontsize=9, color=MUTED)
    ax.text(0.3, 0.45, "Loss: NIG negative log-likelihood + 0.01 * |y - gamma| * (2 nu + alpha)        Old way: LSTM / CNN regressor "
            "with MSE: one number, no error bar", fontsize=10, color=INK2)
    handles = [plt.Line2D([], [], color=c, lw=6, label=l) for c, l in
               [(AQUA, "input"), (BLUE, "encoder"), (ORANGE, "evidential uncertainty"), (YELLOW, "post-hoc calibration")]]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.93), frameon=False, fontsize=9.5, ncol=4)
    fig.savefig(ROOT / "assets/architecture.png", facecolor=SURF, bbox_inches="tight")


def tiles():
    S = json.load(open(ROOT / "results/summary.json"))
    tb, tl, sh = S["test"]["bem_evid"], S["test"]["lstm"], S["shift"]["bem_evid"]
    dw = 100 * (tb['mpiw_cal'] / tb['mpiw_raw'] - 1)
    dws = "~0 %" if abs(dw) < 0.5 else f"{dw:+.0f} %"
    T = [(f"{tb['mae']:.2f} %", f"SOH MAE, BEM-SOH\n(LSTM {tl['mae']:.2f} %)", BLUE),
         (f"{100 * tb['picp_cal']:.0f} %", f"calibrated 90 % coverage\n(raw {100 * tb['picp_raw']:.0f} %)", YELLOW),
         (dws, f"band width change from calibration\n(paper: -77 %; mine {tb['mpiw_raw']:.2f} -> {tb['mpiw_cal']:.2f} SOH pts)", ORANGE),
         (f"{100 * sh['picp_cal']:.0f} %", f"calibrated coverage on\ncold / 8C shift cells", AQUA)]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.0), dpi=110)
    fig.patch.set_facecolor(SURF)
    for ax, (big, lab, col) in zip(axs, T):
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.03, 0.05), 0.94, 0.9, boxstyle="round,pad=0.01,rounding_size=0.05", fc=col + "18", ec=col, lw=2,
                                    transform=ax.transAxes))
        ax.text(0.5, 0.62, big, ha="center", va="center", fontsize=30, weight="bold", color=INK, transform=ax.transAxes)
        ax.text(0.5, 0.25, lab, ha="center", va="center", fontsize=10.5, color=INK2, transform=ax.transAxes)
    fig.suptitle("My CPU toy (synthetic LFP fleet, 48 held-out cells, 3 seeds) - not the paper's MIT-Stanford numbers",
                 fontsize=11, color=MUTED, y=0.02)
    fig.savefig(ROOT / "assets/results_tiles.png", facecolor=SURF, bbox_inches="tight")


if __name__ == "__main__":
    architecture()
    if (ROOT / "results/summary.json").exists():
        tiles()
