"""assets/architecture.png: the PAMR pipeline (frozen forecaster -> diagnostics -> warp -> select)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from train import ROOT

BG, FG, DIM = "#161616", "#ebebeb", "#9a9a9a"
C = dict(frozen="#6b7280", diag="#f59e0b", warp="#22d3ee", sel="#4ade80", out="#e879f9")


def box(ax, x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=BG, ec=col, lw=2))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", color=col, fontsize=11, weight="bold")
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", color=FG, fontsize=8.0, linespacing=1.4)


def arrow(ax, p, q, col=DIM, txt=None, dy=0.12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=col, lw=1.6))
    if txt:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, txt, ha="center", color=DIM, fontsize=7.5)


fig, ax = plt.subplots(figsize=(15, 6.2), dpi=150)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 15)
ax.set_ylim(0, 6.2)
ax.axis("off")
ax.text(0.2, 5.95, "PAMR: precedence-aware mode repair (toy re-implementation of arXiv 2612.09020, abstract only)",
        color=FG, fontsize=13, weight="bold", va="top")
ax.text(0.2, 5.55, "Post-hoc, on a FROZEN K-mode forecaster: who enters the shared conflict zone first?", color=DIM,
        fontsize=9.5, va="top")
box(ax, 0.2, 1.3, 2.6, 3.9, "Frozen forecaster",
    "2 s history of A and B\n(N, 2, 21, 4)\n\nK = 6 joint modes\n(N, K, 2, 40, 2)\n+ mode log-probs\n\njoint WTA  or\nmarginal x marginal", C["frozen"])
box(ax, 3.3, 3.75, 2.9, 1.45, "Precedence of a mode",
    "entry step e_a = first t with\nx_a(t) in zone\norder = A first | B first | neither", C["diag"])
box(ax, 3.3, 1.3, 2.9, 1.95, "Diagnostics",
    "coverage: true order in the K set?\ncollapse: all K tell the same order?\nbad winner: top-1 wrong while a\nright-order mode exists", C["diag"])
box(ax, 6.7, 1.3, 3.3, 3.9, "PAMR-Warp",
    "monotonic time warp per agent:\ns_new(t) = s_base(tau(t))\ntau(t+1) = tau(t) + r(t),  r >= 0\npath geometry unchanged\n\nhold (yielder): r <= 1, stop 1.5 m\nshort of the zone until the leader\nhas left it + 0.5 s (decel <= 4)\nadvance (leader): 1 <= r <= 4\nkeep if order hits, peak brake <= 8",
    C["warp"])
box(ax, 10.5, 1.3, 2.5, 3.9, "PAMR-Select",
    "P_prec = MLP(context)\n(A first, B first, neither)\n\nfill: missing order with\nP_prec >= p_min replaces the\nleast likely redundant mode\n\ntop-1 = argmax\nlog p_mode + lam log P_prec", C["sel"])
box(ax, 13.4, 1.3, 1.45, 3.9, "Output",
    "repaired\nK-set\n\ntop-1\nmode\n\nsame\nformat as\nthe base", C["out"])
arrow(ax, (2.8, 4.4), (3.3, 4.4))
arrow(ax, (4.75, 3.75), (4.75, 3.25))
arrow(ax, (2.8, 3.5), (6.7, 3.5))
ax.text(3.95, 3.56, "K modes + orders", ha="center", color=DIM, fontsize=7.5)
arrow(ax, (10.0, 3.0), (10.5, 3.0))
ax.text(10.25, 3.1, "<= 2K", ha="center", color=DIM, fontsize=7.5)
arrow(ax, (13.0, 3.0), (13.4, 3.0))
ax.text(0.2, 0.75, "Toy result (synthetic intersection, 3 seeds, open windows): marginal forecaster coverage 90.1 -> 99.5 %, "
        "collapse 11.1 -> 3.4 %, top-1 order accuracy 67.8 -> 75.4 %, minADE 0.49 -> 0.41 m.", color=FG, fontsize=9)
ax.text(0.2, 0.4, "Joint forecaster: coverage already ~100 %; the warp fired in 0.01 % of scenes and validation set lam = 0 (nothing to repair).",
        color=DIM, fontsize=9)
fig.savefig(ROOT / "assets/architecture.png", facecolor=BG, bbox_inches="tight")
print("saved")
