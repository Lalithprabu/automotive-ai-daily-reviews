"""assets/architecture.png: the toy CS-WAM pipeline vs a static-conformal / QP-filter baseline."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from train import ROOT

fig, ax = plt.subplots(figsize=(13, 5.6), dpi=150)
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, txt, fc, ec="#333", fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def arr(x1, y1, x2, y2, c="#333", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=c, lw=1.3, ls=ls))


ax.text(0.1, 5.35, "CS-WAM (toy): world-action model -> online adaptive conformal bound -> closed-form KKT shield",
        fontsize=11, weight="bold")
box(0.1, 3.3, 1.7, 1.2, "noisy sensors\n1 s history\n(10 x 9)", "#e8eef7")
box(2.2, 3.3, 1.9, 1.2, "GRU encoder\n-> latent z0 (64)", "#dbe7f5")
box(4.5, 3.3, 2.2, 1.2, "action-conditioned\nlatent rollout\nz_k = GRUCell(emb(a_k), z_k-1)\nk = 1..20 (2 s)", "#dbe7f5", fs=8)
box(7.1, 3.3, 1.8, 1.2, "decoder\ng_hat_k: in-lane\ngap (m)", "#dbe7f5")
box(9.3, 3.3, 1.7, 1.2, "lower bound\ng_hat_k - q_t sigma_k", "#fff2cc")
box(11.3, 3.3, 1.6, 1.2, "KKT shield\na* = clip(min(a_nom,\nmin_k u_k))", "#d9f2d9", fs=8)
for x1, x2 in ((1.8, 2.2), (4.1, 4.5), (6.7, 7.1), (8.9, 9.3), (11.0, 11.3)):
    arr(x1, 3.9, x2, 3.9)
box(4.5, 4.75, 2.2, 0.45, "planned ACC actions a_nom", "#f2f2f2", fs=8)
arr(5.6, 4.75, 5.6, 4.5)
box(8.85, 1.7, 3.05, 1.15, "ACI (delayed 2 s):\nalpha_t+1 = alpha_t + gamma(alpha - err_t)\nq_t = quantile_(1-alpha_t)(scores)", "#fff2cc", fs=7.5)
arr(10.15, 2.85, 10.15, 3.3)
box(5.1, 1.7, 3.35, 1.15, "score at t+2 s, re-predicted with the\nEXECUTED actions:\ns = max_k (g_hat_k - g_k) / sigma_k", "#fde9d9", fs=7.5)
arr(8.45, 2.27, 8.85, 2.27)
arr(12.4, 3.3, 12.4, 2.9)
ax.text(12.0, 2.2, "car acts;\ntruth arrives\n20 steps later", fontsize=7)
ax.annotate("", xy=(7.1, 2.85), xytext=(7.1, 2.85))
ax.text(0.1, 2.6, "Old way", fontsize=10, weight="bold", color="#a33")
box(0.1, 0.4, 1.9, 1.0, "same predictor", "#eeeeee")
box(2.4, 0.4, 2.4, 1.0, "STATIC conformal q\n(calibrated once, ID)\nOOD coverage collapses", "#f8d7d7", fs=8)
box(5.2, 0.4, 2.4, 1.0, "iterative QP / CBF-QP\nsafety filter\n(solver tail latency)", "#f8d7d7", fs=8)
arr(2.0, 0.9, 2.4, 0.9, "#a33")
arr(4.8, 0.9, 5.2, 0.9, "#a33")
ax.text(8.0, 0.75, "one decision variable (longitudinal accel) -> each horizon step gives an\nupper bound u_k "
        "(moving or stopping case), so the QP's KKT point is a clip: O(K), no solver.", fontsize=8, color="#333")
plt.savefig(ROOT / "assets/architecture.png", bbox_inches="tight")
print("saved")
