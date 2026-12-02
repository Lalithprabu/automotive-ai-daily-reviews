"""assets/architecture.png: ECM-iTGRU data flow (my design from the abstract of arXiv 2611.41213)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from train import ROOT

BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
C = dict(sensor="#4a5568", phys="#2f855a", itr="#2b6cb0", gru="#805ad5", lora="#c05621", out="#b7791f")


def box(ax, x, y, w, h, text, col, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec=FG, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=FG, fontsize=fs)


def arrow(ax, a, b, col=FG, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=col, lw=1.1, ls=ls))


fig, ax = plt.subplots(figsize=(13, 6.2), dpi=150)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.2)
ax.axis("off")
ax.text(0.2, 5.9, "ECM-iTGRU: physics-guided battery temperature forecasting with online LoRA (toy rebuild of arXiv 2611.41213)",
        color=FG, fontsize=11, weight="bold")
box(ax, 0.2, 4.2, 2.0, 1.2, "Sensors @ 1 Hz\nI, V, Ts, Ta\n(lookback 300 s)", C["sensor"])
box(ax, 0.2, 2.4, 2.0, 1.4, "2nd-order ECM\n+ hysteresis\nEKF (nominal params)\n-> SOC, V1, V2, h, q", C["phys"])
box(ax, 0.2, 0.6, 2.0, 1.2, "Known load plan\nI, I^2, Ta - Ts\n(next 300 s)", C["sensor"])
arrow(ax, (1.2, 4.2), (1.2, 3.8))
box(ax, 3.0, 3.3, 3.0, 2.1, "iTransformer\none token per VARIABLE\n(10 past + 3 future series)\nLinear(L->64) + var-id\n2 layers, 4 heads,\nattention ACROSS variables", C["itr"])
box(ax, 3.0, 1.1, 3.0, 1.7, "GRU encoder\nover time (5 s blocks)\n60 steps x 10 variables\n-> temporal state", C["gru"])
for y in (4.8, 3.1):
    arrow(ax, (2.2, y), (3.0, 4.2 if y > 4 else 3.9))
arrow(ax, (2.2, 3.1), (3.0, 2.2))
arrow(ax, (2.2, 4.8), (3.0, 2.5))
arrow(ax, (2.2, 1.2), (3.0, 3.5))
box(ax, 6.6, 2.4, 2.2, 1.4, "fuse\nh0 = tanh(\nW [s_itr, s_gru])", C["out"], 8.5)
arrow(ax, (6.0, 4.3), (6.6, 3.4))
arrow(ax, (6.0, 1.9), (6.6, 2.8))
box(ax, 9.3, 2.2, 1.9, 1.8, "decoder GRU\nover the load plan\n60 x 5 s steps\ncumsum(dT)", C["gru"], 8.5)
arrow(ax, (8.8, 3.1), (9.3, 3.1))
arrow(ax, (2.2, 1.0), (10.25, 2.2), DIM)
box(ax, 11.6, 2.4, 1.3, 1.4, "Ts forecast\n+10 s\n+100 s\n+300 s", C["out"], 8.5)
arrow(ax, (11.2, 3.1), (11.6, 3.1))
box(ax, 6.6, 0.25, 4.6, 1.3, "online LoRA (rank 4) on embeddings, fusion and head\nbase frozen; every 60 s: 3 Adam steps on windows whose\ntargets are ALREADY observed (masked loss)", C["lora"], 8.5)
for x, y in ((4.5, 3.3), (7.7, 2.4), (10.25, 2.2)):
    arrow(ax, (8.9, 1.55), (x, y), C["lora"], "--")
ax.text(0.2, 0.15, "SYNTHETIC toy; layer sizes, fusion, decoder and the known load plan are my assumptions (abstract only).",
        color=DIM, fontsize=8)
fig.savefig(ROOT / "assets/architecture.png", facecolor=BG, bbox_inches="tight")
print("assets/architecture.png")
