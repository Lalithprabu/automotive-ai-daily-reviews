"""assets/architecture.png: GLANCE-LT (paper) and the toy GLANCE-lite side by side with the geometric stream and fusion."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
C = dict(img="#3a6ea5", vlm="#c9822b", lora="#d94f4f", cue="#7b5fb5", geo="#6b6b6b", fus="#3f9d55")


def box(ax, x, y, w, h, text, col, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="none", alpha=0.95))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=fs, wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=DIM, lw=1.3))


fig, ax = plt.subplots(figsize=(13, 6.2), facecolor=BG)
ax.set_facecolor(BG)
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.2)
ax.axis("off")
ax.text(0.2, 5.9, "GLANCE-LT: cue-prompted VLM + geometry for crossing 2-4 s ahead", color=FG, fontsize=14, weight="bold")
ax.text(0.2, 5.55, "paper: Qwen2.5-VL-32B (frozen) + LoRA r=8 (70.7 M, 0.21 %) on PIE   |   toy: 0.22 M 'VLM-lite' pretrained on "
        "generic perception questions, frozen, LoRA r=4", color=DIM, fontsize=9)
box(ax, 0.2, 3.6, 2.0, 1.3, "16 frames (0.53 s)\n-> 8-frame contact sheet\nred box on the target", C["img"])
box(ax, 2.7, 3.6, 2.2, 1.3, "vision encoder\n(frozen)\ntoy: CNN, 36 tokens / frame", C["vlm"])
box(ax, 0.2, 1.6, 2.0, 1.6, "cue-guided prompt\n1 head & gaze\n2 waiting  3 movement\n4 crossing place\n5 light  6 other people\n"
    "7 'ego slowed 23 -> 18 km/h'", C["cue"], 7.5)
box(ax, 2.7, 1.7, 2.2, 1.4, "toy: one learned CONCEPT\nembedding per cue (+ speed\nprojection) + ANSWER query", C["cue"], 8.5)
box(ax, 5.4, 2.5, 2.4, 1.7, "language model / decoder\n(frozen)\n+ LoRA adapters\non the projections", C["vlm"])
ax.add_patch(FancyBboxPatch((7.35, 2.55), 0.4, 1.6, boxstyle="round,pad=0.01", fc=C["lora"], ec="none"))
ax.text(7.55, 3.35, "LoRA", rotation=90, color="white", ha="center", va="center", fontsize=8)
box(ax, 8.3, 2.9, 1.7, 0.9, "P('yes')\n= s_vlm", C["vlm"])
box(ax, 0.2, 0.25, 2.0, 1.0, "box track + ego speed\n(+ pose for PVIM)", C["geo"])
box(ax, 2.7, 0.25, 5.1, 1.0, "geometric model: TrEP (14.1 K) or PVIM (27.7 M)\ntoy: TrEP-lite / PVIM-lite Transformers", C["geo"])
box(ax, 8.3, 0.4, 1.7, 0.7, "s_geo", C["geo"])
box(ax, 10.5, 1.5, 2.3, 1.6, "late fusion\ns = beta s_vlm\n+ (1 - beta) s_geo\nbeta, theta tuned per TTE\n(20 half-splits)", C["fus"], 8.5)
for a, b in (((2.2, 4.25), (2.7, 4.25)), ((4.9, 4.25), (5.6, 4.2)), ((2.2, 2.4), (2.7, 2.4)), ((4.9, 2.4), (5.4, 2.8)),
             ((7.8, 3.35), (8.3, 3.35)), ((2.2, 0.75), (2.7, 0.75)), ((7.8, 0.75), (8.3, 0.75)),
             ((10.0, 3.35), (10.6, 3.0)), ((10.0, 0.75), (10.6, 1.6))):
    arrow(ax, a, b)
ax.text(10.5, 5.05, "why 2-4 s?", color=FG, fontsize=10, weight="bold")
ax.text(10.5, 3.95, "a surprised driver needs\n2.5-3.4 s warning at 30-70 km/h;\n4 s before PIE events:\nhead to road 73 % vs 37 %,\n"
        "standing 34 % vs 64 %,\nmoving to road only 38 % vs 30 %", color=DIM, fontsize=8)
plt.savefig("assets/architecture.png", dpi=130, facecolor=BG, bbox_inches="tight")
print("assets/architecture.png")
