# Day 91 - GLANCE-LT: long-term (2-4 s) pedestrian crossing prediction with a cue-prompted VLM

A toy re-implementation of **"GLANCE-LT: Human Planning-Aware Modelling for Long-Term Pedestrian Crossing
Prediction"** (Leonardo Vinkestijn, Shaodi You), [arXiv 2611.37512](https://arxiv.org/abs/2611.37512), cs.CV,
announced 30 Nov 2026. Authors' repository (supplementary + GIFs):
[GLANCE-LT](https://github.com/Leonardovink/GLANCE-LT-Human-Planning-Aware-Modelling-for-Long-Term-Pedestrian-Crossing-Prediction).
I read the abstract (mirrors) and the authors' 8-page supplementary, not the main paper (arXiv was rate-limited).
The world is **synthetic** and the "VLM" is a 0.24 M-parameter stand-in trained on CPU. See [SOURCING.md](SOURCING.md).

![simulation](assets/glance_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims
* Crossing-prediction benchmarks test 1-2 s ahead; a surprised driver needs 2.5-3.4 s of warning at 30-70 km/h.
  Of 40 papers on PIE/JAAD, 14 test beyond 2 s and 7 reach 4 s, each with its own protocol.
* 2-4 s before the event, motion looks alike for crossers and non-crossers (PIE, 4 s: moving towards the road 38 %
  vs 30 %), while **planning cues** already differ: head turned to the road 73 % vs 37 %, standing 34 % vs 64 %.
* **GLANCE-LT:** a frozen Qwen2.5-VL-32B reads an 8-frame contact sheet of a 16-frame window (red box on the
  target) with a prompt that checks 7 cues (head and gaze, waiting, movement, crossing place, traffic light, other
  people, an ego-speed sentence), LoRA r = 8 (70.7 M trainable, 0.21 %). Its score is fused with a geometric model
  (TrEP or PVIM) with a weight beta tuned per horizon.
* A common protocol: threshold (and beta) tuned on a stratified half of the test windows per TTE, 20 splits.
* PIE set03, AUC / F1 at 4 s: **VLM + TrEP 0.84 / 0.66** vs TrEP 0.83 / 0.62, PVIM 0.82 / 0.64, ViCross
  (retrained) 0.58 / 0.32; VLM alone 0.78 / 0.55. Without cues (after fusion with TrEP) F1 at 4 s 0.66 -> 0.62.
  Qwen3-VL-8B (4x smaller) stays within 0.02 F1 after fusion. JAAD (trained on PIE): VLM alone AUC 0.63 at 4 s.

## Folder structure
```
day-91-glance-lt/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt
├── pedcross/
│   ├── sim.py        # synthetic PIE-like world (planning cues, ego car), perspective renderer, crops, labels
│   ├── models.py     # PyTorch core: LoRALinear, VLMLite (frozen "foundation"), GlanceLite (cue prompt + LoRA),
│   │                 #   TrEPLite (geometric stream), fuse()
│   └── protocol.py   # the paper's 20-split threshold / beta protocol
├── train.py          # --run data | pretrain | glance --cues all/none/=-<cue> | scratch | geo --pose 0/1 [--frac 0.1]
├── evaluate.py       # scores, protocol per TTE, fusions, cue leave-one-out, bootstrap, cue statistics
├── simulate.py       # OpenCV "AI in action": camera + gauges + contact sheet + cue checklist (gif/mp4, --show)
├── make_diagram.py   # assets/architecture.png
├── run_all.sh / run_queues.sh / run_lowlabel.sh   # full pipeline on 2 CPUs (~2.5 h incl. low-label runs)
├── tests/test_glance.py   # 8 tests
├── results/          # summary.json, RESULTS.md, scores.npz, lowlabel_bootstrap.json, clips.json, logs/, ckpt/
└── assets/           # glance_simulation.gif / .mp4, still.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh               # data (~4 min) -> pretraining (~6 min) -> 20 crossing models (~75 min) -> evaluation
./run_lowlabel.sh && python evaluate.py      # 10 %-label runs (~45 min)
python simulate.py --out assets/glance_simulation.gif --mp4 assets/glance_simulation.mp4
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World:** one pedestrian per track on the right pavement, a car driving towards them (1920 x 1080 pinhole camera,
  f = 1000 px, 1.4 m high), 15 Hz, windows of 8 frames (0.53 s, the paper's 16 frames at 30 Hz) ending 1-4 s
  before the event (the step onto the road). Crossers (42 %) are "waiters" (arrive, stand at the kerb, step out) or
  "walkers" (walk along, turn to the road 0.6-2 s before); planning starts 3-7.5 s before (10 % never show intent).
  Non-crossers stand, walk (30 % drift towards the road and back) or are **"fake planners"** (10 %: at the kerb,
  looking at the road, never cross). Crossers more often have a crosswalk (62 % vs 33 %), a red light for the car
  (75 % vs 38 %), someone else crossing (45 % vs 15 %) and a slowing car (60 % vs 30 %). Cue rates at 4 s (test):
  head turned to the road 65 % vs 43 % (paper 73 / 37), standing 27 % vs 62 % (34 / 64), moving towards the road
  0 % vs 2 % (38 / 30; my definition is purely lateral).
* **Inputs:** VLM-lite: 8 context crops (2.4 box heights, target in a red box) rendered at native resolution and
  resized to 48 x 48 (far pedestrians are blurry) + the first/last ego speed. TrEP-lite: box (normalised) + ego
  speed per frame. PVIM-lite: + noisy "pose" (head-orientation one-hot, leg activity, dropped when the box is small).
* **"Foundation model" (VLMLite, 0.22 M):** CNN frame encoder (36 tokens per frame) + 2-layer query decoder.
  Pretrained (8 epochs) on 2,500 other pedestrians to answer GENERIC questions with no crossing labels: head turned
  to the road, waiting, standing, moving out, at a crosswalk, light colour, someone else crossing in view, car
  slowing, on the road now. Each question is one **concept embedding** (= the cue "words"). Then frozen.
* **GLANCE-lite:** prompt = the 7 cue concepts (+ the speed sentence on the ego concept) + an answer query;
  LoRA r = 4 on every decoder Linear + a yes-head: 13,377 trainable of 235,845 (5.7 %). "No cues" = answer query
  only. "Scratch" = the same network, random init, all 222 K weights trained.
* **Training (all crossing models):** 4,000 pedestrians, 4 windows each with TTE uniform in 2-4 s (16,000 windows),
  as the paper retrains all baselines on 2-4 s; best epoch by validation AUC (600 pedestrians). 3 seeds for
  GLANCE-lite / no cues / TrEP-lite / PVIM-lite, 1 for scratch and each leave-one-out; low-label: 400 pedestrians,
  2 seeds. Test: 2,000 fresh pedestrians at TTE 4 / 3 / 2 / 1 s (834 crossers).
* **Evaluation:** the paper's protocol (supplementary C.1), ported in `pedcross/protocol.py`.

## Results (2,000 held-out pedestrians per TTE; mean over seeds)
Full tables, per-cue ablations and parameter counts: [results/RESULTS.md](results/RESULTS.md).

| method | 4 s AUC / F1 | 3 s AUC / F1 | 2 s AUC / F1 | 1 s AUC / F1 |
|---|---|---|---|---|
| TrEP-lite (box + speed) | 0.820 / 0.737 | 0.838 / 0.752 | 0.823 / 0.735 | 0.594 / 0.497 |
| PVIM-lite (+ pose) | 0.823 / 0.720 | 0.854 / 0.746 | 0.862 / 0.753 | 0.645 / 0.524 |
| GLANCE-lite, no cues | 0.910 / 0.790 | 0.920 / 0.804 | 0.925 / 0.807 | **0.939 / 0.835** |
| Scratch (no pretraining, 1 seed) | **0.924 / 0.806** | 0.926 / 0.807 | **0.937 / 0.829** | 0.934 / 0.829 |
| **GLANCE-lite (VLM only)** | 0.913 / 0.796 | 0.926 / 0.805 | 0.933 / 0.813 | 0.930 / 0.829 |
| **GLANCE-lite (VLM + TrEP)** | 0.915 / 0.803 | **0.932 / 0.822** | **0.937** / 0.821 | 0.930 / 0.828 |
| GLANCE-lite (VLM + PVIM) | 0.913 / 0.795 | 0.929 / 0.822 | 0.937 / 0.825 | 0.930 / 0.828 |
| GLANCE-lite no cues + TrEP | 0.919 / 0.806 | 0.933 / 0.819 | 0.932 / 0.818 | 0.937 / 0.834 |
| *paper: TrEP (retrained)* | *0.83 / 0.62* | *0.87 / 0.68* | *0.88 / 0.72* | *0.87 / 0.75* |
| *paper: GLANCE-LT (VLM only)* | *0.78 / 0.55* | *0.83 / 0.58* | *0.86 / 0.63* | *0.85 / 0.60* |
| *paper: GLANCE-LT (VLM + TrEP)* | *0.84 / 0.66* | *0.89 / 0.73* | *0.89 / 0.74* | *0.88 / 0.78* |

Paired bootstrap over pedestrians (seed 0, AUC difference, 95 % CI): VLM only - TrEP-lite **+0.094** (+0.078..+0.111)
at 4 s; cues - no cues **+0.006 (-0.001..+0.014)** at 4 s, +0.008 at 3 s, +0.013 at 2 s, -0.010 at 1 s;
VLM only - scratch -0.005 (-0.013..+0.002) at 4 s.

**Low-label (400 training pedestrians, 2 seeds):**

| method | 4 s AUC / F1 | 3 s AUC / F1 | 2 s AUC / F1 | 1 s AUC / F1 |
|---|---|---|---|---|
| TrEP-lite | 0.744 / 0.686 | 0.762 / 0.704 | 0.723 / 0.676 | 0.588 / 0.607 |
| Scratch | 0.849 / 0.736 | 0.863 / 0.737 | 0.882 / 0.755 | 0.879 / 0.739 |
| GLANCE-lite, no cues | 0.836 / 0.726 | 0.848 / 0.725 | 0.872 / 0.744 | 0.895 / 0.769 |
| **GLANCE-lite (VLM only)** | **0.880 / 0.757** | **0.885 / 0.754** | **0.888 / 0.754** | **0.899 / 0.773** |
| GLANCE-lite (VLM + TrEP) | 0.879 / 0.761 | 0.883 / 0.759 | 0.885 / 0.756 | 0.896 / 0.773 |

Bootstrap per seed pair (AUC difference): cues - no cues at 4 s **+0.063 (+0.051..+0.077) and +0.027
(+0.013..+0.041)**, at 3 s +0.054 / +0.020, at 2 s +0.033 / -0.001, at 1 s +0.009 / -0.002 (both CIs include 0).
VLM-lite - scratch at 4 s **+0.032 / +0.031** (both CIs > 0).

| Claim | This toy |
|---|---|
| Visual planning cues carry information that geometry lacks at 2-4 s | **Reproduced, stronger:** VLM-lite AUC 0.913 vs TrEP-lite 0.820 at 4 s (paper: VLM alone 0.78 < TrEP 0.83) |
| Fusing the VLM with a geometric model beats both | **Partly:** fused F1 0.803 / 0.822 vs VLM 0.796 / 0.805 at 4 / 3 s, AUC +0.002..+0.006; the gain is small because the toy VLM already sees what geometry sees |
| The cue-guided prompt matters (paper: no cues F1 0.66 -> 0.62 at 4 s after fusion) | **Only with scarce labels:** full data +0.006 AUC at 4 s (CI touches 0), no gain after fusion; 10 % labels **+0.044 AUC at 4 s**, shrinking to ~0 at 1 s |
| Large pretrained knowledge + LoRA, not task-specific training | **Only with scarce labels:** full data, scratch ties (-0.005); 10 % labels, pretrained + LoRA wins by +0.031 AUC at 4 s with 6 % of the trainable weights |
| Each cue contributes (paper Table S10 leave-one-out) | **Not resolved:** single-cue removal changes F1 by at most ±0.02, within one-seed noise |
| Geometric models stay strong at 1 s (paper TrEP F1 0.75) | **Not reproduced:** trained on 2-4 s, TrEP-lite learns that walking to the road means non-crosser (only non-crossers drift at 2-4 s here) and collapses at 1 s (F1 0.50); the VLM-lite does not |

### Reading it honestly
* **The toy flatters vision.** Every cue is drawn cleanly and the frozen probes read them at 97-100 %; PIE has
  occlusion, distance and ambiguity. That is why the VLM-lite beats geometry outright, while in the paper the VLM
  alone trails TrEP and the gain needs fusion.
* **Where the paper's mechanism shows up: data scarcity and long horizons.** With 16,000 labelled windows, the
  crossing labels teach a small network everything; the prompt and the pretraining add little. With 1,600, the
  pretrained cue concepts are worth +0.03-0.06 AUC at 4 s, and the benefit shrinks towards 1 s, as the paper's
  "planning cues matter far out" argument predicts. PIE has ~1,800 pedestrians, closer to my low-label regime.
* **Two seeds and one leave-one-out seed** are thin; the CIs are per seed pair. The ablation per cue is
  inconclusive.
* **Horizon shortcut.** The 1 s collapse of the geometric models is a toy artifact of training only on 2-4 s with a
  world where crossers start walking out after 2 s. A deployed system would train across horizons.
* **Toy limits:** synthetic world, one pedestrian per scene, crops instead of full frames (so the light and other
  people are only visible when nearby), a 0.24 M "VLM" without language, BCE instead of TrEP's evidential loss,
  abstract + supplementary only (no main-paper Section 4 or Table 3).
* **Clip choice:** fresh pedestrians (seed 91): the first crosser, the first non-crosser, the first fake planner.

## Core modules
* `pedcross/models.py`: `LoRALinear`, `add_lora`, `VLMLite`, `GlanceLite`, `TrEPLite`, `fuse`.
* `pedcross/protocol.py`: `evaluate()` (the paper's protocol).
* `simulate.py`: the real-time OpenCV overlay.

## Core module (`pedcross/models.py`)

```python
"""PyTorch core: a cue-prompted, LoRA-adapted "VLM-lite" for long-term crossing prediction, the geometric streams,
and the late fusion used by GLANCE-LT.

GLANCE-LT (Vinkestijn & You, arXiv 2611.37512) asks a frozen Qwen2.5-VL-32B, adapted with LoRA (r = 8, 0.21 % of the
weights), whether the pedestrian in the red box will cross TWO TO FOUR SECONDS after the last frame of an 8-frame
contact sheet. The prompt walks the model through seven human-planning cues (head and gaze, waiting, movement,
crossing place, traffic light, other people, an ego-speed sentence) before it answers "yes"/"no". The VLM score is
then fused with a geometric model (TrEP or PVIM): s = beta * s_vlm + (1 - beta) * s_geo, with beta and the
threshold tuned per horizon on half of the test windows (supplementary C.1).

A 32 B VLM does not run on a laptop CPU, so the toy keeps the STRUCTURE and replaces the parts:

    "foundation model" = FrameEncoder (CNN, per frame) + ConceptDecoder (query decoder with cross-attention)
        pretrained on GENERIC perception questions with no crossing labels: "is the head turned to the road?",
        "is the person standing?", "is there a crosswalk?", "light colour?", "is someone else crossing?",
        "is the car slowing?", "is the person on the road now?"  -> each question is a learned CONCEPT EMBEDDING
        (the stand-in for the text tokens of a cue). Then frozen.
    "cue-guided prompt" = the list of concept embeddings fed as decoder queries, + the ego-speed "sentence"
        (first and last speed of the window, projected and added to the ego concept), + an ANSWER query.
    "LoRA" = rank-r adapters on every Linear of the decoder; plus a 1-unit yes-head on the answer query.
    "no cues" ablation = the answer query alone (no cue concepts, no speed sentence), as the paper's no-cue prompt.
    "leave one out" = drop one concept from the prompt (the paper drops a cue and renumbers the list).

Shapes: B batch, F frames (8), C=3, H=W=48 crop pixels, P tokens per frame (6x6=36), d model width (64),
        Q prompt queries (<= 8: up to 7 cues + answer).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CUES = ("head", "waiting", "movement", "place", "light", "others", "ego")       # the paper's 7 cues, in order
# generic perception questions used to pretrain each concept (attribute index in sim.ATTR_KEYS, n classes)
PRETRAIN = {"head": [(0, 2)], "waiting": [(1, 2), (2, 2)], "movement": [(3, 2)], "place": [(4, 2)],
            "light": [(5, 3)], "others": [(6, 2)], "ego": [(7, 3)], "answer": [(8, 2)]}


# ----------------------------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B(A(x)).  W, b frozen; A ~ Kaiming, B = 0 so training starts at the base model.
    Wraps an existing nn.Linear in place (Hu et al., 2022)."""

    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def add_lora(module: nn.Module, r=4, alpha=8.0):
    """Replace every nn.Linear inside `module` by a LoRALinear (recursively). Returns the number of LoRA params."""
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            lora = LoRALinear(child, r, alpha)
            setattr(module, name, lora)
            n += lora.A.numel() + lora.B.numel()
        else:
            n += add_lora(child, r, alpha)
    return n


# ----------------------------------------------------------------------------------------------- foundation model
class FrameEncoder(nn.Module):
    """(B, F, 3, 48, 48) uint8-range floats -> visual tokens (B, F*36, d) with frame and patch position embeddings."""

    def __init__(self, d=64, frames=8):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.GELU(),          # 24 x 24
            nn.Conv2d(32, 48, 3, 2, 1), nn.GELU(),         # 12 x 12
            nn.Conv2d(48, 64, 3, 1, 1), nn.GELU(),
            nn.Conv2d(64, d, 3, 2, 1), nn.GELU())          # 6 x 6
        self.patch_pos = nn.Parameter(torch.randn(1, 1, 36, d) * 0.02)
        self.frame_pos = nn.Parameter(torch.randn(1, frames, 1, d) * 0.02)
        self.norm = nn.LayerNorm(d)

    def forward(self, img):
        B, Fr = img.shape[:2]
        x = self.cnn(img.flatten(0, 1) / 127.5 - 1.0)                      # (B*F, d, 6, 6)
        x = x.flatten(2).transpose(1, 2).view(B, Fr, 36, -1)               # (B, F, 36, d)
        x = x + self.patch_pos + self.frame_pos[:, :Fr]
        return self.norm(x.flatten(1, 2))                                  # (B, F*36, d)


class DecoderBlock(nn.Module):
    """Query self-attention -> cross-attention to visual tokens -> MLP (pre-norm). Written with explicit Linear
    projections so LoRA can wrap q/k/v/o and the MLP (the paper adapts 'the seven projection layers')."""

    def __init__(self, d=64, heads=4):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3, self.nkv = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sq, self.sk, self.sv, self.so = (nn.Linear(d, d) for _ in range(4))
        self.cq, self.ck, self.cv, self.co = (nn.Linear(d, d) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def _attn(self, q, k, v, o, x_q, x_kv):
        B, Nq, d = x_q.shape
        Nk = x_kv.shape[1]
        Q = q(x_q).view(B, Nq, self.h, -1).transpose(1, 2)                  # (B, h, Nq, d/h)
        K = k(x_kv).view(B, Nk, self.h, -1).transpose(1, 2)
        V = v(x_kv).view(B, Nk, self.h, -1).transpose(1, 2)
        A = torch.softmax(Q @ K.transpose(-1, -2) / math.sqrt(Q.shape[-1]), -1)   # (B, h, Nq, Nk)
        out = (A @ V).transpose(1, 2).reshape(B, Nq, d)
        return o(out), A

    def forward(self, qx, mem):
        h = self.n1(qx)
        qx = qx + self._attn(self.sq, self.sk, self.sv, self.so, h, h)[0]
        out, A = self._attn(self.cq, self.ck, self.cv, self.co, self.n2(qx), self.nkv(mem))
        qx = qx + out
        qx = qx + self.fc2(F.gelu(self.fc1(self.n3(qx))))
        return qx, A                                                       # A: cross-attention (B, h, Q, F*36)


class VLMLite(nn.Module):
    """Frozen-able 'foundation model': concept embeddings (the cue 'words') query the video through a decoder."""

    def __init__(self, d=64, layers=2, heads=4, frames=8):
        super().__init__()
        self.enc = FrameEncoder(d, frames)
        self.concepts = nn.ParameterDict({k: nn.Parameter(torch.randn(d) * 0.5) for k in (*CUES, "answer")})
        self.speed = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))   # the ego-speed "sentence"
        self.blocks = nn.ModuleList(DecoderBlock(d, heads) for _ in range(layers))
        self.out_norm = nn.LayerNorm(d)
        # pretraining read-outs: one linear probe per generic question
        self.probes = nn.ModuleDict({f"{c}_{a}": nn.Linear(d, n) for c, lst in PRETRAIN.items() for a, n in lst})

    def queries(self, cues, speed, B):
        """Prompt -> query tokens (B, Q, d). cues: tuple of cue names in prompt order; 'answer' always last.
        speed (B, 2) = first / last ego speed (m/s); only used when 'ego' is in the prompt."""
        q = []
        for c in cues:
            e = self.concepts[c].expand(B, -1)
            if c == "ego":
                feat = torch.stack([speed[:, 0] / 10, speed[:, 1] / 10, (speed[:, 1] - speed[:, 0])], -1)
                e = e + self.speed(feat)
            q.append(e)
        q.append(self.concepts["answer"].expand(B, -1))
        return torch.stack(q, 1)

    def forward(self, img, speed, cues=CUES, return_attn=False):
        mem = self.enc(img)                                                # (B, F*36, d)
        x = self.queries(cues, speed, img.shape[0])                        # (B, Q, d)
        attn = []
        for blk in self.blocks:
            x, A = blk(x, mem)
            attn.append(A)
        x = self.out_norm(x)
        return (x, attn) if return_attn else x                             # (B, Q, d), last = answer

    def pretrain_logits(self, img, speed):
        """All concepts in the prompt; each concept's output token answers its own generic questions."""
        x = self(img, speed, CUES)
        names = (*CUES, "answer")
        return {f"{c}_{a}": self.probes[f"{c}_{a}"](x[:, names.index(c)]) for c in names for a, _ in PRETRAIN[c]}


class GlanceLite(nn.Module):
    """GLANCE-LT (VLM only), toy: frozen VLMLite + LoRA on the decoder + yes-head on the answer token.
    score = sigmoid(yes_head(answer token)) = P('yes, will cross 2-4 s after the last frame')."""

    def __init__(self, vlm: VLMLite, cues=CUES, r=4, alpha=8.0, freeze=True):
        super().__init__()
        self.vlm, self.cues = vlm, tuple(cues)
        if freeze:
            for p in self.vlm.parameters():
                p.requires_grad_(False)
            self.n_lora = add_lora(self.vlm.blocks, r, alpha)
        else:
            self.n_lora = 0
        self.yes = nn.Linear(vlm.out_norm.normalized_shape[0], 1)
        with torch.no_grad():   # start from the pretrained "on the road now" probe (the model's notion of crossing)
            w = vlm.probes["answer_8"].weight
            self.yes.weight.copy_((w[1] - w[0])[None])
            self.yes.bias.copy_(vlm.probes["answer_8"].bias[1:] - vlm.probes["answer_8"].bias[:1])

    def forward(self, img, speed, return_attn=False):
        out = self.vlm(img, speed, self.cues, return_attn)
        x, attn = out if return_attn else (out, None)
        logit = self.yes(x[:, -1]).squeeze(-1)                             # (B,)
        return (logit, attn) if return_attn else logit

    def cue_readout(self, img, speed):
        """What each cue token 'sees', through the frozen pretraining probes (for the simulation overlay)."""
        x = self.vlm(img, speed, self.cues)
        names = (*self.cues, "answer")
        return {f"{c}_{a}": torch.softmax(self.vlm.probes[f"{c}_{a}"](x[:, names.index(c)]), -1)
                for c in self.cues for a, _ in PRETRAIN[c]}


# ----------------------------------------------------------------------------------------------- geometric streams
class TrEPLite(nn.Module):
    """TrEP-like geometric model (Zhang et al., AAAI 2023): Transformer over per-frame [box, ego speed] (+ pose for
    the PVIM-like variant) -> crossing logit. BCE instead of TrEP's evidential loss (simplification).
    x (B, F, c_in) -> (B,)"""

    def __init__(self, c_in=5, d=64, layers=2, heads=4, frames=8):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 * c_in, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, frames + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.register_buffer("mu", torch.zeros(2 * c_in))       # input standardisation (set from training data)
        self.register_buffer("sd", torch.ones(2 * c_in))

    def set_norm(self, x):
        """x (N, F, c_in) training inputs -> per-channel mean / sd of [x, x - x_last]."""
        z = torch.cat([x, x - x[:, -1:]], -1).flatten(0, 1)
        self.mu.copy_(z.mean(0))
        self.sd.copy_(z.std(0).clamp_min(1e-4))

    def forward(self, x):
        # relative motion as extra channels: x_t - x_last (box displacement w.r.t. the newest frame)
        x = torch.cat([x, x - x[:, -1:]], -1)                              # (B, F, 2 c_in)
        h = self.inp((x - self.mu) / self.sd)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, : h.shape[1] + 1]
        return self.head(self.tf(h)[:, 0]).squeeze(-1)


def fuse(s_vlm, s_geo, beta):
    """GLANCE-LT late fusion: s = beta * s_vlm + (1 - beta) * s_geo (scores in [0, 1])."""
    return beta * s_vlm + (1 - beta) * s_geo
```

## Evaluation protocol (`pedcross/protocol.py`)

```python
"""GLANCE-LT's evaluation protocol (supplementary C.1), ported.

For every TTE: split the test windows into two halves stratified by the label; on the first half choose the
threshold theta in 0.05:0.025:0.95 (and, for a fusion, beta in 0:0.05:1) that maximises F1, ties -> smallest beta,
then smallest theta; score the other half with these values. Repeat for split seeds 0..19 and report the mean AUC,
F1 and accuracy over the 20 scored halves.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

THETAS = np.round(np.arange(0.05, 0.95 + 1e-9, 0.025), 4)
BETAS = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 4)


def f1_at(y, s, th):
    p = s >= th
    tp = (p & (y == 1)).sum()
    fp = (p & (y == 0)).sum()
    fn = (~p & (y == 1)).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _best(y, s):
    """Best theta on one half: vectorised over THETAS. Returns (f1, theta)."""
    P = s[None, :] >= THETAS[:, None]                       # (n_theta, n)
    tp = (P & (y[None] == 1)).sum(1)
    fp = (P & (y[None] == 0)).sum(1)
    fn = (~P & (y[None] == 1)).sum(1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    i = int(np.argmax(f1))                                   # first max = smallest theta
    return f1[i], THETAS[i]


def stratified_halves(y, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros(len(y), bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        a[idx[: len(idx) // 2]] = True
    return a                                                 # True = tuning half


def evaluate(y, s_a, s_b=None, n_splits=20):
    """y (n,), s_a scores in [0, 1]; s_b optional second stream for a fusion beta*s_a + (1-beta)*s_b.
    Returns dict of mean / sd AUC, F1, Acc over the 20 scored halves and the chosen betas."""
    y = np.asarray(y).astype(int)
    out = {"AUC": [], "F1": [], "Acc": [], "beta": [], "theta": []}
    for seed in range(n_splits):
        tune = stratified_halves(y, seed)
        best = (-1, None, None)
        for beta in (BETAS if s_b is not None else [1.0]):
            s = s_a if s_b is None else beta * s_a + (1 - beta) * s_b
            f1, th = _best(y[tune], s[tune])
            if f1 > best[0] + 1e-12:                         # strict: ties keep the smaller beta
                best = (f1, beta, th)
        _, beta, th = best
        s = s_a if s_b is None else beta * s_a + (1 - beta) * s_b
        ys, ss = y[~tune], s[~tune]
        out["AUC"].append(roc_auc_score(ys, ss))
        out["F1"].append(f1_at(ys, ss, th))
        out["Acc"].append(float(((ss >= th) == (ys == 1)).mean()))
        out["beta"].append(beta)
        out["theta"].append(th)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}
```

(sim.py, train.py, evaluate.py, simulate.py, make_diagram.py and the tests are in the repo.)
