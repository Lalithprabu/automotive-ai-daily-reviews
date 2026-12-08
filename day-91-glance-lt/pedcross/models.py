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
