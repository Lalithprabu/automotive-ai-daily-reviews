# Day 101 - PaDO: detection and occupancy queries that update each other

A toy re-implementation of **"PaDO: Bridging Sparse Detection and Dense Occupancy for 3D Panoptic Driving Scene
Understanding"** (Hanyoung An, Sungwoo Park, Suhyeon Lee, Hongje Seong), [arXiv 2612.16394](https://arxiv.org/abs/2612.16394),
cs.CV, submitted 10 Dec 2026, accepted at AAAI 2027. Rebuilt from the **abstract only**: the PDF was rate-limited by
the fetch service, so module sizes, the query design, the losses and the panoptic step are mine. The data is a
**synthetic 4-camera street world** I ray-cast myself (not Occ3D-nuScenes) and the metric is voxel PQ on
camera-visible voxels (not RayPQ). Everything trains on 2 CPUs. See [SOURCING.md](SOURCING.md).

![simulation](assets/pado_simulation.gif)

![architecture](assets/architecture.png)

![results](assets/results_tiles.png)

## What the paper claims (abstract)
* Camera-based 3D panoptic occupancy needs dense scene understanding **and** consistent foreground objects. Existing
  methods either take object cues from the occupancy side or merge detection and occupancy after decoding them
  separately.
* **PaDO** updates **detection queries and occupancy queries jointly** through query-level interaction, feeds their
  shared context **back to the image features** through learnable **interaction tokens**, and adds an
  **occupancy-detection alignment loss** for the mismatch between object-level and voxel-level supervision.
* **Occ3D-nuScenes: 21.8 RayPQ at 24 epochs (+24.6 % over the previous best), 23.5 RayPQ at 48 epochs**, with
  competitive semantic occupancy and 3D detection.

## Folder structure
```
day-101-pado/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt / run_all.sh / run_queue.sh
├── pado/
│   ├── scenes.py     # synthetic street scenes (64 x 64 x 8 voxels at 0.5 m, 7 classes), 4-camera ray caster,
│   │                 # camera-visibility mask, scene tags (tight parked pair, pedestrian group)
│   ├── models.py     # PyTorch core: Lift (LSS-style), BEVEncoder, InteractionLayer (joint D <-> O update),
│   │                 # InteractionTokens (context -> image features), PanopticOcc (6 variants), losses incl. the
│   │                 # alignment loss, Hungarian matching, panoptic inference
│   └── metrics.py    # voxel PQ / SQ / RQ, mIoU, BEV centre-distance mAP, fused-instance count, box-voxel agreement
├── make_data.py      # 4,000 train / 500 val / 1,000 test scenes (~10 min)
├── train.py          # --variant V --seed N (5 epochs, batch 8, AdamW one-cycle 1.5e-3, 1 CPU thread)
├── evaluate.py       # threshold picked on val, then test (all / tight parked pair / pedestrian group)
├── summarise.py      # results/summary.json + results/RESULTS.md
├── time_latency.py   # single-scene latency, 1 thread, idle machine
├── pick_clip.py      # the 3 clip scenes, by fixed rules
├── simulate.py       # OpenCV "AI in action": cameras + projected 3D boxes, BEV panoptic maps, re-rendered beliefs, telemetry
├── make_diagram.py   # assets/architecture.png, assets/results_tiles.png
├── tests/test_pado.py          # 10 tests
├── results/          # summary.json, RESULTS.md, eval_*.json, clip.json, logs/, ckpt/ (9 models)
└── assets/           # pado_simulation.gif / .mp4, still_scene*.png, architecture.png, results_tiles.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data -> 9 models in 2 queues (~3 h on 2 CPUs) -> eval -> clip -> diagrams -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction)
* **World:** ego on a road (7-11 m wide, 45 % with a cross road), sidewalks, building blocks (2.5-4 m high), trees,
  1-4 moving cars, a parked row with 0.3-1.5 m gaps (70 %), cross-road cars, pedestrians alone or in groups of 2-3.
  6.4 objects per scene. Classes: road, sidewalk, building, vegetation, car, pedestrian (+ empty). Paint colours are
  random, so a car is told from a building by shape and position, not colour.
* **Input:** four 96 x 40 RGB cameras (front / left / back / right, 90 deg FOV, 2 m high, 10 deg down), ray-cast with
  face shading, distance fade and pixel noise. **Target:** the 64 x 64 x 8 voxel grid (32 x 32 x 4 m) with an
  instance id per car / pedestrian voxel. **Scoring** only on voxels a camera ray reached (Occ3D's camera mask idea).
* **Shared backbone (all variants):** CNN per view -> 32-ch features + 24 depth bins -> each voxel reads its pixel
  in the camera that sees it, weighted by p(its depth bin) (LSS-style, no depth labels) -> BEV with height folded
  into channels -> 32 x 32 and 16 x 16 maps. The 16 x 16 map gives **256 occupancy queries**; a 64 x 64 centre
  heatmap gives the **top-20 detection queries**.
* **PaDO (790 k params):** 2 interaction layers (D self-attention, D <- O, O <- D, FFNs), then **8 interaction
  tokens** gather [D; O], every image-feature pixel attends to them, the refreshed features are **lifted again** and
  refresh O, then a third interaction layer. Heads: voxel class + 16-d voxel embedding; per query class, 3D box and
  16-d mask embedding. A car / pedestrian voxel joins the kept query of its class with the highest
  <voxel embedding, query embedding>.
* **Alignment loss (my reading of the abstract):** for each matched query, over voxels within 1 m of its object,
  `| a_q(v) * p_class(v) - inside_box_q(v) |`: the voxel-side belief (assigned to this query AND of this class)
  must match the box-side belief (inside the predicted box). It sends gradient into both the box and the voxels.
* **Baselines (same backbone):** *bottom-up* (Panoptic-FlashOcc style: semantic occupancy + centre heatmap +
  per-cell offset, voxels go to the nearest centre); *separate decoding* (queries read O, O never reads D, no tokens,
  no alignment, instances by late fusion: inside a predicted box, else the nearest box within 1.5 m).
  **Ablations:** no interaction (O never reads D, no tokens, PaDO heads + alignment kept); no tokens; no alignment.
* 5 epochs (2,500 steps), 20-44 min per model on one CPU thread. 2 seeds for PaDO and both baselines, 1 seed for the
  three ablations. The query-score threshold is chosen on validation (0.2-0.5 grid).

## Results (1,000 held-out scenes; full tables in [results/RESULTS.md](results/RESULTS.md))

| variant | seeds | PQ things | per seed | PQ car | PQ ped | PQ all 6 classes | mIoU | det. mAP | fused /100 objects | box-voxel agreement | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bottom-up occupancy + centre offsets | 2 | 36.8 | 36.7 / 37.0 | **63.1** | 10.6 | **50.4** | **61.9** | 61.6 | 3.52 | - | 24 |
| Separate decoding + late fusion | 2 | 35.5 | 34.8 / 36.1 | 59.4 | 11.5 | 48.4 | 60.1 | 70.5 | **2.56** | 65.6 % | 37 |
| PaDO, no interaction | 1 | 35.3 | 35.3 | 56.6 | 14.0 | 45.4 | 58.8 | 69.2 | 2.99 | 76.9 % | 29 |
| PaDO, no tokens | 1 | 33.3 | 33.3 | 53.3 | 13.3 | 43.8 | 57.9 | 69.6 | 2.80 | 75.2 % | 32 |
| PaDO, no alignment loss | 1 | 25.1 | 25.1 | 42.1 | 8.1 | 45.3 | 59.5 | 68.9 | 5.72 | 57.3 % | 49 |
| **PaDO (full)** | 2 | **38.0** | 37.6 / 38.4 | 58.6 | **17.5** | 49.3 | 60.7 | **70.7** | 2.58 | **78.0 %** | 59 |

(x100 except fused and latency. Latency: forward + panoptic step, one scene, 1 CPU thread, idle machine; the Python
post-processing makes it noisy, +-15 ms between seeds.)

* **Headline:** PaDO 38.0 PQ on things vs 36.8 bottom-up (+3 % relative) and 35.5 separate decoding (+7 %). The seed
  ranges do not overlap (37.6-38.4 vs 36.7-37.0 vs 34.8-36.1), but two seeds is thin evidence.
* **Where the gain comes from:** pedestrians (17.5 vs 10.6 / 11.5). On **cars the bottom-up baseline is better**
  (63.1 vs 58.6). Stuff and mIoU are slightly lower for PaDO (60.7 vs 61.9 mIoU): "competitive", as the abstract says.
* **Queries detect better:** query models reach ~70 mAP vs 61.6 for heatmap peaks alone.
* **Boxes and voxels agree more:** 78 % of PaDO's car/ped voxels sit inside one of its own boxes of the same class,
  vs 65.6 % with separate decoding.
* **The alignment loss carries the most weight here:** without it PaDO falls from 37.6 to 25.1 (seed 0 vs seed 0),
  with twice the fused instances (5.7 vs 2.5 per 100).
* **Not reproduced:** joint interaction *without* tokens (33.3) scored below no interaction at all (35.3); only
  interaction + tokens + alignment together (37.6, same seed) beat the baselines. One seed each, so these two are within plausible seed
  noise (separate's two seeds differ by 1.3).
* **Tight parked cars** (348 scenes) were supposed to be the bottom-up method's weak spot. They are not, here: all
  methods lose ~1 point there, and PaDO's fused-instance rate on them (3.1 per 100) is close to bottom-up (3.6).
* **Cost:** 2x the latency of bottom-up (59 vs 24 ms) and 2x the parameters (790 k vs 405 k); the second lift is
  most of it.

| Claim (abstract) | This toy |
|---|---|
| Joint detection-occupancy queries beat occupancy-side cues and separate decoding | **Partly:** +1.2 / +2.5 PQ (things), from pedestrians; cars favour bottom-up |
| Interaction tokens feeding image features help | **Yes, in combination:** removing them costs 4.3 PQ (seed 0); interaction without them does not help |
| Alignment loss reduces box-voxel mismatch | **Yes:** agreement 78.5 % vs 57.3 % without it; PQ 37.6 vs 25.1 (seed 0) |
| Competitive semantic occupancy and detection | **Yes:** mIoU 60.7 vs 61.9, best detection mAP |
| 21.8 / 23.5 RayPQ on Occ3D-nuScenes, +24.6 % | **Not comparable** (synthetic world, voxel PQ, 5 epochs) |

### Changes along the way (all before the reported runs)
1. A first lift with `grid_sample` + scatter cost 0.8 s per step on its own; a nearest-pixel `index_select` with a
   precomputed voxel-to-pixel table brought PaDO to ~1 s per step at batch 8.
2. The BEV decoder was moved from 64 x 64 to 32 x 32 with a pixel shuffle back to 64 x 64.
3. Mask and alignment losses are computed only on voxels within 1 m of an object (not all 32,768).
4. A scene-generator bug let pedestrians spawn outside the grid with zero voxels; fixed and all data regenerated
   before training.

### Reading it honestly
* The paper's main idea survives the toy, but small: about 1-2.5 PQ points, not 24.6 %. My baselines share PaDO's
  backbone and training budget, which a cross-paper comparison does not.
* The gain is pedestrian-driven; the small objects benefit from an explicit query, the cars from dense grouping.
* The two ablations that do not reproduce are single-seed; the ordering among the four non-full PaDO variants could
  change with more seeds.
* Toy limits: tiny images, fixed rig, no time sequence, synthetic textures, 5 epochs, 2 seeds, abstract-only rebuild.

## Core module (`pado/models.py`)
The full file is in the repo; the interaction layer, the tokens and the alignment loss are below, with shapes.

```python
class InteractionLayer(nn.Module):
    """Query-level interaction. joint=True: detection and occupancy queries update each other in the same layer.
    joint=False ('separate'): detection reads occupancy, occupancy is untouched."""

    def __init__(self, joint: bool, d: int = D_MODEL):
        super().__init__()
        self.joint = joint
        self.sa = nn.MultiheadAttention(d, 4, batch_first=True)
        self.d_from_o = nn.MultiheadAttention(d, 4, batch_first=True)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn_d = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        if joint:
            self.o_from_d = nn.MultiheadAttention(d, 4, batch_first=True)
            self.m1, self.m2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ffn_o = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, D, dpos, O, opos):
        """D (B, Nq, d) detection queries + dpos; O (B, 256, d) occupancy queries + opos."""
        q = self.n1(D) + dpos
        D = D + self.sa(q, q, D)[0]
        D = D + self.d_from_o(self.n2(D) + dpos, O + opos, O)[0]          # detection <- occupancy
        if self.joint:
            O = O + self.o_from_d(self.m1(O) + opos, D + dpos, D)[0]      # occupancy <- detection (same layer)
            O = O + self.ffn_o(self.m2(O))
        D = D + self.ffn_d(self.n3(D))
        return D, O


class InteractionTokens(nn.Module):
    """N_TOK learnable tokens gather the shared detection + occupancy context, then image features attend to them."""

    def __init__(self, d: int = D_MODEL):
        super().__init__()
        self.tok = nn.Parameter(torch.randn(1, N_TOK, d) * 0.1)
        self.gather = nn.MultiheadAttention(d, 4, batch_first=True)
        self.n = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.pix_q = nn.Linear(C_IMG, d)
        self.inject = nn.MultiheadAttention(d, 4, batch_first=True)
        self.out = nn.Linear(d, C_IMG)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)                                     # starts as identity on image features

    def forward(self, D, dpos, O, opos, feat):
        """feat (B*4, C, h, w) -> refreshed feat, tokens (B, N_TOK, d)."""
        B = D.shape[0]
        kv = torch.cat([D + dpos, O + opos], 1)
        T = self.tok.expand(B, -1, -1)
        T = T + self.gather(T, kv, torch.cat([D, O], 1))[0]
        T = T + self.ffn(self.n(T))                                       # (B, N_TOK, d)
        pix = feat.flatten(2).transpose(1, 2)                             # (B*4, h*w, C)
        Tv = T.repeat_interleave(N_CAM, 0)                                # each view sees its sample's tokens
        upd = self.inject(self.pix_q(pix), Tv, Tv)[0]                     # (B*4, h*w, d)
        feat = feat + self.out(upd).transpose(1, 2).reshape_as(feat)
        return feat, T


def soft_boxes(box, pts, tau=0.15):
    """box (m, 8) predicted (x, y, z, log l, log w, log h, sin, cos); pts (n, 3) -> soft inside-ness (m, n)."""
    dx, dy, dz = pts[None, :, 0] - box[:, 0:1], pts[None, :, 1] - box[:, 1:2], pts[None, :, 2] - box[:, 2:3]
    s, c = box[:, 6:7], box[:, 7:8]
    a, bb = c * dx + s * dy, -s * dx + c * dy
    l, w, h = box[:, 3:4].exp(), box[:, 4:5].exp(), box[:, 5:6].exp()
    return (torch.sigmoid((l / 2 - a.abs()) / tau) * torch.sigmoid((w / 2 - bb.abs()) / tau)
            * torch.sigmoid((h / 2 - dz.abs()) / tau))

# inside compute_loss, per sample b, for matched (query qi, GT gi) pairs, on voxels near objects (ridx):
#   logit = e_v . m_q / sqrt(E)                       (n, Nq)  voxel-to-query affinity
#   a     = softmax_q(logit)[:, qi].T                 (m, n)   soft instance assignment
#   s_c   = softmax_class(occ)[class of gi]           (m, n)   semantic belief in the query's class
#   bq    = soft_boxes(pred_box[qi], voxel centres)   (m, n)   inside the PREDICTED box
#   L_align = mean_q  sum_v |a * s_c - bq| * R / sum_v R    (R = voxels within 1 m of the GT object)
```

`simulate.py` (the OpenCV overlay) and the rest of the repo are in day-101-pado.zip.
