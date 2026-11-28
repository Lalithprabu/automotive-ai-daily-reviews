"""Real-time synthetic "AI in action" clip: 4D semantic occupancy forecasting around a driving ego vehicle.
Baseline (height-channelized AE + plain autoregressive forecaster) vs GeoTex-style (joint height/column AE +
relational memory + target-referenced residuals; the decoder-only adaptation is NOT used in the clip because it hurt
in this toy, see README).  Both run live on every frame.

Layout 1280 x 720 (BGR; one frame = one 0.5 s world step, played at 4 fps):
  top row    isometric voxel views: INPUT (observed now) | GROUND TRUTH at t + H | BASELINE at t + H | GeoTex at t + H
  middle     bird's-eye views: tracker boxes + 1 s history trails | true future paths (H) | error maps for both models
             (grey = correct occupied, red = false positive, blue = missed)
  bottom     live mIoU@H per frame for both models | mIoU vs horizon for the current frame | held-out table
H = 2.0 s (4 frames ahead) by default.

    python simulate.py --out assets/geotex_simulation.gif --mp4 assets/geotex_simulation.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import counts, scores
from gt.model import ChannelAE, GeoTexAE
from gt.scene import DT, EGO_X, T_FUT, T_OBS, X, Y, Z, rollout
from train import CK, load_fc

ROOT = Path(__file__).resolve().parent
PAL = np.array([(0, 0, 0), (90, 90, 96), (150, 150, 170), (70, 120, 80), (120, 150, 185), (60, 170, 60),
                (60, 160, 240), (40, 90, 230), (220, 80, 220), (210, 210, 60)], np.float32)    # BGR per class
COL = dict(base=(80, 80, 240), geo=(255, 170, 40), gt=(90, 230, 90), txt=(235, 235, 235), dim=(150, 150, 150))
NAMES = ["", "road", "sidewalk", "terrain", "building", "vegetation", "car", "truck", "pedestrian", "overhead"]


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


# --------------------------------------------------------------------------------------------- models
class Pair:
    def __init__(self, seed=0):
        self.m = {}
        for key, ae, ck, cfg in (("base", ChannelAE, "ae_chan.pt", "ar"),
                                 ("geo", GeoTexAE, "ae_geo.pt", "full")):
            a = ae()
            a.load_state_dict(torch.load(CK / ck, map_location="cpu"))
            self.m[key] = (a.eval(), load_fc("chan" if key == "base" else "geo", cfg, seed))

    @torch.no_grad()
    def __call__(self, obs, dx):
        """obs (T_OBS, Z, X, Y) uint8, dx (T_OBS + T_FUT,) -> {key: (T_FUT, Z, X, Y)}"""
        o = torch.from_numpy(obs.astype(np.int64))
        d = torch.from_numpy(dx.astype(np.float32))[None].clone()
        d[:, 0] = 0
        out = {}
        for k, (a, f) in self.m.items():
            z = f(a.encode(o)[None], d)[0]
            out[k] = a.decode(z).argmax(1).numpy().astype(np.uint8)
        return out


def miou(pred, gt):
    return scores(counts(pred[None], gt[None])[None])["miou"]


# --------------------------------------------------------------------------------------------- drawing
def iso(occ, w=306, h=196, s=7.8):
    """Painter's-algorithm voxel render, viewer behind-right-above the ego.  occ (Z, X, Y)."""
    img = np.full((h, w, 3), 24, np.uint8)
    cx, cy = w * 0.58, h - 6

    def P(x, y, z):
        return (cx + (y - 16) * s * 0.78 - x * s * 0.30, cy - x * s * 0.44 - z * s * 0.85)

    zz, xx, yy = np.nonzero(occ)
    order = np.lexsort((zz, yy, -xx))
    pad = np.zeros((Z + 1, X + 1, Y + 1), bool)
    pad[:Z, :X, :Y] = occ > 0
    for i in order:
        z, x, y = zz[i], xx[i], yy[i]
        c = PAL[occ[z, x, y]]
        top = [P(x, y, z + 1), P(x + 1, y, z + 1), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)]
        if not pad[z + 1, x, y]:
            cv2.fillConvexPoly(img, np.int32(top), tuple(int(v) for v in c * 1.0))
        if z > 0:
            if x == 0 or not pad[z, x - 1, y]:                      # back face (-x, toward the viewer)
                f = [P(x, y, z), P(x, y + 1, z), P(x, y + 1, z + 1), P(x, y, z + 1)]
                cv2.fillConvexPoly(img, np.int32(f), tuple(int(v) for v in c * 0.62))
            if not pad[z, x, y + 1]:                                 # +y side face
                f = [P(x, y + 1, z), P(x + 1, y + 1, z), P(x + 1, y + 1, z + 1), P(x, y + 1, z + 1)]
                cv2.fillConvexPoly(img, np.int32(f), tuple(int(v) for v in c * 0.8))
    e = [P(EGO_X - 2, 14, 0.2), P(EGO_X + 2, 14, 0.2), P(EGO_X + 2, 16, 0.2), P(EGO_X - 2, 16, 0.2)]
    cv2.polylines(img, [np.int32(e)], True, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def top_class(occ):
    out = np.zeros(occ.shape[1:], np.uint8)
    for z in range(occ.shape[0]):
        out = np.where(occ[z] > 0, occ[z], out)
    return out


S_BEV = 6                                                            # px per cell; forward x is up


def bev_px(x, y):
    return int((y + 0.5) * S_BEV), int((X - x - 0.5) * S_BEV)


def bev(occ):
    img = PAL[top_class(occ)][::-1].astype(np.uint8)                 # (X, Y, 3), forward up
    img = cv2.resize(img, (Y * S_BEV, X * S_BEV), interpolation=cv2.INTER_NEAREST)
    return (img * 0.75).astype(np.uint8)


def ego_mark(img):
    p0, p1 = bev_px(EGO_X + 1.5, 14), bev_px(EGO_X - 2, 16)
    cv2.rectangle(img, p0, p1, (255, 255, 255), -1)


def boxes_panel(occ, boxes_hist):
    """Input BEV + tracker boxes (vehicles, pedestrians) with their 1 s history trails."""
    img = bev(occ)
    ego_mark(img)
    now = {b[0]: b for b in boxes_hist[-1]}
    for i, b in now.items():
        _, k, x, y, l, w = b
        if not (-l < x < X and 0 <= y < Y):
            continue
        col = (60, 220, 255) if k != 8 else (230, 120, 255)
        trail = [bb for fr in boxes_hist for bb in fr if bb[0] == i]
        pts = [bev_px(bb[2] + bb[4] / 2 - 0.5, bb[3] + bb[5] / 2 - 0.5) for bb in trail]
        for a, c in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, c, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, bev_px(x + l - 0.5, y - 0.5), bev_px(x - 0.5, y + w - 0.5), col, 1)
        if k != 8:
            put(img, f"#{i}", (bev_px(x + l, y)[0] - 2, bev_px(x + l, y)[1] - 2), 0.28, col)
    return img


def paths_panel(occ_future, boxes_now, boxes_fut, ex_shift):
    """True occupancy at t+H plus each agent's true path from now to t+H, both in the t+H ego frame."""
    img = bev(occ_future)
    ego_mark(img)
    fut = {b[0]: b for b in boxes_fut[-1]}
    for b in boxes_now:
        i = b[0]
        if i not in fut or b[1] == 8:
            continue
        pts = []
        for fr, sh in zip([boxes_now] + boxes_fut, ex_shift):
            bb = {q[0]: q for q in fr}[i]
            pts.append(bev_px(bb[2] - sh + bb[4] / 2 - 0.5, bb[3] + bb[5] / 2 - 0.5))
        if not any(0 <= p[1] < X * S_BEV for p in pts):
            continue
        for a, c in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, c, COL["gt"], 2, cv2.LINE_AA)
        cv2.circle(img, pts[-1], 3, COL["gt"], -1, cv2.LINE_AA)
    return img


def err_panel(pred, gt):
    """Above-ground error map (z >= 1): what stands on the street.  Ground voxels are shown dark."""
    tp_, tg_ = top_class(pred[1:]), top_class(gt[1:])
    po, go = tp_ > 0, tg_ > 0
    img = np.full((X, Y, 3), 34, np.uint8)
    ok = po & go & (tp_ == tg_)
    img[ok] = (PAL[tp_[ok]] * 0.9).astype(np.uint8)                  # right class: its own colour
    img[po & go & ~ok] = (235, 235, 235)                             # occupied, wrong class: white
    img[po & ~go] = (60, 60, 235)                                    # false positive: red
    img[~po & go] = (235, 150, 40)                                   # missed: blue
    img = cv2.resize(img[::-1], (Y * S_BEV, X * S_BEV), interpolation=cv2.INTER_NEAREST)
    ego_mark(img)
    return img


def legend(cv, x, y):
    put(cv, "voxels:", (x, y), 0.34, (200, 200, 200))
    x += 52
    for c in range(1, 10):
        cv2.rectangle(cv, (x, y - 8), (x + 9, y + 1), tuple(int(v) for v in PAL[c]), -1)
        put(cv, NAMES[c], (x + 12, y), 0.34, (200, 200, 200))
        x += 20 + int(len(NAMES[c]) * 5.7)
    put(cv, "| errors (above ground): own colour = right, white = wrong class, red = false positive, blue = missed",
        (x, y), 0.34, (200, 200, 200))


def frame_panel(cv, img, x0, y0, title, col=COL["txt"], sub=None):
    h, w = img.shape[:2]
    cv[y0:y0 + h, x0:x0 + w] = img
    cv2.rectangle(cv, (x0 - 1, y0 - 1), (x0 + w, y0 + h), col, 1)
    put(cv, title, (x0 + 2, y0 - 5), 0.4, col)
    if sub:
        put(cv, sub, (x0 + 5, y0 + h - 6), 0.38, (240, 240, 240))


def graph(cv, x0, y0, w, h, hb, hg, n, H):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, f"per-frame semantic mIoU of the forecast {H * DT:.1f} s ahead", (x0 + 6, y0 + 16), 0.42)
    gx, gy, gw, gh = x0 + 34, y0 + 26, w - 44, h - 58
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = int(gy + gh - v * gh)
        cv2.line(cv, (gx, yy), (gx + gw, yy), (48, 48, 48), 1)
        put(cv, f"{v:.2f}", (x0 + 2, yy + 4), 0.32, COL["dim"])
    for vals, col in ((hb, COL["base"]), (hg, COL["geo"])):
        pts = [(int(gx + i / max(n - 1, 1) * gw), int(gy + gh - v * gh)) for i, v in enumerate(vals)]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(cv, a, b, col, 2, cv2.LINE_AA)
    put(cv, f"baseline  clip mean {np.mean(hb):.3f}", (x0 + 8, y0 + h - 12), 0.4, COL["base"])
    put(cv, f"GeoTex-style  clip mean {np.mean(hg):.3f}", (x0 + w // 2, y0 + h - 12), 0.4, COL["geo"])


def horizon_plot(cv, x0, y0, w, h, cb, cg, S):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, "mIoU vs horizon: this frame (solid), test set (dashed)", (x0 + 6, y0 + 16), 0.38)
    gx, gy, gw, gh = x0 + 30, y0 + 26, w - 44, h - 50
    for v in (0.0, 0.5, 1.0):
        yy = int(gy + gh - v * gh)
        cv2.line(cv, (gx, yy), (gx + gw, yy), (48, 48, 48), 1)
        put(cv, f"{v:.1f}", (x0 + 4, yy + 4), 0.32, COL["dim"])
    for k in range(T_FUT):
        put(cv, f"{(k + 1) * DT:.1f}", (gx + k / (T_FUT - 1) * gw - 8, gy + gh + 14), 0.32, COL["dim"])
    for vals, col, dash in ((cb, COL["base"], False), (cg, COL["geo"], False),
                            (S["chan_ar"]["miou_h"], COL["base"], True), (S["geo_full"]["miou_h"], COL["geo"], True)):
        pts = [(int(gx + k / (T_FUT - 1) * gw), int(gy + gh - v * gh)) for k, v in enumerate(vals)]
        for j, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            if dash:
                m = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
                cv2.line(cv, a, m, col, 1, cv2.LINE_AA)
            else:
                cv2.line(cv, a, b, col, 2, cv2.LINE_AA)


def table(cv, x0, y0, w, h, s):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    S = s["scores"]
    put(cv, f"held-out: {s['n_windows']} synthetic sequences, avg over 0.5-3.0 s", (x0 + 6, y0 + 16), 0.4)
    put(cv, "mIoU    IoU    dyn", (x0 + 262, y0 + 34), 0.36, COL["dim"])
    rows = (("warp", "ego-warp persistence", COL["dim"]), ("chan_ar", "baseline: channelized + AR", COL["base"]),
            ("geo_ar", "+ GeoTex representation", COL["dim"]), ("geo_res", "+ residuals", COL["dim"]),
            ("geo_full", "+ memory (GeoTex-style, shown)", COL["geo"]),
            ("geo_full_da", "+ decoder adaptation (weighted)", COL["dim"]),
            ("recon_geo", "ceiling: AE of true future", COL["gt"]))
    for j, (k, lab, col) in enumerate(rows):
        if k not in S:
            continue
        yy = y0 + 50 + j * 20
        put(cv, lab, (x0 + 6, yy), 0.37, col)
        put(cv, f"{S[k]['miou']:.3f}  {S[k]['iou']:.3f}  {S[k]['dyn']:.3f}", (x0 + 258, yy), 0.37, col)
    put(cv, "dyn = mean IoU of car / truck / pedestrian", (x0 + 6, y0 + h - 8), 0.33, COL["dim"])


# --------------------------------------------------------------------------------------------- scenes
def make_scene(seed, n):
    rng = np.random.default_rng(seed)
    return rollout(rng, T_OBS + n + T_FUT, agents=True)


def score_seed(seed, pair, n=8, H=4):
    occ, dx, ex, _ = make_scene(seed, n)
    rb, rg = [], []
    for t in range(T_OBS - 1, T_OBS - 1 + n):
        pr = pair(occ[t - T_OBS + 1:t + 1], dx[t - T_OBS + 1:t + T_FUT + 1])
        rb.append(miou(pr["base"][H - 1], occ[t + H]))
        rg.append(miou(pr["geo"][H - 1], occ[t + H]))
    return float(np.mean(rb)), float(np.mean(rg))


def clip(seed, pair, S, label, note, frames, n=32, H=4):
    occ, dx, ex, boxes = make_scene(seed, n)
    hb, hg = [], []
    for f, t in enumerate(range(T_OBS - 1, T_OBS - 1 + n)):
        pr = pair(occ[t - T_OBS + 1:t + 1], dx[t - T_OBS + 1:t + T_FUT + 1])
        gt = occ[t + H]
        cb = [miou(pr["base"][k], occ[t + 1 + k]) for k in range(T_FUT)]
        cg = [miou(pr["geo"][k], occ[t + 1 + k]) for k in range(T_FUT)]
        hb.append(cb[H - 1])
        hg.append(cg[H - 1])
        cv = np.full((720, 1280, 3), 22, np.uint8)
        put(cv, f"{label}: {note}   t = {f * DT:.1f} s   ego {dx[t] / DT:.1f} cells/s", (12, 18), 0.5, (120, 220, 255))
        frame_panel(cv, iso(occ[t]), 12, 40, "INPUT: occupancy observed now (t)")
        frame_panel(cv, iso(gt), 328, 40, f"GROUND TRUTH at t + {H * DT:.1f} s", COL["gt"])
        frame_panel(cv, iso(pr["base"][H - 1]), 644, 40, "BASELINE: channelized AE + AR", COL["base"],
                    sub=f"mIoU {cb[H - 1]:.2f}")
        frame_panel(cv, iso(pr["geo"][H - 1]), 960, 40, "GeoTex-style forecast", COL["geo"], sub=f"mIoU {cg[H - 1]:.2f}")
        sh = [round(ex[t + k]) - round(ex[t + H]) for k in range(H + 1)]
        mids = [(12, boxes_panel(occ[t], boxes[t - T_OBS + 1:t + 1]), "INPUT BEV: tracker boxes + 1 s trails", COL["txt"]),
                (328, paths_panel(gt, boxes[t], boxes[t + 1:t + H + 1], sh), f"TRUE paths now -> t+{H * DT:.1f} s",
                 COL["gt"]),
                (644, err_panel(pr["base"][H - 1], gt), "BASELINE error map", COL["base"]),
                (960, err_panel(pr["geo"][H - 1], gt), "GeoTex-style error map", COL["geo"])]
        for x0, img, title, col in mids:
            img = img[:, (img.shape[1] - 192) // 2:][:, :192]
            frame_panel(cv, img, x0 + 57, 262, title, col)
        graph(cv, 12, 470, 470, 214, hb, hg, n, H)
        horizon_plot(cv, 494, 470, 340, 214, cb, cg, S["scores"])
        table(cv, 846, 470, 422, 214, S)
        legend(cv, 12, 700)
        put(cv, "SYNTHETIC street and voxels, my re-implementation from the abstract of arXiv 2611.33693 - not the "
                "authors' model, data or benchmark", (12, 715), 0.34, COL["dim"])
        frames.append(cv)
    return dict(seed=seed, base=float(np.mean(hb)), geo=float(np.mean(hg)),
                base_wins_frames=int(np.sum(np.array(hb) > np.array(hg))), frames=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/geotex_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--pool", type=int, default=60)
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    pair = Pair()
    # clip selection rules, fixed before rendering:
    #   scene 1 RANDOM = seed 84
    #   scene 2 WIN  = median (by GeoTex - baseline mIoU@2 s over the first 8 frames) of pool seeds GeoTex wins
    #   scene 3 LOSS = median of pool seeds GeoTex loses (if none: its smallest advantage)
    pool = {sd: score_seed(sd, pair) for sd in range(3000, 3000 + a.pool)}
    diff = {sd: g - b for sd, (b, g) in pool.items()}
    wins = sorted([s for s, d in diff.items() if d > 0], key=diff.get)
    losses = sorted([s for s, d in diff.items() if d < 0], key=diff.get)
    win = wins[len(wins) // 2]
    loss = losses[len(losses) // 2] if losses else min(diff, key=diff.get)
    frames = []
    title = np.full((720, 1280, 3), 22, np.uint8)
    put(title, "Day 84 - GeoTex: forecasting the 3D world around the car", (250, 280), 0.95, COL["txt"], 2)
    put(title, "height-channelized forecaster vs GeoTex-style (joint column encoding + memory + residuals)",
        (150, 330), 0.62, COL["geo"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2611.33693", (335, 380), 0.68, COL["dim"], 1)
    frames += [title] * 6
    info = [clip(84, pair, S, "scene 1", "RANDOM street (seed 84)", frames, a.n)]
    info.append(clip(win, pair, S, "scene 2", f"SELECTED: median GeoTex WIN ({len(wins)} of {len(diff)} pool scenes)",
                     frames, a.n))
    note3 = (f"SELECTED: median GeoTex LOSS ({len(losses)} of {len(diff)} pool scenes)" if losses else
             f"SELECTED: GeoTex's SMALLEST advantage (0 losses in {len(diff)} pool scenes)")
    info.append(clip(loss, pair, S, "scene 3", note3, frames, a.n))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    imageio.mimsave(out, [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in rgb], duration=0.25, loop=0)
    if a.mp4:
        imageio.mimsave(ROOT / a.mp4, rgb, fps=4, codec="libx264", quality=7, macro_block_size=8)
    cv2.imwrite(str(out.with_name("still.png")), frames[6 + 12])
    clips = dict(info=info, n_pool=len(diff), n_win=len(wins), n_loss=len(losses),
                 pool_mean_base=float(np.mean([b for b, _ in pool.values()])),
                 pool_mean_geo=float(np.mean([g for _, g in pool.values()])), wins=wins, losses=losses)
    json.dump(clips, open(ROOT / "results/clips.json", "w"), indent=1)
    print(f"{len(frames)} frames -> {out}")
    print(json.dumps({k: v for k, v in clips.items() if k not in ("wins", "losses")}, indent=1))


if __name__ == "__main__":
    main()
