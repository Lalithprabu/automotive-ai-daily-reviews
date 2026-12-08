"""Real-time synthetic "AI in action" clip (OpenCV): Gaussian-evolution occupancy forecasting.

One continuous drive (seed 93, fixed before rendering): the ego drives north at up to 9 m/s towards a signalised
intersection 35 m ahead. Every 0.1 s the models see ONLY the last 1 s of perception (3 frames of semantic
Gaussians, aligned to the current ego frame) and forecast the next 3 s.

    left    INPUT: history rasters of the perceived Gaussians (older = dimmer) + the current Gaussians (dots)
    middle  PREDICTION vs GROUND TRUTH: EvoGauss-lite evolves every Gaussian for 3 s (dot trails, cyan -> magenta),
            its rendered 3 s occupancy (magenta fill), the TRUE 3 s footprints (white outlines), the true paths
            (white lines), predicted ego path (green) vs true ego path (white dots)
    right   the same Gaussians at +3 s from the model trained WITHOUT the local-consistency loss (structural drift),
            live telemetry of IoU at +2 s (EvoGauss-lite / w/o consistency / ConvGRU dense / tracker + CV),
            and the held-out numbers
    bottom  held-out mIoU vs horizon for each model

    python simulate.py --out assets/evogauss_simulation.gif --mp4 assets/evogauss_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import baseline_out
from evogauss.sim import G, T_FUT, make_sample, make_scene, objects_at, corners, pose
from train import ROOT, KEYS, T, batch, model_from_ckpt, run_model

W, H = 1280, 720
PX = 8
FPS = 10
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), evo=(255, 110, 230), nolc=(80, 170, 255),
           dense=(170, 170, 170), cv=(90, 220, 220), gt=(90, 225, 90), panel=(70, 70, 70))
CLS_COL = [(60, 140, 255), (80, 255, 255), (170, 170, 170)]                    # BGR vehicle / pedestrian / structure
RAMP = [(255, 230, 0), (255, 200, 40), (255, 160, 90), (255, 120, 150), (255, 90, 200), (255, 60, 255)]


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


def P(x, y, px=PX):
    return int(round((x + 24) * px)), int(round((24 - y) * px))


def draw_ego(img, px=PX):
    c = P(0, 0, px)
    cv2.rectangle(img, (c[0] - int(0.95 * px), c[1] - int(2.25 * px)), (c[0] + int(0.95 * px), c[1] + int(2.25 * px)), (255, 255, 255), -1)
    cv2.arrowedLine(img, (c[0], c[1] - 4), (c[0], c[1] - int(3.5 * px)), (40, 40, 40), 2, tipLength=0.4)


def gt_outlines(img, sc, t0, dt, px=PX, col=(255, 255, 255)):
    for cls, x, y, h, L, Wd, _ in objects_at(sc, t0 + dt, t0):
        if cls == 2 or abs(x) > 26 or abs(y) > 26:
            continue
        c = corners(x, y, h, max(L, 0.8), max(Wd, 0.8))
        cv2.polylines(img, [np.array([P(*p, px) for p in c], np.int32)], True, col, 1, cv2.LINE_AA)


def gt_paths(img, sc, t0, px=PX):
    for a in sc["agents"]:
        pts = []
        for dt in np.arange(0, 3.01, 0.25):
            x, y, _ = pose(a, t0 + dt, sc["tg"])
            pts.append((x, y))
        pts = np.array(pts)
        e0 = pose(sc["ego"], t0, sc["tg"])[:2]
        pts -= e0
        if np.linalg.norm(pts[-1] - pts[0]) < 1.5 or np.abs(pts[0]).max() > 24:
            continue
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(img, P(*p, px), P(*q, px), (255, 255, 255), 1, cv2.LINE_AA)


def input_panel(s):
    r = s["raster"].astype(np.float32) / 255.0                                       # (3, C, G, G)
    img = np.zeros((G, G, 3), np.float32)
    for f, a in enumerate((0.3, 0.55, 1.0)):
        for c in range(3):
            img = np.maximum(img, a * r[f, c][..., None] * np.array(CLS_COL[c], np.float32))
    img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (G * PX, G * PX), interpolation=cv2.INTER_NEAREST)
    m = s["gmask"]
    for p, c in zip(s["gpos"][m], s["gcls"][m]):
        cv2.circle(img, P(*p), 2, (255, 255, 255) if c < 2 else (110, 110, 110), -1, cv2.LINE_AA)
    draw_ego(img)
    return img


def pred_panel(sc, t0, s, out):
    img = np.zeros((G * PX, G * PX, 3), np.uint8)
    occ3 = out["occ"][0, -1].numpy()                                                 # (C, G, G)
    fill = np.zeros((G, G, 3), np.float32)
    fill[occ3[2] > 0.5] = (55, 55, 55)
    fill[(occ3[0] > 0.5) | (occ3[1] > 0.5)] = (110, 40, 110)
    img[:] = cv2.resize(fill.astype(np.uint8), (G * PX, G * PX), interpolation=cv2.INTER_NEAREST)
    gt_paths(img, sc, t0)
    gt_outlines(img, sc, t0, 3.0)
    mu = out["mu"][0].numpy()                                                         # (S, N, 2)
    m = s["gmask"] & (s["gcls"] < 2)
    for i in np.nonzero(m)[0]:
        prev = P(*s["gpos"][i])
        for k in range(len(T_FUT)):
            q = P(*mu[k, i])
            cv2.line(img, prev, q, RAMP[k], 1, cv2.LINE_AA)
            prev = q
        cv2.circle(img, prev, 2, RAMP[-1], -1, cv2.LINE_AA)
    eg, eg_gt = out["ego"][0].numpy(), s["ego_fut"]
    for k in range(len(T_FUT)):
        cv2.circle(img, P(*eg_gt[k]), 3, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(img, P(*eg[k]), 2, (90, 255, 90), -1, cv2.LINE_AA)
    draw_ego(img)
    return img


def drift_panel(sc, t0, s, out, px=5):
    img = np.zeros((G * px, G * px, 3), np.uint8)
    gt_outlines(img, sc, t0, 3.0, px)
    mu = out["mu"][0, -1].numpy()
    m = s["gmask"] & (s["gcls"] < 2)
    for i in np.nonzero(m)[0]:
        cv2.circle(img, P(*mu[i], px), 2, COL["nolc"], -1, cv2.LINE_AA)
    draw_ego(img, px)
    return img


def obj_drift(s, mu3):
    oid, m = s["goid"], s["gmask"] & (s["gcls"] == 0)
    same = (oid[:, None] == oid[None]) & m[:, None] & m[None] & ~np.eye(len(oid), dtype=bool)
    if not same.any():
        return 0.0
    d0 = np.linalg.norm(s["gpos"][:, None] - s["gpos"][None], axis=-1)
    d3 = np.linalg.norm(mu3[:, None] - mu3[None], axis=-1)
    return float(np.abs(d3 - d0)[same].mean())


class Plot:
    def __init__(self, img, x0, y0, w, h, xlim, ylim, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xlim, ylim
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 15), 0.38)
        self.gx, self.gy, self.gw, self.gh = x0 + 34, y0 + 24, w - 44, h - 40

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys, xs, fmt="{:.0f}"):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (48, 48, 48), 1)
            put(self.img, f"{y:.0f}", (self.x0 + 6, p[1] + 4), 0.3, COL["dim"])
        for x in xs:
            p = self.P(x, self.yl[0])
            put(self.img, fmt.format(x), (p[0] - 6, self.gy + self.gh + 12), 0.3, COL["dim"])

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


def iou(pr, gt):
    u = (pr | gt).sum()
    return 100.0 * (pr & gt).sum() / u if u else 100.0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/evogauss_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    Sm = json.load(open(ROOT / "results/summary.json"))
    evo, _ = model_from_ckpt("full_s0")
    nolc, _ = model_from_ckpt("nolc_s0")
    dense, _ = model_from_ckpt("dense_s0")
    sc = make_scene(np.random.default_rng(93), t_lo=-1.5, t_hi=a.seconds + 3.5, inter=True, d_int=35.0, ego_v0=9.0, density=1.1)
    orng = np.random.default_rng(7)
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    frames, hist = [], dict(t=[], evo=[], nolc=[], dense=[], cv=[])
    drifts = dict(evo=[], nolc=[])

    def emit(f, n=1):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            frames.append(rgb)
            if a.show:
                cv2.imshow("EvoGauss-lite", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 93 - EvoGauss: forecast occupancy by EVOLVING the scene's Gaussians, and keep every object rigid", (70, 260), 0.72, COL["txt"], 2)
    put(title, "camera-LiDAR semantic Gaussians -> recurrent evolution (+ ego trajectory) -> rendered occupancy at 1 / 2 / 3 s",
        (130, 310), 0.55, COL["evo"], 1)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.00716 (paper: 3D Gaussians on Occ3D-nuScenes)",
        (170, 360), 0.55, COL["dim"])
    emit(title, 15)
    n_steps = int(round(a.seconds / 0.1))
    V = Sm["variants"]
    for step in range(n_steps + 1):
        t0 = round(step * 0.1, 3)
        s = make_sample(sc, t0, orng)
        b = batch({k: s[k][None] for k in KEYS}, np.arange(1))
        oe = run_model(evo, "evo", b)
        on = run_model(nolc, "evo", b)
        od = run_model(dense, "dense", b)
        oc = baseline_out("cv", b)
        gt2 = s["occ"][4].any(0) > 0
        hist["t"].append(t0)
        for k, o in (("evo", oe), ("nolc", on), ("dense", od), ("cv", oc)):
            hist[k].append(iou(o["occ"][0, 3].numpy().max(0) > 0.5, gt2))
        drifts["evo"].append(obj_drift(s, oe["mu"][0, -1].numpy()))
        drifts["nolc"].append(obj_drift(s, on["mu"][0, -1].numpy()))
        img = np.full((H, W, 3), 22, np.uint8)
        light = "NS green" if sc["ns_green"](t0) else "NS red"
        put(img, "Day 93 - EvoGauss-lite: evolve semantic Gaussians 3 s ahead, render occupancy, predict the ego path",
            (12, 24), 0.55, COL["hd"])
        put(img, f"t = {t0:4.1f} s   ego speed {np.linalg.norm(s['ego_hist'][1]) / 0.5:4.1f} m/s   intersection ahead ({light})   48 m x 48 m BEV",
            (12, 46), 0.4, COL["dim"])
        y0 = 62
        img[y0:y0 + G * PX, 12:12 + G * PX] = input_panel(s)
        put(img, "INPUT: perceived Gaussians, last 1 s (older = dimmer)", (12, y0 + G * PX + 18), 0.4)
        put(img, "orange vehicle   yellow pedestrian   grey structure   dots = current Gaussians", (12, y0 + G * PX + 36), 0.34, COL["dim"])
        img[y0:y0 + G * PX, 408:408 + G * PX] = pred_panel(sc, t0, s, oe)
        put(img, "PREDICTION vs GROUND TRUTH (next 3 s)", (408, y0 + G * PX + 18), 0.4)
        lx = 408
        for k, c in enumerate(RAMP):
            cv2.rectangle(img, (lx, y0 + G * PX + 27), (lx + 10, y0 + G * PX + 37), c, -1)
            put(img, f"{T_FUT[k]:.1f}", (lx + 12, y0 + G * PX + 36), 0.3, COL["dim"])
            lx += 40
        put(img, "fill: rendered 3 s occupancy", (lx + 4, y0 + G * PX + 36), 0.32, COL["dim"])
        put(img, "outline: TRUE 3 s footprint   line: TRUE path   green: ego forecast", (408, y0 + G * PX + 52), 0.34, COL["dim"])
        # ---- right: drift panel
        x0 = 806
        dp = drift_panel(sc, t0, s, on)
        img[y0:y0 + dp.shape[0], x0:x0 + dp.shape[1]] = dp
        put(img, "w/o local consistency", (x0 + 250, y0 + 16), 0.42, COL["nolc"])
        put(img, "Gaussians at +3 s", (x0 + 250, y0 + 34), 0.38, COL["dim"])
        put(img, "vs TRUE footprints", (x0 + 250, y0 + 50), 0.38, COL["dim"])
        put(img, "shape drift at +3 s", (x0 + 250, y0 + 86), 0.38, COL["txt"])
        put(img, "(|d_ij(3 s) - d_ij(0)|,", (x0 + 250, y0 + 102), 0.34, COL["dim"])
        put(img, " same-vehicle pairs)", (x0 + 250, y0 + 116), 0.34, COL["dim"])
        put(img, f"EvoGauss-lite  {drifts['evo'][-1]:.2f} m", (x0 + 250, y0 + 140), 0.4, COL["evo"])
        put(img, f"w/o consistency {drifts['nolc'][-1]:.2f} m", (x0 + 250, y0 + 160), 0.4, COL["nolc"])
        put(img, "held-out:", (x0 + 250, y0 + 190), 0.36, COL["dim"])
        put(img, f"{V['full']['mean']['drift']:.2f} m vs {V['nolc']['mean']['drift']:.2f} m", (x0 + 250, y0 + 206), 0.38, COL["txt"])
        # ---- telemetry
        pl = Plot(img, x0, y0 + 250, W - 10 - x0, 180, (0, a.seconds), (0, 100), "occupancy IoU at +2.0 s (%) - live")
        pl.grid((0, 50, 100), range(0, int(a.seconds) + 1, 2))
        for k in ("cv", "dense", "nolc", "evo"):
            pl.line(hist["t"], hist[k], COL[k])
        lab = (("evo", "EvoGauss"), ("nolc", "w/o LC"), ("dense", "ConvGRU"), ("cv", "track+CV"))
        for j, (k, nm) in enumerate(lab):
            put(img, f"{nm} {hist[k][-1]:.0f}", (x0 + 6 + 116 * j, y0 + 250 + 196), 0.36, COL[k])
        yb = y0 + 470
        put(img, "held-out (1,000 synthetic scenes), mean over 1/2/3 s", (x0, yb), 0.38, COL["hd"])
        P_ = Sm["per"]
        for j, (nm, m, c) in enumerate((("EvoGauss-lite", V["full"]["mean"], COL["evo"]),
                                        ("w/o local consistency", V["nolc"]["mean"], COL["nolc"]),
                                        ("ConvGRU dense", V["dense"]["mean"], COL["dense"]),
                                        ("tracker + const. velocity", P_["cv_fusion"], COL["cv"]))):
            put(img, f"{nm:26s} mIoU {m['miou']:5.1f}  IoU {m['iou']:5.1f}", (x0, yb + 20 + 18 * j), 0.38, c)
        if "cam" in V:
            put(img, f"camera-only init: mIoU {V['cam']['mean']['miou']:.1f}  IoU {V['cam']['mean']['iou']:.1f}", (x0, yb + 20 + 18 * 4), 0.38, COL["dim"])
        # ---- bottom: held-out mIoU vs horizon
        ph = Plot(img, 12, 520, 470, 178, (0.5, 3.0), (55, 80), "held-out IoU (%) vs forecast horizon (s), 1,000 scenes")
        ph.grid((55, 65, 75), T_FUT, "{:.1f}")
        curves = (("EvoGauss-lite", V["full"]["mean"]["iou_curve"], COL["evo"]),
                  ("w/o local consistency", V["nolc"]["mean"]["iou_curve"], COL["nolc"]),
                  ("ConvGRU dense", V["dense"]["mean"]["iou_curve"], COL["dense"]),
                  ("tracker + CV", P_["cv_fusion"]["iou_curve"], COL["cv"]),
                  ("persistence", P_["persist_fusion"]["iou_curve"], (90, 90, 200)))
        for j, (nm, cv, col) in enumerate(curves):
            ph.line(T_FUT, cv, col)
            put(img, f"{nm}: {cv[1]:.1f} at 1 s -> {cv[-1]:.1f} at 3 s", (496, 548 + 20 * j), 0.38, col)
        put(img, "SYNTHETIC 2D world and a 0.1 M-parameter model - a toy of arXiv 2612.00716 (paper: camera-LiDAR 3D Gaussians, "
                 "Occ3D-nuScenes), not the authors' model or data", (12, 712), 0.35, COL["dim"])
        emit(img)
    emit(cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), 10)
    if writer is not None:
        writer.close()
    gif = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames[::2]]
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    cv2.imwrite(str(ROOT / "assets/still.png"), cv2.cvtColor(frames[15 + 50], cv2.COLOR_RGB2BGR))
    info = dict(mean_iou_2s={k: float(np.mean(v)) for k, v in hist.items() if k != "t"},
                mean_drift_3s={k: float(np.mean(v)) for k, v in drifts.items()})
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
