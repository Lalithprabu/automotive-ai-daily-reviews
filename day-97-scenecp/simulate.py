"""Real-time synthetic "AI in action" clip (OpenCV): object-level vs scene-level conformal BEV boxes on a drive.

A 10.5 s synthetic drive at 10 Hz (ego at 10 m/s). The weather goes clear -> rain -> fog, and each weather segment
carries its own persistent sensor bias (extrinsic yaw + range), exactly the shared, unobservable error that makes box
misses cluster within a scene. At every frame the frozen detector (family L, seed 0) refines every detected object's
box from its LiDAR returns and predicts per-axis scales; two calibrations (both fitted on the 1,500 calibration
scenes, never on this drive) expand the boxes:
    left   OBJECT-LEVEL CP, per-axis scales: 90 % of objects covered on average
    right  SCENE-LEVEL CP, per-axis scales: in >= 90 % of scenes, >= 90 % of the objects are covered
Each panel: grey dots = LiDAR returns, white = TRUE box, thin cyan = predicted box, thick orange / green = expanded
("guaranteed") box; red fill + "MISS" = the true box sticks out of the expanded box.
Right column: covered fraction per frame (with the 90 % line), running share of frames meeting it, median area ratio.

The drive (seed 7) was fixed before rendering and not selected; one drive is an illustration, the tables are the evidence.

    python simulate.py --out assets/scenecp_simulation.gif --mp4 assets/scenecp_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from scenecp.models import SceneConformalDetector, axis_excess, scores
from scenecp.world import CLASSES, COND, COND_CLUTTER, COND_KEEP, COND_NOISE, SIZE, box_corners, objects_to_detections
from train import ROOT, load_model

W, H, FPS = 1280, 720, 10
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), road=(52, 52, 52), lane=(120, 120, 120),
           pts=(170, 170, 170), gt=(255, 255, 255), pred=(255, 220, 0), obj=(0, 150, 255), scn=(90, 230, 90),
           bad=(60, 60, 255), panel=(70, 70, 70))
CCOL = {0: (60, 60, 60), 1: (90, 60, 40), 2: (80, 80, 80)}                  # condition band colours (BGR)
VX, VY, SC = (2.0, 60.0), (-26.0, 26.0), 8.2
BETA = 0.9


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class Panel:
    def __init__(self, x0, y0):
        self.x0, self.y0 = x0, y0
        self.w, self.h = int((VY[1] - VY[0]) * SC), int((VX[1] - VX[0]) * SC)

    def P(self, xy):
        xy = np.asarray(xy, float)
        return np.stack([self.x0 + (VY[1] - xy[..., 1]) * SC, self.y0 + (VX[1] - xy[..., 0]) * SC], -1).astype(np.int32)

    def background(self, img, title, col):
        cv2.rectangle(img, (self.x0, self.y0), (self.x0 + self.w, self.y0 + self.h), (28, 32, 28), -1)
        a, b = self.P([VX[1], 8.75]), self.P([VX[0], -8.75])
        cv2.rectangle(img, tuple(a), tuple(b), COL["road"], -1)
        for yl in (-5.25, -1.75, 1.75, 5.25):
            for x in np.arange(VX[0], VX[1], 6.0):
                cv2.line(img, tuple(self.P([x, yl])), tuple(self.P([x + 3, yl])), COL["lane"], 1)
        e = self.P([[2.2, 1.0], [2.2, -1.0], [4.4, 0.0]])
        cv2.fillPoly(img, [e], (200, 200, 200))

    def finish(self, img, snap, title, col):
        """Clip everything drawn to the panel rectangle, then draw the frame and title."""
        y0, x0 = self.y0, self.x0
        snap[y0:y0 + self.h, x0:x0 + self.w] = img[y0:y0 + self.h, x0:x0 + self.w]
        img[:] = snap
        cv2.rectangle(img, (x0, y0), (x0 + self.w, y0 + self.h), col, 1)
        put(img, title, (x0, y0 - 8), 0.48, col, 2)

    def box(self, img, b, col, th=1, fill=None):
        c = self.P(box_corners(*[np.array(v) for v in b]))
        if fill is not None:
            ov = img.copy()
            cv2.fillPoly(ov, [c], fill)
            cv2.addWeighted(ov, 0.45, img, 0.55, 0, img)
        cv2.polylines(img, [c], True, col, th, cv2.LINE_AA)


class Plot:
    def __init__(self, img, x0, y0, w, h, xl, yl, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xl, yl
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 14), 0.36)
        self.gx, self.gy, self.gw, self.gh = x0 + 34, y0 + 22, w - 44, h - 32

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def bands(self, conds, dt):
        for i, c in enumerate(conds):
            a, b = self.P(i * dt, self.yl[1]), self.P((i + 1) * dt, self.yl[0])
            cv2.rectangle(self.img, (a[0], a[1]), (b[0], b[1]), CCOL[c], -1)

    def grid(self, ys, fmt="{:g}"):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (95, 95, 95), 1)
            put(self.img, fmt.format(y), (self.x0 + 3, p[1] + 4), 0.3, COL["dim"])

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


def make_drive(rng):
    """World-frame traffic: (cls, x0, y, l, w, yaw, vx, vy)."""
    objs = []
    def add(cls, x, y, yaw, vx, vy=0.0):
        L0, W0, sl, sw = SIZE[CLASSES[cls]]
        objs.append((cls, x, y, max(0.4, L0 + sl * rng.standard_normal()), max(0.4, W0 + sw * rng.standard_normal()), yaw, vx, vy))
    for x in np.arange(20, 190, 24):                                  # same direction, two lanes
        add(rng.choice([0, 0, 0, 1]), x + rng.uniform(-4, 4), 0.0, 0.0, rng.uniform(8.5, 11))
        add(rng.choice([0, 0, 1]), x + 12 + rng.uniform(-4, 4), 3.5, 0.0, rng.uniform(9, 12))
    for x in np.arange(30, 330, 20):                                  # oncoming
        add(rng.choice([0, 0, 0, 1]), x + rng.uniform(-5, 5), -3.5, np.pi, -rng.uniform(9, 12))
        if rng.random() < 0.6:
            add(0, x + 10 + rng.uniform(-5, 5), -7.0, np.pi, -rng.uniform(9, 12))
    for x in np.arange(10, 180, 9):                                   # parked cars
        if rng.random() < 0.55:
            add(0, x, rng.choice([10.3, -10.3]), rng.choice([0.0, np.pi]), 0.0)
    for x in np.arange(5, 180, 7):                                    # pedestrians and cyclists
        if rng.random() < 0.5:
            s = rng.choice([1, -1])
            add(3, x, s * rng.uniform(12.5, 14.5), 0.0 if rng.random() < 0.5 else np.pi, rng.choice([1.3, -1.3]))
        if rng.random() < 0.15:
            add(2, x, 7.0, 0.0, 5.0)
    for x in (55.0, 95.0, 130.0):                                     # crossing pedestrians
        add(3, x, -12.0, np.pi / 2, 0.0, 1.4)
    return objs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/scenecp_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--family", default="L")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drive", type=int, default=7)
    a = ap.parse_args()
    torch.set_num_threads(1)
    T = json.load(open(ROOT / f"results/test_{a.family}_seed{a.seed}.json"))
    q_obj, q_scn = T["results"]["object/axis"]["q_full"], T["results"]["scene/axis"]["q_full"]
    q_unsc = T["results"]["scene/unscaled"]["q_full"]
    model = load_model(a.family, a.seed)
    det_obj, det_scn = SceneConformalDetector(model, q_obj), SceneConformalDetector(model, q_scn)
    rng = np.random.default_rng(a.drive)
    world = make_drive(rng)
    n_fr = 105
    cond_of = lambda f: 0 if f < 35 else (1 if f < 70 else 2)
    bias = {c: (rng.normal(0, 0.0025 * COND_NOISE[c]), rng.normal(0, 0.05 * COND_NOISE[c])) for c in range(3)}
    S = json.load(open(ROOT / "results/summary.json")) if (ROOT / "results/summary.json").exists() else None
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    gif = []
    stills = {}

    def emit(f, n=1, keep=True):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            if keep:
                gif.append(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA))
            if a.show:
                cv2.imshow("scene-level CP", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 97 - Scene-level conformal guarantees for BEV object detection (+ per-axis uncertainty scales)", (70, 230), 0.72, COL["txt"], 2)
    put(title, "a detector outputs BEV boxes -> conformal calibration grows each box so the TRUE box fits inside", (170, 280), 0.55, COL["hd"])
    put(title, "LEFT: object-level CP (90 % of objects, on average)    RIGHT: scene-level CP (90 % of the objects in >= 90 % of scenes)",
        (60, 320), 0.5, COL["dim"])
    put(title, "drive seed 7, fixed before rendering (not selected); calibration fitted on 1,500 separate scenes", (220, 370), 0.48, COL["obj"])
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.12332 from its abstract, not the authors' model or data", (140, 410), 0.48, COL["dim"])
    emit(title, 15)
    hist = dict(t=[], fo=[], fs=[], ao=[], as_=[], au=[], cond=[])
    ok_o = ok_s = 0
    for f in range(n_fr):
        t = f / FPS
        c = cond_of(f)
        sev = 1.0
        nm, keep, clut = COND_NOISE[c] * sev, COND_KEEP[c], COND_CLUTTER[c]
        ego_x = 10.0 * t
        objs = []
        for cls, x0, y0, l, w, yaw, vx, vy in world:
            x, y = x0 + vx * t - ego_x, y0 + vy * t
            if 4 < x < 62 and abs(y) < 26 and np.hypot(x, y) > 5:
                objs.append((cls, x, y, l, w, yaw, 0.0))
        fr_rng = np.random.default_rng(1000 * a.drive + f)
        d = objects_to_detections(fr_rng, objs, c, nm, keep, clut, bias[c][0] + fr_rng.normal(0, 0.0004), bias[c][1] + fr_rng.normal(0, 0.01))
        n = len(d["cls"])
        tt = {k: torch.from_numpy(d[k]) for k in ("pts", "mask", "glob", "prop", "gt")}
        pred, g_obj, sig = det_obj(tt["pts"], tt["mask"], tt["glob"], tt["prop"])
        _, g_scn, _ = det_scn(tt["pts"], tt["mask"], tt["glob"], tt["prop"])
        e = axis_excess(pred, tt["gt"]).numpy()
        s = scores(e, sig.numpy(), "axis")
        cov_o, cov_s = s <= q_obj, s <= q_scn
        area = lambda g: float(np.median((g[:, 2] * g[:, 3] / (pred[:, 2] * pred[:, 3])).numpy()))
        au = float(np.median(((pred[:, 2] + 2 * q_unsc) * (pred[:, 3] + 2 * q_unsc) / (pred[:, 2] * pred[:, 3])).numpy()))
        fo, fs = cov_o.mean(), cov_s.mean()
        ok_o += fo >= BETA - 1e-9
        ok_s += fs >= BETA - 1e-9
        for k, v in (("t", t), ("fo", fo), ("fs", fs), ("ao", area(g_obj)), ("as_", area(g_scn)), ("au", au), ("cond", c)):
            hist[k].append(v)
        img = np.full((H, W, 3), 22, np.uint8)
        put(img, "Day 97 - scene-level conformal BEV boxes (toy): will 90 % of this scene's objects fit their boxes?", (12, 24), 0.55, COL["hd"])
        put(img, f"t = {t:4.1f} s   weather: {COND[c].upper()}   (shared sensor bias for this weather: yaw {1e3 * bias[c][0]:+.1f} mrad, "
                 f"range {100 * bias[c][1]:+.0f} cm)   {n} detected objects", (12, 44), 0.4, COL["dim"])
        pans = [Panel(10, 72), Panel(468, 72)]
        for k, (pan, ttl, gcol, grown, cov, qq) in enumerate(zip(
                pans, ["OBJECT-level CP + per-axis scales", "SCENE-level CP + per-axis scales"], [COL["obj"], COL["scn"]],
                [g_obj, g_scn], [cov_o, cov_s], [q_obj, q_scn])):
            snap = img.copy()
            pan.background(img, ttl, gcol)
            for i in range(n):                                           # LiDAR returns back in the ego frame
                pb = d["prop"][i]
                cth, sth = np.cos(pb[4]), np.sin(pb[4])
                loc = d["pts"][i][d["mask"][i] > 0.5]
                xy = np.stack([pb[0] + cth * loc[:, 0] - sth * loc[:, 1], pb[1] + sth * loc[:, 0] + cth * loc[:, 1]], 1)
                for p in pan.P(xy):
                    if pan.x0 < p[0] < pan.x0 + pan.w and pan.y0 < p[1] < pan.y0 + pan.h:
                        cv2.circle(img, (int(p[0]), int(p[1])), 1, COL["pts"], -1)
            for i in range(n):
                miss = not cov[i]
                pan.box(img, grown[i].numpy(), COL["bad"] if miss else gcol, 2, fill=COL["bad"] if miss else None)
                pan.box(img, pred[i].numpy(), COL["pred"], 1)
                pan.box(img, d["gt"][i], COL["gt"], 1)
                if miss:
                    p = pan.P(d["gt"][i][:2])
                    put(img, "MISS", (p[0] + 8, p[1] - 6), 0.38, COL["bad"], 1)
            pan.finish(img, snap, ttl, gcol)
            fr = cov.mean()
            yb = pan.y0 + pan.h + 20
            good = fr >= BETA - 1e-9
            put(img, f"this frame: {int(cov.sum())}/{n} true boxes inside ({100 * fr:.0f} %)" + ("" if good else "  < 90 %"),
                (pan.x0, yb), 0.45, COL["scn"] if good else COL["bad"], 2 if not good else 1)
            put(img, f"q = {qq:.2f}  (margin = q x sigma per axis)   median area x{area(grown):.2f}", (pan.x0, yb + 20), 0.4, COL["dim"])
        # ---------------- telemetry
        x0, tl = 922, (0, n_fr / FPS)
        p1 = Plot(img, x0, 60, W - 10 - x0, 170, tl, (0.5, 1.0), "covered fraction of this frame's objects")
        p1.bands(hist["cond"], 1 / FPS)
        p1.grid((0.5, 0.75, 0.9, 1.0))
        p1.line(hist["t"], hist["fo"], COL["obj"])
        p1.line(hist["t"], hist["fs"], COL["scn"])
        p2 = Plot(img, x0, 240, W - 10 - x0, 150, tl, (0.0, 1.0), "running share of frames with >= 90 % covered")
        p2.bands(hist["cond"], 1 / FPS)
        p2.grid((0, 0.5, 0.9, 1.0))
        run_o = np.cumsum(np.array(hist["fo"]) >= BETA - 1e-9) / np.arange(1, len(hist["t"]) + 1)
        run_s = np.cumsum(np.array(hist["fs"]) >= BETA - 1e-9) / np.arange(1, len(hist["t"]) + 1)
        p2.line(hist["t"], run_o, COL["obj"])
        p2.line(hist["t"], run_s, COL["scn"])
        p3 = Plot(img, x0, 400, W - 10 - x0, 150, tl, (1.0, 7.0), "median box area ratio (expanded / predicted)")
        p3.bands(hist["cond"], 1 / FPS)
        p3.grid((1, 3, 5, 7))
        p3.line(hist["t"], hist["ao"], COL["obj"])
        p3.line(hist["t"], hist["as_"], COL["scn"])
        p3.line(hist["t"], hist["au"], COL["dim"], 1)
        put(img, "orange object CP  green scene CP  grey scene CP unscaled", (x0 + 4, 566), 0.32, COL["dim"])
        put(img, "bands: dark = clear, blue = rain, grey = fog", (x0 + 4, 582), 0.32, COL["dim"])
        if S:
            o = S[a.family]
            put(img, f"held-out, 2,000 scenes, detector {a.family}, 3 seeds:", (x0, 606), 0.36, COL["hd"])
            L = [f"scenes >= 90 %: object CP {100 * o['object/axis']['scene_ok']:.1f} %, scene CP {100 * o['scene/axis']['scene_ok']:.1f} %",
                 f"median area x: unscaled {o['scene/unscaled']['area_med']:.2f} -> per-axis {o['scene/axis']['area_med']:.2f}",
                 f"cars: x{o['scene/unscaled']['area_med_car']:.2f} -> x{o['scene/axis']['area_med_car']:.2f}"]
            for j, sx in enumerate(L):
                put(img, sx, (x0, 624 + 17 * j), 0.34)
        put(img, "SYNTHETIC LiDAR world + PointNet refiner: a toy of arXiv 2612.12332", (x0 - 10, 690), 0.31, COL["dim"])
        put(img, "white = TRUE box   cyan = predicted box   thick = expanded box   red + MISS = true box sticks out   grey dots = LiDAR returns",
            (12, 712), 0.36, COL["dim"])
        emit(img, keep=(f % 2 == 0))
        if f in (20, 60, 95):
            stills[{20: "still_clear", 60: "still_rain", 95: "still_fog"}[f]] = img.copy()
    emit(img, 15)
    if writer is not None:
        writer.close()
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    for k, v in stills.items():
        cv2.imwrite(str(ROOT / f"assets/{k}.png"), v)
    seg = lambda c, key: float(np.mean([v >= BETA - 1e-9 for v, cc in zip(hist[key], hist["cond"]) if cc == c]))
    info = dict(frames=n_fr, q_obj=q_obj, q_scene=q_scn, frames_ok_object=int(ok_o), frames_ok_scene=int(ok_s),
                per_weather={COND[c]: dict(object=seg(c, "fo"), scene=seg(c, "fs")) for c in range(3)},
                median_area_object=float(np.median(hist["ao"])), median_area_scene=float(np.median(hist["as_"])),
                median_area_scene_unscaled=float(np.median(hist["au"])))
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
