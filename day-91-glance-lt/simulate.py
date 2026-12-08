"""Real-time synthetic "AI in action" clip (OpenCV): long-term crossing prediction, geometry vs cue-prompted VLM.

Left: the synthetic front camera (1920 x 1080 world, drawn at 800 x 450) with the target in a red box, its 0.53 s
box trail, the ground truth (revealed) and live P(cross) gauges for three models:
    grey   TrEP-lite      box + ego speed (geometric stream)
    blue   GLANCE-lite    frozen pretrained "VLM-lite" + LoRA + 7-cue prompt (VLM only)
    green  fusion         beta * VLM + (1 - beta) * TrEP, beta and threshold from the held-out protocol
Under it: the 8-frame contact sheet the VLM-lite reads. Right: P(cross) vs time-to-event with the per-TTE
decision thresholds, the prompt checklist (what each frozen cue token reads through its pretraining probe vs the
simulator's truth), ego speed, and the held-out F1 table.

Pedestrians are FRESH tracks from the same generator (seed 91), never in training or test. Scenes (rules fixed
before rendering): 1 the first crosser generated, 2 the first non-crosser, 3 the first 'fake planner' (a non-crosser
who stands at the kerb looking at the road: the cue story's failure case).

    python simulate.py --out assets/glance_simulation.gif --mp4 assets/glance_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from pedcross.models import fuse
from pedcross.sim import (CV, DT, HZ, IMG_W, OBS, attributes, bbox, idx_of, render_crop, render_view,
                          simulate_track, geo_features)
from train import ROOT, T, model_from_ckpt

W, H = 1280, 720
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), geo=(170, 170, 170), vlm=(255, 160, 60),
           fus=(90, 220, 90), gt=(90, 225, 90), no=(80, 80, 240), panel=(70, 70, 70))
CUE_ROWS = [("head turned to the road", "head_0", 1, "head_road"), ("waiting at the kerb", "waiting_1", 1, "waiting"),
            ("moving towards the road", "movement_3", 1, "moving_out"), ("at a crosswalk", "place_4", 1, "at_cw"),
            ("light red for the car", "light_5", 1, "light"), ("someone else crossing", "others_6", 1, "other"),
            ("ego car slowing down", "ego_7", 0, "ego")]


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class Plot:
    def __init__(self, img, x0, y0, w, h, xlim, ylim, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xlim, ylim
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 15), 0.38)
        self.gx, self.gy, self.gw, self.gh = x0 + 34, y0 + 22, w - 44, h - 38

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys, xs, fmt="{:.1f}", xfmt="{:.0f}"):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (48, 48, 48), 1)
            put(self.img, fmt.format(y), (self.x0 + 3, p[1] + 4), 0.3, COL["dim"])
        for x in xs:
            p = self.P(x, self.yl[0])
            put(self.img, xfmt.format(x), (p[0] - 6, self.gy + self.gh + 12), 0.3, COL["dim"])

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


def window(tr, te, rng):
    ts = range(te - OBS + 1, te + 1)
    img = np.stack([render_crop(tr, t, rng) for t in ts])
    geo = np.stack([geo_features(tr, t) for t in ts])
    speed = np.array([tr["v_ego"][te - OBS + 1], tr["v_ego"][te]], np.float32)
    return img, geo, speed


@torch.no_grad()
def score(models, img, geo, speed):
    it = T(img[None]).permute(0, 1, 4, 2, 3)
    sp = T(speed[None])
    p_geo = torch.sigmoid(models["trep"](T(geo[None]))).item()
    p_vlm = torch.sigmoid(models["glance"](it, sp)).item()
    read = {k: v[0].numpy() for k, v in models["glance"].cue_readout(it, sp).items()}
    return p_geo, p_vlm, read


def nearest_tte(tau):
    return min((4.0, 3.0, 2.0, 1.0), key=lambda t: abs(t - tau))


def render(tr, te, rng, hist, read, S, header, sub, gt_text, img_win):
    img = np.full((H, W, 3), 22, np.uint8)
    put(img, header, (12, 22), 0.52, COL["hd"])
    put(img, sub, (12, 42), 0.4, COL["dim"])
    tau = float(np.round((te - idx_of(0.0)) * -DT, 3))
    # ---- camera: square render of the 1920-wide world, crop the 1080 rows
    side = 800
    cam = render_view(tr, te, (0, CV - IMG_W / 2, IMG_W), side, red_box=True, noise_rng=None)
    k = side / IMG_W
    r0 = int((IMG_W / 2 - CV) * k)
    cam = cam[r0:r0 + int(1080 * k)].copy()
    for t in range(te - OBS + 1, te + 1):                                    # box trail (0.53 s)
        b = bbox(tr, t) * k
        cv2.circle(cam, (int(0.5 * (b[0] + b[2])), int(b[3])), 2, (0, 200, 255), -1, cv2.LINE_AA)
    b = bbox(tr, te) * k
    p_geo, p_vlm, p_fus = hist["geo"][-1], hist["vlm"][-1], hist["fus"][-1]
    gx = int(min(b[2] + 10, side - 150))
    gy = int(max(b[1] - 70, 10))
    for q, (lab, p, col) in enumerate((("TrEP", p_geo, COL["geo"]), ("VLM", p_vlm, COL["vlm"]), ("fused", p_fus, COL["fus"]))):
        y = gy + 18 * q
        cv2.rectangle(cam, (gx, y), (gx + 140, y + 13), (30, 30, 30), -1)
        cv2.rectangle(cam, (gx + 44, y + 2), (gx + 44 + int(90 * p), y + 11), col, -1)
        put(cam, f"{lab} {p:.2f}", (gx + 2, y + 11), 0.34, COL["txt"])
    cv2.rectangle(cam, (0, 0), (300, 26), (30, 30, 30), -1)
    put(cam, f"time to event: {tau:+.2f} s", (8, 18), 0.5, COL["txt"], 1)
    put(cam, gt_text, (8, cam.shape[0] - 10), 0.5, COL["gt"] if tr["crosser"] else COL["no"], 1)
    img[52:52 + cam.shape[0], 12:12 + side] = cam
    cv2.rectangle(img, (12, 52), (12 + side, 52 + cam.shape[0]), COL["panel"], 1)
    # ---- contact sheet
    y0 = 52 + cam.shape[0] + 8
    put(img, "contact sheet the VLM-lite reads (8 frames, 0.53 s, 48 x 48 crops at native resolution)", (14, y0 + 12), 0.38, COL["dim"])
    for q in range(OBS):
        c = cv2.resize(img_win[q], (96, 96), interpolation=cv2.INTER_NEAREST)
        img[y0 + 18:y0 + 114, 14 + q * 99:110 + q * 99] = c
    # ---- right: P(cross) vs time to event
    x0, wR = 824, 444
    pp = Plot(img, x0, 52, wR, 178, (5.0, 0.0), (0, 1), "P(cross) vs time to event (s)  - shaded: the 2-4 s question")
    pp.grid((0, 0.5, 1.0), (5, 4, 3, 2, 1, 0))
    a, bb = pp.P(4.0, 1.0), pp.P(2.0, 0.0)
    ov = img.copy()
    cv2.rectangle(ov, a, bb, (60, 50, 30), -1)
    cv2.addWeighted(ov, 0.5, img, 0.5, 0, img)
    pp.grid((0, 0.5, 1.0), ())
    ts = hist["tau"]
    th = S["fusion"]["GLANCE-lite (VLM + TrEP)"]["res"][str(nearest_tte(tau))]["theta"][0]
    p_ = pp.P(5.0, th)
    cv2.line(img, (pp.gx, p_[1]), (pp.gx + pp.gw, p_[1]), COL["fus"], 1)
    put(img, f"fused threshold @ {nearest_tte(tau):.0f} s", (pp.gx + 4, p_[1] - 4), 0.32, COL["fus"])
    for key in ("geo", "vlm", "fus"):
        pp.line(ts, hist[key], COL[key])
    # ---- prompt checklist
    y1 = 240
    cv2.rectangle(img, (x0, y1), (x0 + wR, y1 + 196), COL["panel"], 1)
    put(img, "prompt checklist: what each frozen cue token reads  (bar)  vs truth (dot)", (x0 + 6, y1 + 15), 0.38)
    att = attributes(tr, te)
    for q, (lab, key, cls, akey) in enumerate(CUE_ROWS):
        y = y1 + 34 + 22 * q
        p = float(read[key][cls]) if key in read else 0.0
        put(img, f"{q + 1}. {lab}", (x0 + 8, y + 9), 0.38)
        cv2.rectangle(img, (x0 + 230, y), (x0 + 230 + 160, y + 11), (45, 45, 45), -1)
        cv2.rectangle(img, (x0 + 230, y), (x0 + 230 + int(160 * p), y + 11), COL["vlm"], -1)
        truth = (att[akey] == 1) if akey != "ego" else (att[akey] == 0)
        cv2.circle(img, (x0 + 410, y + 5), 5, COL["gt"] if truth else (60, 60, 60), -1, cv2.LINE_AA)
    v0, v1 = tr["v_ego"][te - OBS + 1] * 3.6, tr["v_ego"][te] * 3.6
    sent = (f"ego maintained {v1:.0f} km/h" if abs(v1 - v0) < 1 else
            f"ego {'decelerated' if v1 < v0 else 'accelerated'} {v0:.0f} -> {v1:.0f} km/h")
    put(img, "   speed sentence: " + sent, (x0 + 8, y1 + 34 + 22 * 7 + 6), 0.36, COL["dim"])
    # ---- ego speed
    ps = Plot(img, x0, 446, wR, 112, (5.0, 0.0), (0, 50), "ego speed (km/h)")
    ps.grid((0, 25, 50), (5, 4, 3, 2, 1, 0), "{:.0f}")
    ps.line(ts, np.array(hist["v"]) * 3.6, COL["txt"])
    # ---- held-out F1 table
    y2 = 572
    put(img, "held-out F1 (2000 synthetic pedestrians; paper PIE in brackets)", (x0, y2), 0.38, COL["hd"])
    for j, t in enumerate(("4 s", "3 s", "2 s", "1 s")):
        put(img, t, (x0 + 128 + 82 * j, y2 + 18), 0.34, COL["dim"])
    rows = [("TrEP-lite", S["single"]["TrEP-lite (box + speed)"], "TrEP (retrained)", COL["geo"]),
            ("VLM only", S["single"]["GLANCE-lite (VLM only)"], "GLANCE-LT (VLM only)", COL["vlm"]),
            ("VLM + TrEP", S["fusion"]["GLANCE-lite (VLM + TrEP)"], "GLANCE-LT (VLM + TrEP)", COL["fus"])]
    from evaluate import PAPER
    for q, (lab, R, pk, col) in enumerate(rows):
        y = y2 + 38 + 18 * q
        put(img, lab, (x0, y), 0.36, col)
        for j, t in enumerate(("4.0", "3.0", "2.0", "1.0")):
            put(img, f"{R['res'][t]['F1'][0]:.2f} ({PAPER[pk][j][1]:.2f})", (x0 + 118 + 82 * j, y), 0.36, col)
    put(img, "SYNTHETIC pedestrians and a 0.24 M-parameter 'VLM-lite' - a toy of arXiv 2611.37512 (paper: Qwen2.5-VL-32B "
             "+ LoRA on PIE), not the authors' model or data", (12, 710), 0.36, COL["dim"])
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/glance_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    models = {"trep": model_from_ckpt("trep_s0")[0], "glance": model_from_ckpt("glance_all_s0")[0]}
    # fresh pedestrians (seed 91): first crosser, first non-crosser, first fake planner
    rng = np.random.default_rng(91)
    picks = {}
    while len(picks) < 3:
        tr = simulate_track(rng)
        key = "cross" if tr["crosser"] else ("fake" if tr["kind"] == "fake_planner" else "non")
        picks.setdefault(key, tr)
    scenes = [("cross", "scene 1: the first CROSSER of seed 91 (fresh pedestrian)", "truth: steps onto the road at t = 0"),
              ("non", "scene 2: the first NON-CROSSER of seed 91", "truth: does not cross"),
              ("fake", "scene 3: the first 'FAKE PLANNER' of seed 91 - waits at the kerb, looks at the road, never crosses",
               "truth: does not cross")]
    frames, info = [], []
    writer = imageio.get_writer(ROOT / a.mp4, fps=HZ, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None

    def emit(f, n=1):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            frames.append(rgb)
            if a.show:
                cv2.imshow("GLANCE-lite", f)
                cv2.waitKey(1000 // HZ)

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 91 - GLANCE-LT: will this pedestrian cross 2-4 s from now?", (150, 260), 0.85, COL["txt"], 2)
    put(title, "Geometry (box + speed) vs a cue-prompted, LoRA-adapted vision-language model, and their fusion",
        (130, 310), 0.6, COL["vlm"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2611.37512 (Qwen2.5-VL-32B on PIE in the paper)",
        (170, 360), 0.56, COL["dim"])
    emit(title, 20)
    for key, header, gt_text in scenes:
        tr = picks[key]
        wrng = np.random.default_rng(7)
        hist = dict(tau=[], geo=[], vlm=[], fus=[], v=[])
        rec = {}
        for te in range(idx_of(5.0), idx_of(0.3) + 1):
            tau = float(np.round((idx_of(0.0) - te) * DT, 3))
            img_w, geo, speed = window(tr, te, wrng)
            p_geo, p_vlm, read = score(models, img_w, geo, speed)
            beta = S["fusion"]["GLANCE-lite (VLM + TrEP)"]["res"][str(nearest_tte(tau))]["beta"][0]
            p_fus = float(fuse(p_vlm, p_geo, beta))
            for kk, vv in (("tau", tau), ("geo", p_geo), ("vlm", p_vlm), ("fus", p_fus), ("v", tr["v_ego"][te])):
                hist[kk].append(vv)
            for t in (4.0, 3.0, 2.0, 1.0):
                if abs(tau - t) < 1e-6:
                    rec[t] = dict(trep=round(p_geo, 3), vlm=round(p_vlm, 3), fused=round(p_fus, 3), beta=beta)
            emit(render(tr, te, wrng, hist, read, S, header, f"kind: {tr['kind']}   (planning onset "
                        f"{tr['tau_p']:.1f} s before the event)" if tr["crosser"] else f"kind: {tr['kind']}",
                        gt_text, img_w))
        emit(frames[-1][..., ::-1].copy(), 10)
        info.append(dict(scene=key, kind=tr["kind"], crosser=tr["crosser"], scores=rec))
    if writer is not None:
        writer.close()
    gif = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames[::2]]
    imageio.mimsave(ROOT / a.out, gif, duration=2 * DT, loop=0)
    cv2.imwrite(str(ROOT / "assets/still.png"), cv2.cvtColor(frames[20 + 40], cv2.COLOR_RGB2BGR))
    json.dump(info, open(ROOT / "results/clips.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info))


if __name__ == "__main__":
    main()
