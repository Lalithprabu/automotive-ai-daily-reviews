"""Real-time synthetic "AI in action" clip: two opposite-corner roadside cameras -> BEV tracks -> 1.2 s forecasts.

Every 0.1 s (10 Hz, played in real time):
  1. both cameras detect every visible road user (2-D boxes, noise, misses, occlusion)
  2. detections are matched across cameras (Hungarian on ground points); wrong pairs are flagged
  3. BASELINE (red):  IPM (box bottom -> ground plane), averaged over cameras, + constant-velocity forecast
     OCTR2A  (blue):  transformer BEV projector + cascade-trained GRU forecaster
  4. GROUND TRUTH (green): true BEV centre and the true next 1.2 s

Layout 1280 x 720 (BGR):
  left        camera A (SW corner) and camera B (NE corner): rendered scene, detector boxes, cross-camera IDs
  centre      bird's-eye view: true footprints, IPM points (red x), OCTR2A points (blue), histories, forecasts
  right       live projection error and live forecast error (both pipelines), held-out table
    python simulate.py --out assets/octr2a_simulation.gif --mp4 assets/octr2a_simulation.mp4
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import deque
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from octr.model import constant_velocity, ipm_fusion
from octr.sim import (BOX, CLASSES, DIMS, DT, IMG_H, IMG_W, LANE, ROI, T_FUT, T_OBS, box_corners, detect, light,
                      make_cameras, match, view_token)
from train import ROOT, load, load_fc, load_proj

COL = dict(ipm=(80, 80, 240), oc=(255, 170, 40), gt=(90, 230, 90), txt=(235, 235, 235), dim=(150, 150, 150),
           det=(60, 220, 255), bad=(60, 60, 255))
CLS_COL = {"car": (170, 150, 120), "van": (120, 160, 190), "cyclist": (90, 180, 230), "ped": (200, 120, 200)}
CW, CH = 448, 252          # camera panel size
SCALE = CW / IMG_W


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------- camera rendering
def cam_small(cam):
    c = copy.deepcopy(cam)
    c.f, c.cx, c.cy = cam.f * SCALE, cam.cx * SCALE, cam.cy * SCALE
    return c


def background(cam):
    """Static ground image by inverse projection of every pixel (no clipping problems behind the camera)."""
    v, u = np.mgrid[0:CH, 0:CW].astype(np.float32)
    d = np.stack([(u - cam.cx) / cam.f, (v - cam.cy) / cam.f, np.ones_like(u)], -1) @ cam.R
    ground = d[..., 2] < -1e-3
    t = -cam.pos[2] / np.where(ground, d[..., 2], -1)
    x, y = cam.pos[0] + t * d[..., 0], cam.pos[1] + t * d[..., 1]
    img = np.zeros((CH, CW, 3), np.uint8)
    img[:] = (70, 100, 70)                                           # grass
    road = ((np.abs(x) < LANE * 2) | (np.abs(y) < LANE * 2)) & (np.abs(x) < 90) & (np.abs(y) < 90)
    img[road] = (62, 62, 66)
    ax, ay = np.abs(x), np.abs(y)
    centre = ((ax < 0.08) & (ay > BOX)) | ((ay < 0.08) & (ax > BOX))
    img[centre] = (0, 200, 230)
    stop = (((ay > BOX - 0.25) & (ay < BOX + 0.15) & (ax < LANE * 2) & (x * np.sign(y) * -1 > 0)) |
            ((ax > BOX - 0.25) & (ax < BOX + 0.15) & (ay < LANE * 2) & (y * np.sign(x) > 0)))
    img[stop] = (235, 235, 235)
    cw = (((ay > 9.5) & (ay < 11.5) & (ax < LANE * 2) & ((np.floor(x / 0.6) % 2) == 0)) |
          ((ax > 9.5) & (ax < 11.5) & (ay < LANE * 2) & ((np.floor(y / 0.6) % 2) == 0)))
    img[cw] = (200, 200, 200)
    side = ((np.abs(ax - LANE * 2) < 0.1) | (np.abs(ay - LANE * 2) < 0.1)) & road
    img[side] = (180, 180, 180)
    img[~ground] = (110, 80, 50)                                     # sky
    return img


FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def draw_camera(bg, cam, Xt, cls, dets, labels):
    """Painter's algorithm for the 3-D boxes, then the detector's 2-D boxes with cross-camera labels."""
    img = bg.copy()
    idx = np.where(Xt[:, 3] > 0)[0]
    if len(idx):
        C = box_corners(Xt[idx, 0], Xt[idx, 1], Xt[idx, 2], cls[idx])
        uv, z = cam.project(C)
        polys = []
        for j in range(len(idx)):
            if (z[j] < 0.5).any():
                continue
            base = np.array(CLS_COL[CLASSES[cls[idx[j]]]], float)
            for fi, f in enumerate(FACES):
                shade = 1.15 if fi == 1 else (0.75 if fi in (2, 4) else 0.95)
                polys.append((z[j, list(f)].mean(), uv[j, list(f)].astype(np.int32),
                              tuple(int(min(255, c * shade)) for c in base)))
        for _, p, c in sorted(polys, key=lambda q: -q[0]):
            cv2.fillConvexPoly(img, p, c, cv2.LINE_AA)
            cv2.polylines(img, [p], True, (30, 30, 30), 1, cv2.LINE_AA)
    for k, (b, c, occ) in dets.items():
        bb = (b * SCALE).astype(int)
        lab, bad = labels.get(k, ("?", False))
        col = COL["bad"] if bad else COL["det"]
        cv2.rectangle(img, (bb[0], bb[1]), (bb[2], bb[3]), col, 1, cv2.LINE_AA)
        put(img, lab, (bb[0], bb[1] - 3), 0.32, col)
    return img


# ------------------------------------------------------------------------------------------- BEV
S_B, BEV_SZ = 7.4, 460
C_B = np.array([BEV_SZ / 2, BEV_SZ / 2])


def bpx(p):
    p = np.atleast_2d(np.asarray(p, float))
    return np.stack([C_B[0] + p[:, 0] * S_B, C_B[1] - p[:, 1] * S_B], 1).astype(np.int32)


def bev_bg(cams):
    img = np.full((BEV_SZ, BEV_SZ, 3), 30, np.uint8)
    w = int(LANE * 2 * S_B)
    cv2.rectangle(img, (int(C_B[0] - w), 0), (int(C_B[0] + w), BEV_SZ), (58, 58, 62), -1)
    cv2.rectangle(img, (0, int(C_B[1] - w)), (BEV_SZ, int(C_B[1] + w)), (58, 58, 62), -1)
    for a in range(4):
        r = np.array([[np.cos(a * np.pi / 2), -np.sin(a * np.pi / 2)], [np.sin(a * np.pi / 2), np.cos(a * np.pi / 2)]])
        cv2.line(img, *[tuple(q) for q in bpx(np.array([[0, -40], [0, -BOX]]) @ r.T)], (0, 180, 210), 1)
        cv2.line(img, *[tuple(q) for q in bpx(np.array([[0, -BOX], [LANE * 2, -BOX]]) @ r.T)], (220, 220, 220), 2)
        for xs in np.arange(-LANE * 2 + 0.3, LANE * 2, 1.2):
            cv2.line(img, *[tuple(q) for q in bpx(np.array([[xs, -10.5], [xs + 0.6, -10.5]]) @ r.T)], (150, 150, 150), 4)
    for name, cam in zip("AB", cams):
        p = bpx(cam.pos[:2])[0]
        cv2.circle(img, tuple(p), 6, (255, 255, 255), -1)
        put(img, f"cam {name}", (p[0] + 8, p[1] + 4), 0.4)
        fwd = cam.R[2, :2] / np.linalg.norm(cam.R[2, :2])
        for sgn in (-1, 1):
            ang = np.arctan2(fwd[1], fwd[0]) + sgn * np.arctan(IMG_W / 2 / cam.f)
            cv2.line(img, tuple(p), tuple(bpx(cam.pos[:2] + 45 * np.array([np.cos(ang), np.sin(ang)]))[0]),
                     (90, 90, 90), 1, cv2.LINE_AA)
    return img


def draw_bev(base, Xt, cls, tracks, t, offset):
    img = base.copy()
    for a in range(4):                                                # signal heads
        red = light(a, t, offset)
        r = np.array([[np.cos(a * np.pi / 2), -np.sin(a * np.pi / 2)], [np.sin(a * np.pi / 2), np.cos(a * np.pi / 2)]])
        cv2.circle(img, tuple(bpx(np.array([LANE * 2 + 1.5, -BOX]) @ r.T)[0]), 5,
                   (40, 40, 230) if red else (60, 220, 60), -1, cv2.LINE_AA)
    for i in np.where(Xt[:, 3] > 0)[0]:                               # true footprints
        L, W, _ = DIMS[CLASSES[cls[i]]]
        C = box_corners(Xt[i:i + 1, 0], Xt[i:i + 1, 1], Xt[i:i + 1, 2], cls[i:i + 1])[0, :4, :2]
        cv2.fillPoly(img, [bpx(C)], (95, 95, 95))
        cv2.polylines(img, [bpx(C)], True, (170, 170, 170), 1, cv2.LINE_AA)
    for i, tr in tracks.items():
        if tr["fut_gt"] is not None:
            cv2.polylines(img, [bpx(np.vstack([tr["gt_now"], tr["fut_gt"]]))], False, COL["gt"], 2, cv2.LINE_AA)
        if tr["fut_ipm"] is not None:
            cv2.polylines(img, [bpx(np.vstack([tr["ipm"][-1], tr["fut_ipm"]]))], False, COL["ipm"], 1, cv2.LINE_AA)
        if tr["fut_oc"] is not None:
            cv2.polylines(img, [bpx(np.vstack([tr["oc"][-1], tr["fut_oc"]]))], False, COL["oc"], 2, cv2.LINE_AA)
        if len(tr["oc"]) > 1:
            cv2.polylines(img, [bpx(np.array(tr["oc"]))], False, (200, 140, 60), 1, cv2.LINE_AA)
        if tr["seen"]:
            q = bpx(tr["ipm"][-1])[0]
            cv2.drawMarker(img, tuple(q), COL["bad"] if tr["mism"] else COL["ipm"], cv2.MARKER_TILTED_CROSS, 7, 2)
            cv2.circle(img, tuple(bpx(tr["oc"][-1])[0]), 3, COL["oc"], -1, cv2.LINE_AA)
            p = bpx(tr["gt_now"])[0]
            put(img, f"{tr['label']}", (p[0] + 6, p[1] - 6), 0.3, COL["dim"])
    return img


# ------------------------------------------------------------------------------------------- pipeline
class Pipeline:
    """Online version of both pipelines, one call per frame."""

    def __init__(self, seed=0):
        self.cams = make_cameras()
        self.proj, self.fc = load_proj("overlap", "both", seed), load_fc("proj", seed)
        self.rng = np.random.default_rng(86)
        self.tracks = {}

    def step(self, X, cls, t):
        Xt = X[:, t]
        da, db = detect(self.cams[0], Xt, cls, self.rng), detect(self.cams[1], Xt, cls, self.rng)
        pairs = match(self.cams, da, db)
        toks, cl, anchors, mism, lab_a, lab_b = [], [], [], [], {}, {}
        seen_anchor = set()
        for ka, kb in pairs:
            anchor = ka if ka is not None else kb
            if anchor in seen_anchor:            # duplicate (unmatched in both views): keep the first, as in eval
                if kb is not None:
                    lab_b[kb] = (f"#{anchor} dup", False)
                continue
            seen_anchor.add(anchor)
            tk = np.zeros((2, 10), np.float32)
            c = 0
            if ka is not None:
                tk[0], c = view_token(self.cams[0], da[ka])
            if kb is not None:
                tk[1], c2 = view_token(self.cams[1], db[kb])
                c = c if ka is not None else c2
            bad = ka is not None and kb is not None and ka != kb
            lab = f"#{anchor}" + ("" if (ka is not None and kb is not None) else (" A" if kb is None else " B"))
            if ka is not None:
                lab_a[ka] = (lab, bad)
            if kb is not None:
                lab_b[kb] = (lab + (" WRONG" if bad else ""), bad)
            toks.append(tk), cl.append(c), anchors.append(anchor), mism.append(bad)
        with torch.no_grad():
            if toks:
                T = torch.from_numpy(np.stack(toks))
                C = torch.tensor(cl)
                p_oc = self.proj(T, C).numpy()
                p_ipm = ipm_fusion(T, C).numpy()             # size-compensated IPM, the stronger baseline
        seen = set()
        for j, a in enumerate(anchors):
            tr = self.tracks.setdefault(a, dict(oc=deque(maxlen=T_OBS), ipm=deque(maxlen=T_OBS), label=f"#{a}",
                                                cls=cl[j], last=t - 1))
            if tr["last"] != t - 1:                                  # a gap restarts the track
                tr["oc"].clear(), tr["ipm"].clear()
            tr["oc"].append(p_oc[j]), tr["ipm"].append(p_ipm[j])
            tr["last"], tr["mism"], tr["seen"] = t, mism[j], True
            seen.add(a)
        for a in list(self.tracks):
            if a not in seen:
                if t - self.tracks[a]["last"] > 3:
                    del self.tracks[a]
                else:
                    self.tracks[a]["seen"] = False
        full = [a for a in seen if len(self.tracks[a]["oc"]) == T_OBS]
        for a, tr in self.tracks.items():
            tr["gt_now"] = X[a, t, :2]
            ok = (X[a, t + 1:t + 1 + T_FUT, 3] > 0).all() and t + T_FUT < X.shape[1]
            tr["fut_gt"] = X[a, t + 1:t + 1 + T_FUT, :2] if ok else None
            tr["fut_oc"] = tr["fut_ipm"] = None
            tr["err_oc"] = float(np.linalg.norm(tr["oc"][-1] - X[a, t, :2])) if tr["seen"] else None
            tr["err_ipm"] = float(np.linalg.norm(tr["ipm"][-1] - X[a, t, :2])) if tr["seen"] else None
        if full:
            with torch.no_grad():
                H = torch.from_numpy(np.stack([np.array(self.tracks[a]["oc"]) for a in full]).astype(np.float32))
                Hi = torch.from_numpy(np.stack([np.array(self.tracks[a]["ipm"]) for a in full]).astype(np.float32))
                cc = torch.tensor([int(self.tracks[a]["cls"]) for a in full])
                f_oc, f_ipm = self.fc(H, cc).numpy(), constant_velocity(Hi, T_OBS).numpy()   # 12-frame fit, as in the table
            for j, a in enumerate(full):
                self.tracks[a]["fut_oc"], self.tracks[a]["fut_ipm"] = f_oc[j], f_ipm[j]
        return da, db, lab_a, lab_b, len(pairs), int(sum(mism))


# ------------------------------------------------------------------------------------------- panels
def graph(cv, x0, y0, w, h, title, sa, sb, n, vmax, la, lb):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, title, (x0 + 6, y0 + 15), 0.38)
    gx, gy, gw, gh = x0 + 30, y0 + 22, w - 38, h - 46
    for v in np.linspace(0, vmax, 5):
        yy = int(gy + gh - v / vmax * gh)
        cv2.line(cv, (gx, yy), (gx + gw, yy), (48, 48, 48), 1)
        put(cv, f"{v:.1f}", (x0 + 3, yy + 4), 0.3, COL["dim"])
    for vals, col in ((sa, COL["ipm"]), (sb, COL["oc"])):
        pts = [(int(gx + i / max(n - 1, 1) * gw), int(gy + gh - min(v, vmax) / vmax * gh))
               for i, v in enumerate(vals) if v is not None]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(cv, p, q, col, 2, cv2.LINE_AA)
    ma = np.mean([v for v in sa if v is not None]) if any(v is not None for v in sa) else float("nan")
    mb = np.mean([v for v in sb if v is not None]) if any(v is not None for v in sb) else float("nan")
    put(cv, f"{la} {ma:.2f} m", (x0 + 8, y0 + h - 8), 0.37, COL["ipm"])
    put(cv, f"{lb} {mb:.2f} m", (x0 + w // 2 + 4, y0 + h - 8), 0.37, COL["oc"])


def table(cv, x0, y0, w, h, S):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    P, F = S["projection"], S["forecast"]
    put(cv, f"held-out: {S['n_frames'] // 1000}k agent-frames, 3 seeds", (x0 + 6, y0 + 15), 0.38)
    put(cv, "BEV projection error (m)", (x0 + 6, y0 + 33), 0.33, COL["dim"])
    put(cv, "mean   median", (x0 + 222, y0 + 33), 0.33, COL["dim"])
    rows = (("IPM + size comp., A+B", P["ipm_comp"], COL["ipm"]), ("transformer, L2 loss", P["proj_l2"], COL["dim"]),
            ("transformer, L1 loss", P["proj_l1"], COL["dim"]),
            ("OCTR2A (overlap, A+B)", P["proj_overlap"], COL["oc"]))
    for j, (lab, p, c) in enumerate(rows):
        put(cv, lab, (x0 + 6, y0 + 51 + 17 * j), 0.34, c)
        put(cv, f"{p['mean']:.2f}    {p['median']:.2f}", (x0 + 222, y0 + 51 + 17 * j), 0.34, c)
    yy = y0 + 51 + 17 * 4 + 8
    put(cv, "1.2 s forecast (m)", (x0 + 6, yy), 0.33, COL["dim"])
    put(cv, "ADE     FDE", (x0 + 224, yy), 0.33, COL["dim"])
    rows = (("CV on IPM tracks", F["cv_ipmc"], COL["ipm"]), ("CV on true tracks", F["cv_gt"], COL["dim"]),
            ("GRU on true tracks", F["gru_gt_on_gt"], COL["dim"]),
            ("OCTR2A (cascade)", F["gru_casc_on_proj"], COL["oc"]))
    for j, (lab, f, c) in enumerate(rows):
        put(cv, lab, (x0 + 6, yy + 18 + 17 * j), 0.34, c)
        put(cv, f"{f['ade']:.2f}    {f['fde']:.2f}", (x0 + 222, yy + 18 + 17 * j), 0.34, c)


def legend(cv, x, y):
    x0 = x
    for j, (lab, col) in enumerate((("truth", COL["gt"]), ("IPM + const. velocity", COL["ipm"]), ("OCTR2A", COL["oc"]),
                                    ("detector box", COL["det"]), ("wrong cross-camera match", COL["bad"]))):
        if j == 3:
            x, y = x0, y + 20
        cv2.line(cv, (x, y - 4), (x + 18, y - 4), col, 3)
        put(cv, lab, (x + 22, y), 0.36, (200, 200, 200))
        x += 34 + int(len(lab) * 6.6)


def render(D, pipe, S, k0, n, label, note, frames, bgs, bevbg):
    X, cls = D["X"], D["cls"]
    pipe.tracks = {}
    for t in range(k0 - T_OBS - 2, k0):                               # warm-up so tracks are full at frame 0
        pipe.step(X, cls, t)
    e_ipm, e_oc, f_ipm, f_oc, info = [], [], [], [], dict(mism=0, pairs=0)
    for f in range(n):
        t = k0 + f
        da, db, la, lb, npair, nm = pipe.step(X, cls, t)
        info["mism"] += nm
        info["pairs"] += npair
        tr = [v for v in pipe.tracks.values() if v["seen"]]
        e_ipm.append(float(np.mean([v["err_ipm"] for v in tr])) if tr else None)
        e_oc.append(float(np.mean([v["err_oc"] for v in tr])) if tr else None)
        fz = [v for v in pipe.tracks.values() if v["fut_oc"] is not None and v["fut_gt"] is not None]
        f_ipm.append(float(np.mean([np.linalg.norm(v["fut_ipm"] - v["fut_gt"], axis=1).mean() for v in fz])) if fz else None)
        f_oc.append(float(np.mean([np.linalg.norm(v["fut_oc"] - v["fut_gt"], axis=1).mean() for v in fz])) if fz else None)
        cv = np.full((720, 1280, 3), 22, np.uint8)
        put(cv, f"{label}: {note}   t = {f * DT:4.1f} s   {npair} tracked, {nm} wrong match(es)", (12, 20), 0.5,
            (120, 220, 255))
        for j, (dets, labs) in enumerate(((da, la), (db, lb))):
            y0 = 40 + j * (CH + 30)
            cv[y0:y0 + CH, 10:10 + CW] = draw_camera(bgs[j], pipe.small[j], X[:, t], cls, dets, labs)
            cv2.rectangle(cv, (9, y0 - 1), (10 + CW, y0 + CH), (90, 90, 90), 1)
            put(cv, f"INPUT: camera {'AB'[j]} ({'SW' if j == 0 else 'NE'} corner, 8 m pole) - {len(dets)} detections",
                (12, y0 + CH + 16), 0.38, COL["dim"])
        cv[40:40 + BEV_SZ, 470:470 + BEV_SZ] = draw_bev(bevbg, X[:, t], cls, pipe.tracks, t * DT, float(D["offset"]))
        cv2.rectangle(cv, (469, 39), (470 + BEV_SZ, 40 + BEV_SZ), (90, 90, 90), 1)
        put(cv, "BEV: truth vs IPM (x) vs OCTR2A (dot)", (474, 36), 0.38)
        graph(cv, 940, 40, 330, 150, "live BEV projection error (now)", e_ipm, e_oc, n, 2.0, "IPM", "OCTR2A")
        graph(cv, 940, 200, 330, 150, "live 1.2 s forecast ADE", f_ipm, f_oc, n, 2.0, "IPM+CV", "OCTR2A")
        table(cv, 940, 360, 330, 200, S)
        lt = S["latency"]["typical"]
        put(cv, f"CPU latency/frame: match {lt['match_ms']:.1f} ms, projector {lt['proj_ms']:.1f} ms,",
            (940, 580), 0.35, COL["dim"])
        put(cv, f"GRU {lt['fc_ms']:.1f} ms -> {lt['total_ms']:.1f} ms for {lt['agents']:.0f} agents (1 thread)",
            (940, 596), 0.35, COL["dim"])
        legend(cv, 470, 530)
        put(cv, "line = next 1.2 s; dot trail = OCTR2A's reconstructed 1.2 s history; grey boxes = true footprints",
            (470, 572), 0.34, COL["dim"])
        put(cv, "SYNTHETIC junction and cameras, my re-implementation from the abstract of arXiv 2611.24352 - not the "
                "authors' model, R3ST++, SIND or TUMTraf data", (12, 712), 0.36, COL["dim"])
        frames.append(cv)
    m = lambda v: float(np.mean([x for x in v if x is not None]))
    return dict(k0=k0, proj_ipm=m(e_ipm), proj_oc=m(e_oc), fc_ipm=m(f_ipm), fc_oc=m(f_oc), **info)


def seg_score(D, pipe, k0, n):
    X, cls = D["X"], D["cls"]
    pipe.tracks = {}
    for t in range(k0 - T_OBS - 2, k0):
        pipe.step(X, cls, t)
    a, b = [], []
    for t in range(k0, k0 + n):
        pipe.step(X, cls, t)
        fz = [v for v in pipe.tracks.values() if v["fut_oc"] is not None and v["fut_gt"] is not None]
        if fz:
            a.append(np.mean([np.linalg.norm(v["fut_ipm"] - v["fut_gt"], axis=1).mean() for v in fz]))
            b.append(np.mean([np.linalg.norm(v["fut_oc"] - v["fut_gt"], axis=1).mean() for v in fz]))
    return float(np.mean(a)), float(np.mean(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/octr2a_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--n", type=int, default=80)            # frames per scene (8 s at 10 Hz)
    ap.add_argument("--pool", type=int, default=9)
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    (D,) = load("test")
    pipe = Pipeline()
    pipe.small = [cam_small(c) for c in pipe.cams]
    bgs = [background(c) for c in pipe.small]
    bevbg = bev_bg(pipe.cams)
    n_fr = D["X"].shape[1]
    # clip selection rules, fixed before rendering:
    #   scene 1 RANDOM : a random start frame (rng seed 86)
    #   scene 2 BUSY   : the start frame (on a 50-frame grid) with the most agents in the scene
    #   scene 3 TYPICAL: the median of `pool` random windows by (OCTR2A - baseline) forecast ADE
    rng = np.random.default_rng(86)
    k_rand = int(rng.integers(100, n_fr - 200))
    cnt = (D["X"][..., 3] > 0).sum(0)
    grid = list(range(100, n_fr - 200, 50))
    k_busy = int(max(grid, key=lambda k: cnt[k:k + a.n].mean()))
    pool = sorted(rng.integers(100, n_fr - 200, a.pool).tolist())
    scores = {k: seg_score(D, pipe, k, a.n) for k in pool}
    k_med = sorted(pool, key=lambda k: scores[k][1] - scores[k][0])[len(pool) // 2]
    frames = []
    title = np.full((720, 1280, 3), 22, np.uint8)
    put(title, "Day 86 - OCTR2A: two roadside cameras -> bird's-eye trajectories -> 1.2 s forecasts", (110, 280), 0.85,
        COL["txt"], 2)
    put(title, "IPM ground projection + constant velocity (red) vs transformer projector + cascade GRU (blue)",
        (130, 330), 0.62, COL["oc"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2611.24352", (335, 380), 0.68, COL["dim"], 1)
    frames += [title] * 15
    info = [render(D, pipe, S, k_rand, a.n, "scene 1", "RANDOM moment", frames, bgs, bevbg),
            render(D, pipe, S, k_busy, a.n, "scene 2", "SELECTED: busiest 8 s", frames, bgs, bevbg),
            render(D, pipe, S, k_med, a.n, "scene 3", f"SELECTED: median of {a.pool} random windows", frames, bgs, bevbg)]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    imageio.mimsave(out, [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in rgb], duration=0.1, loop=0)
    if a.mp4:
        imageio.mimsave(ROOT / a.mp4, rgb, fps=10, codec="libx264", quality=7, macro_block_size=8)
    cv2.imwrite(str(out.with_name("still.png")), frames[15 + a.n + 40])
    clips = dict(info=info, k_rand=k_rand, k_busy=k_busy, k_med=k_med, pool={str(k): v for k, v in scores.items()},
                 pool_oc_wins=int(sum(v[1] < v[0] for v in scores.values())))
    json.dump(clips, open(ROOT / "results/clips.json", "w"), indent=1)
    print(len(frames), "frames ->", out)
    print(json.dumps({k: v for k, v in clips.items() if k != "pool"}, indent=1))


if __name__ == "__main__":
    main()
