"""Real-time synthetic "AI in action" clip: ego-view pedestrian forecasting from CORRUPTED histories.
Baseline (trained on clean histories, fed the estimator's recovered history) vs ObsBridge-style (agent-wise curriculum
+ residual geometry adapter). Both networks and the frozen estimator run live on every frame.

Layout 1280 x 720 (BGR, one frame = one 0.4 s step, played at 5 fps):
  A  INPUT: ego camera view - true pedestrians (grey), tracker boxes (coloured, noisy), OCCLUDED (dashed red) and
     identity-switch detections flagged
  A' visibility strip: last 8 steps per tracked pedestrian (filled = detected)
  B  BASELINE bird's-eye view    C  ObsBridge-style bird's-eye view
     hollow dots = raw detections | white = recovered history (frozen estimator) | green = TRUE future (4.8 s)
     thin lines = 20 sampled futures | thick = best of 20 (the one minADE scores)
  D  live telemetry: per-frame minADE@20 of both models     E  held-out table (2,000 scenes, 3 seeds)

    python simulate.py --out assets/obsbridge_simulation.gif --mp4 assets/obsbridge_simulation.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import load, load_estimator
from ob.scene import (DT, FOV, N_FEAT, N_MAX, R_MAX, R_MIN, T_FUT, T_OBS, from_ego, init_world, step_world,
                      to_ego)

ROOT = Path(__file__).resolve().parent
COL = dict(base=(80, 80, 240), ob=(255, 170, 40), gt=(90, 230, 90), txt=(235, 235, 235), dim=(150, 150, 150),
           est=(245, 245, 245))
AG = [(255, 200, 80), (120, 220, 255), (200, 130, 255), (130, 255, 170), (90, 160, 255), (255, 120, 180),
      (180, 255, 255), (200, 200, 120), (255, 255, 140), (160, 160, 255)]
BEV, X_LO, X_HI = 416, -2.0, 14.0                     # BEV panel: forward x in [-2, 14] m, lateral y in [-8, 8] m


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


def bev_px(p):
    p = np.asarray(p, float)
    u = (8.0 - p[..., 1]) / 16.0 * BEV
    v = (X_HI - p[..., 0]) / (X_HI - X_LO) * BEV
    return np.stack([u, v], -1)


# --------------------------------------------------------------------------------------------- long world + stream
def long_rollout(rng, steps, n=9):
    """World with respawning: a pedestrian that has been outside the camera view for 12 consecutive steps re-enters
    ahead with a NEW identity (windows only use agents whose identity is constant over all 20 steps)."""
    w = init_world(rng, n)
    for _ in range(4):
        w = step_world(w, rng)
    P, E, Y, ID = [], [], [], []
    ids = np.arange(n)
    nxt = n
    away = np.zeros(n, int)
    for _ in range(steps):
        q = to_ego(w["pos"], w["ego"], w["yaw"])
        r, b = np.linalg.norm(q, axis=1), np.arctan2(q[:, 1], q[:, 0])
        away = np.where((r > R_MAX) | (np.abs(b) > FOV), away + 1, 0)
        out = away >= 12
        away[out] = 0
        for i in np.where(out)[0]:
            loc = np.array([rng.uniform(8, 14), rng.uniform(-7, 7)])
            w["pos"][i] = from_ego(loc, w["ego"], w["yaw"])
            g = from_ego(np.array([rng.uniform(-4, 16), rng.uniform(-9, 9)]), w["ego"], w["yaw"])
            w["goal"][i] = g
            d = g - w["pos"][i]
            w["vel"][i] = d / max(np.linalg.norm(d), 1e-6) * w["vpref"][i]
            ids[i] = nxt; nxt += 1
        P.append(w["pos"].copy()); E.append(w["ego"].copy()); Y.append(w["yaw"]); ID.append(ids.copy())
        w = step_world(w, rng)
    return np.array(P), np.array(E), np.array(Y), np.array(ID)


def stream(P, E, Y, ID, rng):
    """Detections for the whole rollout with the SAME corruption model as ob/scene.observe (bursts become a per-step
    hazard so gaps persist across frames). -> world positions det (T, n, 2), ego-frame det (T, n, 2), vis, occl, switch."""
    T, n = P.shape[:2]
    det_w, det_e = np.zeros((T, n, 2)), np.zeros((T, n, 2))
    vis, occl, swf = np.zeros((T, n), bool), np.zeros((T, n), bool), np.zeros((T, n), bool)
    lost = np.zeros(n, int)
    for k in range(T):
        q = to_ego(P[k], E[k], Y[k])
        r, b = np.linalg.norm(q, axis=1), np.arctan2(q[:, 1], q[:, 0])
        iv = (r > R_MIN) & (r < R_MAX) & (np.abs(b) < FOV)
        oc = np.zeros(n, bool)
        for i in range(n):
            closer = iv & (r < r[i])
            overlap = np.abs(b - b[i]) < (0.25 / np.maximum(r, 0.1) + 0.25 / max(r[i], 0.1))
            if (closer & overlap).any():
                oc[i] = rng.random() < 0.85
        start = (lost == 0) & (rng.random(n) < 0.3 / T_OBS)
        lost[start] = rng.integers(1, 5, start.sum())
        v = iv & ~oc & (lost == 0) & (rng.random(n) > 0.08)
        lost = np.maximum(lost - 1, 0)
        rn = r + rng.normal(0, 1, n) * (0.05 + 0.03 * r)
        bn = b + rng.normal(0, np.deg2rad(0.6), n)
        qn = np.stack([rn * np.cos(bn), rn * np.sin(bn)], 1)
        sw = v & (rng.random(n) < 0.04)
        for i in np.where(sw)[0]:
            dd = np.linalg.norm(q - q[i], axis=1); dd[i] = 1e9
            j = int(np.argmin(dd))
            qn[i] = q[j] if dd[j] < 2.0 else q[i] + rng.normal(0, 1, 2) / np.sqrt(2)
        det_e[k], det_w[k] = qn, from_ego(qn, E[k], Y[k])
        vis[k], occl[k], swf[k] = v, oc & iv, sw
    return det_w, det_e, vis, occl, swf


def window(P, E, Y, ID, S, t):
    """Model inputs for 'now' = step t (history t-7..t, future t+1..t+12), in the t ego frame."""
    det_w, det_e, vis, _, _ = S
    n = P.shape[1]
    ks = np.arange(t - T_OBS + 1, t + 1)
    feats = np.zeros((N_MAX, T_OBS, N_FEAT), np.float32)
    hist, fut = np.zeros((N_MAX, T_OBS, 2), np.float32), np.zeros((N_MAX, T_FUT, 2), np.float32)
    mask = np.zeros(N_MAX, bool)
    alive = (ID[t - T_OBS + 1: t + T_FUT + 1] == ID[t]).all(0)                   # same identity over the window
    for i in range(n):
        cur = to_ego(det_w[ks, i], E[t], Y[t])
        qn = det_e[ks, i]
        rn = np.linalg.norm(qn, axis=1); bn = np.arctan2(qn[:, 1], qn[:, 0])
        f = np.concatenate([cur, qn, (bn / FOV)[:, None], (1 / np.maximum(rn, 0.3))[:, None], np.ones((T_OBS, 1))], 1)
        vv = vis[ks, i]
        feats[i, vv] = f[vv]
        hist[i] = to_ego(P[ks, i], E[t], Y[t])
        fut[i] = to_ego(P[t + 1: t + T_FUT + 1, i], E[t], Y[t])
        mask[i] = alive[i] and vv.sum() >= 2
    return feats, hist, fut, mask


# --------------------------------------------------------------------------------------------- inference
@torch.no_grad()
def infer(models, est, feats, mask, seed):
    f, m = torch.from_numpy(feats)[None], torch.from_numpy(mask)[None]
    e = est(f)
    out = {}
    for k, mod in models.items():
        g = torch.Generator().manual_seed(seed)
        out[k] = mod.sample(e, f, m, k=20, steps=10, gen=g)[0].numpy()             # (N, K, H, 2)
    return e[0].numpy(), out


def score(fut, pred, mask):
    d = np.linalg.norm(pred - fut[:, None], axis=-1).mean(-1)                      # (N, K)
    best = d.argmin(1)
    return d.min(1)[mask], best


def score_seed(seed, models, est, n=8):
    rng = np.random.default_rng(seed)
    P, E, Y, ID = long_rollout(rng, T_OBS + n + T_FUT + 1)
    S = stream(P, E, Y, ID, rng)
    acc = {k: [] for k in models}
    for t in range(T_OBS - 1, T_OBS - 1 + n):
        feats, hist, fut, mask = window(P, E, Y, ID, S, t)
        if not mask.any():
            continue
        _, pr = infer(models, est, feats, mask, seed)
        for k in models:
            acc[k] += list(score(fut, pr[k], mask)[0])
    return {k: float(np.mean(v)) if v else np.nan for k, v in acc.items()}


# --------------------------------------------------------------------------------------------- drawing
def camera(P, E, Y, ID, S, t, w=416, h=260):
    img = np.full((h, w, 3), 28, np.uint8)
    hor, fpx, hc = int(h * 0.42), w / 2 / np.tan(FOV), 1.2
    img[hor:] = (40, 44, 40)
    q = to_ego(P[t], E[t], Y[t])
    det_e, vis, occl, swf = S[1][t], S[2][t], S[3][t], S[4][t]
    for i in np.argsort(-q[:, 0]):                                                 # far to near
        x, y = q[i]
        if x < R_MIN or abs(np.arctan2(y, x)) > FOV or x > R_MAX:
            continue
        u = w / 2 - fpx * y / x
        top, bot = hor - fpx * (1.75 - hc) / x, hor + fpx * hc / x
        bw = fpx * 0.5 / x
        cv2.rectangle(img, (int(u - bw / 2), int(top)), (int(u + bw / 2), int(bot)), (95, 95, 95), -1)
        cv2.circle(img, (int(u), int(top + bw * 0.45)), max(int(bw * 0.4), 2), (125, 125, 125), -1)
        if occl[i]:
            for yy in range(int(top), int(bot), 8):
                cv2.line(img, (int(u - bw / 2 - 2), yy), (int(u - bw / 2 - 2), yy + 4), (60, 60, 230), 1)
                cv2.line(img, (int(u + bw / 2 + 2), yy), (int(u + bw / 2 + 2), yy + 4), (60, 60, 230), 1)
            put(img, "occluded", (u - bw / 2, top - 4), 0.32, (60, 60, 230))
        if vis[i]:
            xd, yd = det_e[i]
            ud, s = w / 2 - fpx * yd / max(xd, 0.3), fpx / max(xd, 0.3)
            tb, bb = hor - s * (1.75 - hc), hor + s * hc
            c = AG[ID[t, i] % len(AG)]
            cv2.rectangle(img, (int(ud - 0.3 * s), int(tb)), (int(ud + 0.3 * s), int(bb)), c, 1)
            put(img, f"#{ID[t, i]}" + (" ID-SWITCH" if swf[i] else ""), (ud - 0.3 * s, tb - 4), 0.32,
                (60, 60, 230) if swf[i] else c)
    return img


def bev_panel(feats, est, fut, hist, mask, pred, best, col, heavy):
    img = np.full((BEV, BEV, 3), 20, np.uint8)
    o = bev_px([0.0, 0.0])
    for a in (-FOV, FOV):
        cv2.line(img, tuple(o.astype(int)), tuple(bev_px([R_MAX * np.cos(a), R_MAX * np.sin(a)]).astype(int)), (60, 60, 60), 1)
    for x in range(0, 15, 2):
        yy = int(bev_px([x, 0])[1]); put(img, f"{x}m", (2, yy), 0.3, (90, 90, 90))
        cv2.line(img, (24, yy), (BEV, yy), (34, 34, 34), 1)
    cv2.fillPoly(img, [np.array([o + [0, -9], o + [-6, 6], o + [6, 6]], np.int32)], (230, 230, 230))
    over = img.copy()
    for i in np.where(mask)[0]:
        for k in range(pred.shape[1]):
            pts = bev_px(np.vstack([est[i, -1:], pred[i, k]])).astype(np.int32)
            cv2.polylines(over, [pts], False, col, 1, cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.45, img, 0.55, 0)
    for i in np.where(mask)[0]:
        g = bev_px(np.vstack([hist[i, -1:], fut[i]])).astype(np.int32)
        cv2.polylines(img, [g], False, COL["gt"], 2, cv2.LINE_AA)
        cv2.polylines(img, [bev_px(hist[i]).astype(np.int32)], False, (60, 120, 60), 1, cv2.LINE_AA)
        b = bev_px(np.vstack([est[i, -1:], pred[i, best[i]]])).astype(np.int32)
        cv2.polylines(img, [b], False, col, 2, cv2.LINE_AA)
        cv2.polylines(img, [bev_px(est[i]).astype(np.int32)], False, COL["est"], 1, cv2.LINE_AA)
        for j in range(T_OBS):
            if feats[i, j, 6] > 0:
                cv2.circle(img, tuple(bev_px(feats[i, j, :2]).astype(int)), 3, (200, 200, 200), 1, cv2.LINE_AA)
        if heavy[i]:
            put(img, "HEAVY", bev_px(est[i, -1]) + [6, 12], 0.32, (60, 60, 230))
    return img


def frame_panel(cv, img, x0, y0, title, col=COL["txt"], sub=None):
    h, w = img.shape[:2]
    cv[y0:y0 + h, x0:x0 + w] = img
    cv2.rectangle(cv, (x0 - 1, y0 - 1), (x0 + w, y0 + h), col, 1)
    put(cv, title, (x0 + 2, y0 - 6), 0.42, col)
    if sub:
        put(cv, sub, (x0 + 6, y0 + h - 8), 0.38, (225, 225, 225))


def vis_strip(cv, x0, y0, w, h, feats, mask, ids, heavy):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, "detections in the last 8 steps (filled = seen)", (x0 + 6, y0 + 16), 0.38)
    for r, i in enumerate(np.where(mask)[0][:6]):
        yy = y0 + 30 + r * 17
        put(cv, f"#{ids[i]}", (x0 + 6, yy + 11), 0.34, AG[ids[i] % len(AG)])
        for j in range(T_OBS):
            p0, p1 = (x0 + 50 + j * 22, yy), (x0 + 66 + j * 22, yy + 12)
            cv2.rectangle(cv, p0, p1, AG[ids[i] % len(AG)], -1 if feats[i, j, 6] > 0 else 1)
        if heavy[i]:
            put(cv, "heavy", (x0 + 232, yy + 11), 0.34, (60, 60, 230))


def graph(cv, x0, y0, w, h, hb, ho, n):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, "per-frame minADE@20 (m), mean over tracked pedestrians", (x0 + 6, y0 + 16), 0.42)
    gx, gy, gw, gh, ym = x0 + 34, y0 + 26, w - 44, h - 56, 1.2
    for v in np.linspace(0, ym, 4):
        yy = int(gy + gh - v / ym * gh)
        cv2.line(cv, (gx, yy), (gx + gw, yy), (48, 48, 48), 1)
        put(cv, f"{v:.1f}", (x0 + 4, yy + 4), 0.33, COL["dim"])
    for vals, col in ((hb, COL["base"]), (ho, COL["ob"])):
        pts = [(int(gx + i / (n - 1) * gw), int(gy + gh - min(v, ym) / ym * gh)) for i, v in enumerate(vals) if np.isfinite(v)]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(cv, a, b, col, 2, cv2.LINE_AA)
    mb, mo = np.nanmean(hb) if hb else np.nan, np.nanmean(ho) if ho else np.nan
    put(cv, f"baseline (clean-trained)  clip mean {mb:.2f}", (x0 + 8, y0 + h - 10), 0.38, COL["base"])
    put(cv, f"ObsBridge-style  clip mean {mo:.2f}", (x0 + w // 2 + 20, y0 + h - 10), 0.38, COL["ob"])


def table(cv, x0, y0, w, h, S):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    R = S["rows"]
    put(cv, f"held-out {S['n_scenes']} synthetic scenes, {S['n_agents']} pedestrians, 3 seeds", (x0 + 6, y0 + 16), 0.42)
    put(cv, "minADE@20   minFDE@20   heavy FDE", (x0 + 300, y0 + 38), 0.38, COL["dim"])
    rows = (("oracle", "ORACLE: clean history (not available)", COL["gt"]),
            ("clean", "baseline: trained on clean history", COL["base"]),
            ("est", "trained on estimated history", COL["dim"]),
            ("curr", "+ agent-wise curriculum", COL["dim"]),
            ("est_ad", "+ geometry adapter (no curriculum)", COL["dim"]),
            ("obsbridge", "ObsBridge-style: curriculum + adapter", COL["ob"]))
    for j, (k, lab, col) in enumerate(rows):
        if k not in R:
            continue
        yy = y0 + 60 + j * 22
        put(cv, lab, (x0 + 6, yy), 0.38, col)
        put(cv, f"{R[k]['ade']:.3f}       {R[k]['fde']:.3f}       {R[k]['fde_heavy']:.3f}", (x0 + 310, yy), 0.4, col)
    put(cv, "all rows except ORACLE see the frozen estimator's recovered history", (x0 + 6, y0 + h - 10), 0.34, COL["dim"])


def clip(seed, models, est, S, label, note, frames, n=40):
    rng = np.random.default_rng(seed)
    P, E, Y, ID = long_rollout(rng, T_OBS + n + T_FUT + 1)
    ST = stream(P, E, Y, ID, rng)
    hb, ho = [], []
    for f, t in enumerate(range(T_OBS - 1, T_OBS - 1 + n)):
        feats, hist, fut, mask = window(P, E, Y, ID, ST, t)
        e, pr = infer(models, est, feats, mask, seed * 1000 + f)
        heavy = np.zeros(N_MAX, bool)
        n_ag = P.shape[1]
        vcount = (feats[..., 6] > 0).sum(1)
        heavy[:] = (vcount <= 4) | (feats[:, -1, 6] == 0)
        sb, bb = score(fut, pr["base"], mask)
        so, bo = score(fut, pr["ob"], mask)
        hb.append(float(sb.mean()) if mask.any() else np.nan)
        ho.append(float(so.mean()) if mask.any() else np.nan)
        cv = np.full((720, 1280, 3), 22, np.uint8)
        ids = np.zeros(N_MAX, int); ids[:n_ag] = ID[t]
        frame_panel(cv, camera(P, E, Y, ID, ST, t), 12, 40, "INPUT: ego camera + tracker (noisy, occluded)")
        vis_strip(cv, 12, 312, 416, 140, feats, mask, ids, heavy & mask)
        frame_panel(cv, bev_panel(feats, e, fut, hist, mask, pr["base"], bb, COL["base"], heavy & mask), 436, 40,
                    "BASELINE: clean-trained, fed recovered history", COL["base"],
                    sub=f"minADE@20 {hb[-1]:.2f} m" if mask.any() else "no tracked pedestrian")
        frame_panel(cv, bev_panel(feats, e, fut, hist, mask, pr["ob"], bo, COL["ob"], heavy & mask), 860, 40,
                    "ObsBridge-style: curriculum + geometry adapter", COL["ob"],
                    sub=f"minADE@20 {ho[-1]:.2f} m" if mask.any() else "no tracked pedestrian")
        graph(cv, 12, 470, 616, 214, hb, ho, n)
        table(cv, 644, 470, 624, 214, S)
        put(cv, f"{label}: {note}   t = {f * DT:.1f} s", (12, 18), 0.5, (120, 220, 255))
        put(cv, "BEV: hollow dots = raw detections | white = recovered history | dark green = true past | green = TRUE "
                "future 4.8 s | thin = 20 samples | thick = best of 20", (12, 702), 0.36, (200, 200, 200))
        put(cv, "SYNTHETIC pedestrians and camera, my re-implementation from the abstract of arXiv 2611.32447 - not the "
                "authors' model, data or EgoTraj-TBD", (12, 716), 0.36, COL["dim"])
        frames.append(cv)
    fb = int(np.nansum(np.array(hb) < np.array(ho)))                              # frames the baseline wins
    return dict(seed=seed, base=float(np.nanmean(hb)), ob=float(np.nanmean(ho)), base_wins_frames=fb,
                frames=int(np.isfinite(hb).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/obsbridge_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--pool", type=int, default=100)
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    models, est = {"base": load("clean", 0), "ob": load("obsbridge", 0)}, load_estimator()
    # clip selection rules, fixed before rendering:
    #   scene 1 RANDOM = seed 83
    #   scene 2 WIN  = median (by baseline - ObsBridge minADE over the first 8 frames) of pool seeds where ObsBridge wins
    #   scene 3 LOSS = median of pool seeds where ObsBridge loses (if none: its smallest advantage)
    pool = {sd: score_seed(sd, models, est) for sd in range(2000, 2000 + a.pool)}
    diff = {sd: v["base"] - v["ob"] for sd, v in pool.items() if np.isfinite(v["base"] - v["ob"])}
    wins = sorted([s for s, d in diff.items() if d > 0], key=diff.get)
    losses = sorted([s for s, d in diff.items() if d < 0], key=diff.get)
    win = wins[len(wins) // 2]
    loss = losses[len(losses) // 2] if losses else min(diff, key=diff.get)
    frames = []
    title = np.full((720, 1280, 3), 22, np.uint8)
    put(title, "Day 83 - ObsBridge: forecasting pedestrians from a broken history", (190, 280), 0.95, COL["txt"], 2)
    put(title, "clean-trained forecaster vs agent-wise curriculum + residual geometry adapter", (215, 330), 0.68, COL["ob"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2611.32447", (335, 380), 0.68, COL["dim"], 1)
    frames += [title] * 8
    info = [clip(83, models, est, S, "scene 1", "RANDOM scene (seed 83)", frames)]
    info.append(clip(win, models, est, S, "scene 2", f"SELECTED: median ObsBridge WIN ({len(wins)} of {len(diff)} pool scenes)", frames))
    note3 = (f"SELECTED: median ObsBridge LOSS ({len(losses)} of {len(diff)} pool scenes)" if losses else
             f"SELECTED: ObsBridge's SMALLEST advantage (0 losses in {len(diff)} pool scenes)")
    info.append(clip(loss, models, est, S, "scene 3", note3, frames))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    imageio.mimsave(out, [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in rgb], duration=0.2, loop=0)
    if a.mp4:
        imageio.mimsave(ROOT / a.mp4, rgb, fps=5, codec="libx264", quality=7, macro_block_size=8)
    cv2.imwrite(str(out.with_name("still.png")), frames[8 + 20])
    clips = dict(info=info, n_pool=len(diff), n_win=len(wins), n_loss=len(losses),
                 pool_mean_base=float(np.nanmean([v["base"] for v in pool.values()])),
                 pool_mean_ob=float(np.nanmean([v["ob"] for v in pool.values()])))
    json.dump(clips, open(ROOT / "results/clips.json", "w"), indent=1)
    print(f"{len(frames)} frames -> {out}")
    print(json.dumps(clips, indent=1))


if __name__ == "__main__":
    main()
