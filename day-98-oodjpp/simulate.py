"""Real-time synthetic "AI in action" clip (OpenCV): a joint predictor-planner with and without the OOD filter.

Three closed-loop episodes, picked by rules fixed BEFORE rendering (not by outcome):
    1. ADVERSARIAL cut-in   set `adv`, the first episode (index order) in which the neighbour cuts in on the baseline
    2. OOD emergency brake  set `ood_brake`, episode 0
    3. OOD fast, benign     set `ood_fast`, episode 0 (false alarms show up here)
Two stacked bird's-eye panels drive the SAME scenario (seed-0 models):
    top     BASELINE: joint predictor trained on real data only, executes its most likely mode
    bottom  FULL: trained on real + Stackelberg counterfactuals, candidates filtered by contrastive similarity and
            anchor reconstruction error, contingency (-6 m/s^2) when nothing passes
Overlays: grey dots = observed 2 s history (INPUT); white dashed = what really happens next 3 s (GROUND TRUTH);
thin cyan = the K = 6 predicted joint modes for the lead and neighbour; thick green = executed ego plan (red when the
contingency is active); red flash = collision. Right column: ego speed, gap to the car ahead in lane, and the filter
score of the most likely candidate vs its threshold.

    python simulate.py --out assets/oodjpp_simulation.gif --mp4 assets/oodjpp_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import N_TEST, SET_SEED, build, make_controller
from oodjpp.world import DT, F, H, INLANE_Y, LANE, LEN, REPLAN, T, T0, outcomes, run_episodes, sample_params
from train import ROOT

W, HH, FPS = 1280, 720, 10
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), road=(52, 52, 52), lane=(170, 170, 170),
           ego=(255, 200, 80), lead=(80, 160, 255), nb=(220, 120, 255), gt=(255, 255, 255), pred=(255, 220, 0),
           base=(0, 150, 255), full=(90, 230, 90), bad=(60, 60, 255), panel=(70, 70, 70), exp=(170, 170, 170))
X_BACK, X_AHEAD = 22.0, 78.0
PX, PY = 880 / (X_BACK + X_AHEAD), 16.0                      # px per metre along / across the road (lateral x1.8)


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class Panel:
    def __init__(self, x0, y0, h=175):
        self.x0, self.y0, self.w, self.h = x0, y0, 880, h
        self.yc = y0 + h // 2 + 42                                # screen y of lane 0 centre

    def P(self, x, y, xe):
        return int(self.x0 + (x - xe + X_BACK) * PX), int(self.yc - y * PY)

    def background(self, img):
        cv2.rectangle(img, (self.x0, self.y0), (self.x0 + self.w, self.y0 + self.h), (28, 32, 28), -1)
        top, bot = self.yc - int(1.5 * LANE * PY), self.yc + int(0.5 * LANE * PY)
        cv2.rectangle(img, (self.x0, top), (self.x0 + self.w, bot), COL["road"], -1)
        cv2.line(img, (self.x0, top), (self.x0 + self.w, top), COL["lane"], 2)
        cv2.line(img, (self.x0, bot), (self.x0 + self.w, bot), COL["lane"], 2)
        ym = self.yc - int(0.5 * LANE * PY)
        for xs in range(self.x0, self.x0 + self.w, 30):
            cv2.line(img, (xs, ym), (xs + 15, ym), COL["lane"], 1)

    def car(self, img, x, y, xe, col, fill=True):
        a, b = self.P(x - LEN / 2, y + 0.9, xe), self.P(x + LEN / 2, y - 0.9, xe)
        cv2.rectangle(img, a, b, col, -1 if fill else 1)

    def poly(self, img, xs, ys, xe, col, th=1, dashed=False):
        pts = [self.P(x, y, xe) for x, y in zip(xs, ys)]
        for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
            if dashed and i % 2:
                continue
            cv2.line(img, p, q, col, th, cv2.LINE_AA)

    def clip(self, img, snap):
        y0, x0 = self.y0, self.x0
        snap[y0:y0 + self.h, x0:x0 + self.w] = img[y0:y0 + self.h, x0:x0 + self.w]
        img[:] = snap


class Plot:
    def __init__(self, img, x0, y0, w, h, xl, yl, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xl, yl
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 14), 0.36)
        self.gx, self.gy, self.gw, self.gh = x0 + 34, y0 + 22, w - 44, h - 32

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys, fmt="{:g}"):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (95, 95, 95), 1)
            put(self.img, fmt.format(y), (self.x0 + 3, p[1] + 4), 0.3, COL["dim"])

    def shade(self, x0, x1, col):
        a, b = self.P(x0, self.yl[1]), self.P(x1, self.yl[0])
        cv2.rectangle(self.img, (a[0], a[1]), (b[0], b[1]), col, -1)

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


def one(p, i):
    return {k: (v[i:i + 1] if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def gap_series(r):
    gl = r["xl"][0] - r["xe"][0] - LEN
    inl = r["yn"][0] < INLANE_Y
    gn = np.where(inl & (r["xn"][0] > r["xe"][0] - LEN), r["xn"][0] - r["xe"][0] - LEN, np.inf)
    return np.minimum(gl, gn)


def run_variant(p, planner):
    rec = run_episodes(p, make_controller(planner, log=True))
    by_k = {k: inf for k, inf in rec["infos"]}
    return rec, by_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/oodjpp_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    base, full = build("real", a.seed, "none"), build("aug", a.seed, "both")
    tau_r, tau_c = full.tau_r, full.tau_c
    # ---------------- episode choice (rules fixed before rendering)
    p_adv = sample_params(np.random.default_rng(SET_SEED["adv"]), N_TEST, "adv")
    cut = ~np.isnan(run_episodes(p_adv, make_controller(base))["ts"])
    segs = [("ADVERSARIAL cut-in (Stackelberg follower)", "adv", int(np.argmax(cut)), p_adv),
            ("OOD: lead emergency brake (never in training)", "ood_brake", 0, None),
            ("OOD: fast but benign highway (32-36 m/s)", "ood_fast", 0, None)]
    S = json.load(open(ROOT / "results/summary.json")) if (ROOT / "results/summary.json").exists() else None
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    gif, stills, info_out = [], {}, {}

    def emit(f, n=1, keep=True):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            if keep:
                gif.append(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA))
            if a.show:
                cv2.imshow("OOD-aware JPP", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((HH, W, 3), 22, np.uint8)
    put(title, "Day 98 - OOD-aware joint prediction & planning (contrastive + reconstruction filtering)", (110, 220), 0.75, COL["txt"], 2)
    put(title, "one network predicts the other cars AND plans the ego; a filter rejects candidates that look unlike real driving", (95, 270), 0.52, COL["hd"])
    put(title, "TOP: trained on real data, executes its most likely mode    BOTTOM: + counterfactual cut-ins + filter + contingency brake",
        (60, 310), 0.5, COL["dim"])
    put(title, "3 episodes picked by fixed rules before rendering (not by outcome): adversarial = first with a cut-in; OOD = episode 0",
        (80, 360), 0.47, COL["base"])
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.15629 from its abstract, not the authors' model or data", (130, 400), 0.48, COL["dim"])
    emit(title, 15)
    for si, (stitle, kind, ei, pp) in enumerate(segs):
        pp = pp if pp is not None else sample_params(np.random.default_rng(SET_SEED[kind]), N_TEST, kind)
        p = one(pp, ei)
        recs = [run_variant(p, base), run_variant(p, full)]
        rexp = run_episodes(p)
        oc = [outcomes(r) for r, _ in recs]
        info_out[kind] = dict(episode=ei, base=dict(coll=bool(oc[0]["coll"][0]), cut=bool(oc[0]["cut"][0]), min_gap=float(oc[0]["min_gap"][0])),
                              full=dict(coll=bool(oc[1]["coll"][0]), cut=bool(oc[1]["cut"][0]), min_gap=float(oc[1]["min_gap"][0]),
                                        contingency_replans=int(sum(v["contingency"][0] for v in recs[1][1].values()))),
                              expert_min_gap=float(outcomes(rexp)["min_gap"][0]))
        gaps = [gap_series(r) for r, _ in recs]
        coll_k = [int(np.argmax(g < 0)) if (g[T0:] < 0).any() else None for g in gaps]
        hist_sr, cont_on = [], []
        for k in range(15, T + 1):
            t = k * DT
            img = np.full((HH, W, 3), 22, np.uint8)
            put(img, f"Day 98 - OOD-aware joint prediction & planning (toy)   scene {si + 1}/3: {stitle}", (12, 24), 0.55, COL["hd"])
            put(img, f"t = {t:4.1f} s   ({kind} set, episode {ei})   model drives from t = 2.0 s, replans every 0.5 s", (12, 44), 0.4, COL["dim"])
            kr = max(T0, (min(k, T - 1) // REPLAN) * REPLAN)
            for vi, ((rec, infos), name, col) in enumerate(zip(recs, ["BASELINE: real data only, most likely mode",
                                                                       "FULL: + counterfactuals + contrastive/reconstruction filter + contingency"],
                                                               [COL["base"], COL["full"]])):
                pan = Panel(10, 62 + vi * 200)
                snap = img.copy()
                pan.background(img)
                xe = rec["xe"][0, k]
                # INPUT: 2 s history dots
                for kk in range(max(0, k - H + 1), k + 1, 2):
                    for xs, ys in ((rec["xe"], None), (rec["xl"], None), (rec["xn"], rec["yn"])):
                        y = 0.0 if ys is None else ys[0, kk]
                        cv2.circle(img, pan.P(xs[0, kk], y, xe), 2, (120, 120, 120), -1)
                # GROUND TRUTH: next 3 s that actually happen
                j1 = min(T, k + F)
                if j1 > k + 1:
                    pan.poly(img, rec["xl"][0, k:j1], np.full(j1 - k, 0.45), xe, COL["gt"], 1, True)
                    gx, gy = pan.P(rec["xl"][0, j1 - 1], 0.0, xe)
                    cv2.line(img, (gx, gy - 14), (gx, gy + 14), COL["gt"], 2)            # true lead position in 3 s
                    pan.poly(img, rec["xn"][0, k:j1], rec["yn"][0, k:j1], xe, COL["gt"], 1, True)
                # MODEL PREDICTION (last replan)
                cont = False
                if k >= T0 and kr in infos:
                    inf = infos[kr]
                    J, pr, pick = inf["J"][0], inf["prob"][0], int(inf["pick"][0])
                    x0 = rec["xe"][0, kr]
                    for m in range(J.shape[0]):
                        c = tuple(int(v * (0.35 + 0.65 * min(1, pr[m] * 2))) for v in COL["pred"])
                        pan.poly(img, x0 + 50 * J[m, 1], np.full(F, 0.45), xe, c, 1)
                        ex1 = pan.P(x0 + 50 * J[m, 1, -1], 0.45, xe)
                        cv2.circle(img, ex1, 3, c, -1)                                      # predicted lead in 3 s
                        pan.poly(img, x0 + 50 * J[m, 2], LANE * J[m, 3], xe, c, 1)
                    cont = bool(inf["contingency"][0])
                    ex = x0 + 50 * J[pick, 0]
                    if cont:                                               # contingency plan: -6 m/s^2 from now
                        v0 = rec["ve"][0, kr]
                        tt = np.arange(1, F + 1) * DT
                        ex = x0 + np.where(tt < v0 / 6, v0 * tt - 3 * tt ** 2, v0 ** 2 / 12)
                    pan.poly(img, ex, np.full(F, -0.45), xe, COL["bad"] if cont else COL["full"], 3)
                # cars
                pan.car(img, rec["xl"][0, k], 0.0, xe, COL["lead"])
                pan.car(img, rec["xn"][0, k], rec["yn"][0, k], xe, COL["nb"])
                pan.car(img, xe, 0.0, xe, COL["ego"])
                pan.clip(img, snap)
                ttl_col = col
                cv2.rectangle(img, (pan.x0, pan.y0), (pan.x0 + pan.w, pan.y0 + pan.h), col, 1)
                put(img, name, (pan.x0 + 6, pan.y0 + 18), 0.46, ttl_col, 1)
                g = gaps[vi][k]
                line = f"speed {rec['ve'][0, k]:4.1f} m/s   gap ahead {g:5.1f} m" if np.isfinite(g) else f"speed {rec['ve'][0, k]:4.1f} m/s"
                put(img, line, (pan.x0 + 6, pan.y0 + 38), 0.42, COL["txt"])
                if vi == 1 and k >= T0:
                    put(img, "CONTINGENCY: no candidate passed the filter -> brake -6 m/s^2" if cont else "candidate accepted",
                        (pan.x0 + 360, pan.y0 + 38), 0.42, COL["bad"] if cont else COL["full"], 2 if cont else 1)
                if coll_k[vi] is not None and k >= coll_k[vi]:
                    put(img, "COLLISION", (pan.x0 + 700, pan.y0 + 38), 0.6, COL["bad"], 2)
                    if k - coll_k[vi] < 6:
                        cv2.rectangle(img, (pan.x0, pan.y0), (pan.x0 + pan.w, pan.y0 + pan.h), COL["bad"], 4)
            # ---------------- telemetry
            if k >= T0 and kr in recs[1][1]:
                inf = recs[1][1][kr]
                top = int(np.argmax(inf["prob"][0]))
                hist_sr.append((t, inf["sr"][0, top] / tau_r))
                cont_on.append((t, bool(inf["contingency"][0])))
            x0, tl = 905, (1.5, 10.0)
            ts = np.arange(15, k + 1) * DT
            p1 = Plot(img, x0, 62, W - 10 - x0, 150, tl, (0, 40), "ego speed (m/s)")
            p1.grid((0, 10, 20, 30, 40))
            p1.line(np.arange(15, T + 1) * DT, rexp["ve"][0, 15:], COL["exp"], 1)
            p1.line(ts, recs[0][0]["ve"][0, 15:k + 1], COL["base"], 4)
            p1.line(ts, recs[1][0]["ve"][0, 15:k + 1], COL["full"])
            p2 = Plot(img, x0, 222, W - 10 - x0, 150, tl, (-5, 60), "gap to the car ahead in lane (m)")
            p2.grid((0, 20, 40, 60))
            for vi, c in enumerate([COL["base"], COL["full"]]):
                p2.line(ts, np.clip(gaps[vi][15:k + 1], -5, 60), c, 4 - 2 * vi)
            zero = p2.P(tl[0], 0)
            cv2.line(img, (p2.gx, zero[1]), (p2.gx + p2.gw, zero[1]), COL["bad"], 1)
            p3 = Plot(img, x0, 382, W - 10 - x0, 150, tl, (-1, 2), "FULL: recon. error / threshold (log10)")
            for (tt, c) in cont_on:
                if c:
                    p3.shade(tt, tt + REPLAN * DT, (40, 40, 110))
            p3.grid((-1, 0, 1, 2))
            if hist_sr:
                p3.line([h[0] for h in hist_sr], [np.log10(max(h[1], 1e-2)) for h in hist_sr], COL["full"])
            put(img, "grey = privileged expert   orange = baseline   green = full", (x0 + 2, 548), 0.33, COL["dim"])
            put(img, "red band = contingency active   line at 0 = threshold", (x0 + 2, 564), 0.33, COL["dim"])
            if S:
                o0, o1 = S["overall"]["real/none"], S["overall"]["aug/both"]
                put(img, "held-out closed loop, 4 sets x 500 episodes, 3 seeds:", (x0, 590), 0.35, COL["hd"])
                L = [f"success: baseline {100 * o0['success']:.1f} %  ->  full {100 * o1['success']:.1f} %",
                     f"OOD brake: {100 * S['sets']['ood_brake']['real/none']['success']:.1f} % -> {100 * S['sets']['ood_brake']['aug/both']['success']:.1f} %",
                     f"adversarial: {100 * S['sets']['adv']['real/none']['success']:.1f} % -> {100 * S['sets']['adv']['aug/both']['success']:.1f} %",
                     f"benign fast: {100 * S['sets']['ood_fast']['real/none']['success']:.1f} % -> {100 * S['sets']['ood_fast']['aug/both']['success']:.1f} %"]
                for j, s in enumerate(L):
                    put(img, s, (x0, 608 + 17 * j), 0.35)
            put(img, "grey dots = observed 2 s (input)   white dashed / white bar = what really happens next 3 s   cyan = 6 predicted joint modes (dot = lead in 3 s)   "
                     "thick green = executed ego plan (red = contingency)", (12, 700), 0.36, COL["dim"])
            put(img, "lateral scale x1.8   SYNTHETIC 2-lane highway, toy of arXiv 2612.15629", (12, 716), 0.33, COL["dim"])
            emit(img, keep=(k % 2 == 0))
            if k == 60:
                stills[f"still_{kind}"] = img.copy()
        emit(img, 8)
    if writer is not None:
        writer.close()
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    for kk, v in stills.items():
        cv2.imwrite(str(ROOT / f"assets/{kk}.png"), v)
    json.dump(info_out, open(ROOT / "results/clip.json", "w"), indent=1)
    print(json.dumps(info_out, indent=1))


if __name__ == "__main__":
    main()
