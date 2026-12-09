"""Real-time synthetic "AI in action" clip (OpenCV): precedence-aware mode repair at an unprotected intersection.

One held-out test episode, replayed at 10 Hz. At every frame the frozen MARGINAL K = 6 forecaster predicts 4 s of
both agents' motion from the last 2 s; PAMR re-times / re-selects its modes post hoc. Two bird's-eye panels:
    left   BASE predictor: 6 joint modes, each coloured by its PRECEDENCE story (cyan = A enters the zone first,
           orange = B first, grey = neither), line width ~ probability, top-1 drawn thick with zone-entry markers
    right  PAMR: same, warped (re-timed) modes dashed, top-1 chosen by PAMR-Select
    both   true cars, 2 s history trail, white rings = TRUE future positions every 0.5 s (hindsight), conflict zone
right column: P(A first) from the base modes vs the precedence net vs the truth, distance to the zone, speeds.

Scene rule (fixed before rendering): the first contested test episode in which the base mode set MISSES the true
order for >= 5 consecutive frames while PAMR's set contains it. A chosen case; the tables are the evidence.

    python simulate.py --out assets/pamr_simulation.gif --mp4 assets/pamr_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from pamr.models import PAMR, entry_steps, orders
from pamr.world import BOX, DT, H_OBS, H_PRED, LANE, T_EP, features, in_box
from train import ROOT, load, load_models

W, H, FPS = 1280, 720, 10
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), road=(55, 55, 55), lane=(140, 140, 140),
           zone=(0, 200, 255), A=(255, 200, 120), B=(200, 140, 255), o0=(255, 220, 0), o1=(0, 150, 255),
           o2=(140, 140, 140), gt=(255, 255, 255), ok=(90, 230, 90), bad=(60, 60, 255), panel=(70, 70, 70))
OCOL = [COL["o0"], COL["o1"], COL["o2"]]
ONAME = ["A first", "B first", "neither"]
VIEW = (-42.0, 22.0)                                                        # metres, both axes


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class Panel:
    def __init__(self, x0, y0, size):
        self.x0, self.y0, self.size = x0, y0, size
        self.sc = size / (VIEW[1] - VIEW[0])

    def P(self, xy):
        xy = np.asarray(xy, float)
        return np.stack([self.x0 + (xy[..., 0] - VIEW[0]) * self.sc,
                         self.y0 + self.size - (xy[..., 1] - VIEW[0]) * self.sc], -1).astype(np.int32)

    def background(self, img, title, col):
        x0, y0, s = self.x0, self.y0, self.size
        cv2.rectangle(img, (x0, y0), (x0 + s, y0 + s), (30, 34, 30), -1)
        a, b = self.P([-BOX, VIEW[0]]), self.P([BOX, VIEW[1]])
        cv2.rectangle(img, (a[0], b[1]), (b[0], a[1]), COL["road"], -1)
        a, b = self.P([VIEW[0], -BOX]), self.P([VIEW[1], BOX])
        cv2.rectangle(img, (a[0], b[1]), (b[0], a[1]), COL["road"], -1)
        for t in np.arange(VIEW[0] + 1, VIEW[1] - 2, 4.0):                              # centre lines outside the box
            for p, q in (([0, t], [0, t + 2]), ([t, 0], [t + 2, 0])):
                if not (in_box(np.array(p)) or in_box(np.array(q))):
                    cv2.line(img, tuple(self.P(p)), tuple(self.P(q)), COL["lane"], 1)
        ov = img.copy()
        a, b = self.P([-BOX, -BOX]), self.P([BOX, BOX])
        cv2.rectangle(ov, (a[0], b[1]), (b[0], a[1]), COL["zone"], -1)
        cv2.addWeighted(ov, 0.16, img, 0.84, 0, img)
        cv2.rectangle(img, (a[0], b[1]), (b[0], a[1]), COL["zone"], 1)
        put(img, "conflict zone", (a[0] + 4, b[1] + 14), 0.36, COL["zone"])
        cv2.rectangle(img, (x0, y0), (x0 + s, y0 + s), col, 1)
        put(img, title, (x0, y0 - 8), 0.5, col, 2)

    def car(self, img, xy, heading, col):
        h = heading / max(np.linalg.norm(heading), 1e-6)
        n = np.array([-h[1], h[0]])
        c = [xy + 2.25 * h + 0.95 * n, xy + 2.25 * h - 0.95 * n, xy - 2.25 * h - 0.95 * n, xy - 2.25 * h + 0.95 * n]
        cv2.fillPoly(img, [self.P(np.array(c))], col)
        cv2.polylines(img, [self.P(np.array(c))], True, (255, 255, 255), 1, cv2.LINE_AA)

    def path(self, img, pts, col, th, dashed=False):
        q = self.P(pts)
        for i in range(len(q) - 1):
            if not dashed or (i // 2) % 2 == 0:
                cv2.line(img, tuple(q[i]), tuple(q[i + 1]), col, th, cv2.LINE_AA)


def draw_modes(img, pan, S, lp, top1, warped, gt_o):
    """S (K, 2, T, 2), lp (K,) log-probs; returns the precedence orders of the set."""
    o = orders(torch.from_numpy(S)[None])[0].numpy()
    pr = np.exp(lp - lp.max())
    pr = pr / pr.sum()
    for k in np.argsort(pr):                                                # most likely drawn last
        th = 1 + int(round(3 * pr[k])) + (2 if k == top1 else 0)
        th = max(th, 3) if warped[k] else th                               # re-timed modes stay visible
        for a in range(2):
            pan.path(img, S[k, a], OCOL[o[k]], th, dashed=bool(warped[k]))
    for k in [top1] + [j for j in np.nonzero(warped)[0] if j != top1]:      # zone entries: top-1 filled, re-timed hollow
        e = entry_steps(torch.from_numpy(S[k])).numpy()
        for a in range(2):
            if np.isfinite(e[a]):
                p = pan.P(S[k, a, int(e[a]) - 1])
                cv2.circle(img, tuple(p), 5, OCOL[o[k]], -1 if k == top1 else 2, cv2.LINE_AA)
                dy = -6 if k == top1 else 16
                put(img, f"{e[a] * DT:.1f}s", (p[0] + 6, p[1] + dy), 0.38, OCOL[o[k]])
    return o


class Plot:
    def __init__(self, img, x0, y0, w, h, xl, yl, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xl, yl
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 14), 0.36)
        self.gx, self.gy, self.gw, self.gh = x0 + 32, y0 + 22, w - 42, h - 34

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (48, 48, 48), 1)
            put(self.img, f"{y:g}", (self.x0 + 4, p[1] + 4), 0.3, COL["dim"])

    def line(self, x, y, col, th=2, dashed=False):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
            if not dashed or i % 2 == 0:
                cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


@torch.no_grad()
def episode_frames(i, d, base, prec, pamr):
    """Run base + PAMR on every pre-entry frame of test episode i."""
    P = d["P"][i]
    inside = in_box(P)
    out = []
    for t0 in range(H_OBS + 1, T_EP - H_PRED + 1):
        if inside[:, : t0 + 1].any():
            break
        X = torch.from_numpy(features(P, t0))[None]
        cur = torch.from_numpy(P[:, t0])[None]
        vel = X[:, :, -1, 2:4] * 15.0
        speed = vel.norm(dim=-1)
        lane = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
        heading = torch.where(speed[..., None] > 0.3, vel / speed.clamp_min(1e-6)[..., None], lane)
        disp, lp = base(X)
        modes = disp + cur[:, None, :, None]
        pl = prec(X)
        S, LP, top1, warped, _ = pamr(cur, modes, lp, pl, heading, speed)
        gt = P[:, t0 + 1: t0 + 1 + H_PRED]
        gt_o = int(orders(torch.from_numpy(gt)[None])[0])
        ob = orders(modes)[0].numpy()
        op = orders(S)[0].numpy()
        out.append(dict(t0=t0, base=modes[0].numpy(), base_lp=lp[0].numpy(), base_top=int(lp[0].argmax()),
                        pamr=S[0].numpy(), pamr_lp=LP[0].numpy(), pamr_top=int(top1[0]), warped=warped[0].numpy(),
                        prec=pl[0].softmax(0).numpy(), gt_o=gt_o, cov_b=bool((ob == gt_o).any()),
                        cov_p=bool((op == gt_o).any()), top_b=int(ob[int(lp[0].argmax())]), top_p=int(op[int(top1[0])])))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/pamr_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", default="marginal")
    a = ap.parse_args()
    torch.set_num_threads(1)
    base, prec = load_models(a.seed, a.family)
    cfg = json.load(open(ROOT / f"results/tune_{a.family}_seed{a.seed}.json"))["best"]
    pamr = PAMR(cfg["lam"], cfg["w"], cfg["p_min"])
    d = load("test")
    contested = np.abs(d["delta"]) < 1.0
    tried = 0
    for i in np.nonzero(contested)[0]:
        tried += 1
        F = episode_frames(i, d, base, prec, pamr)
        miss = np.array([(not f["cov_b"]) and f["cov_p"] for f in F])
        run = max((len(s) for s in "".join("1" if m else "0" for m in miss).split("0")), default=0)
        if run >= 5:
            break
    P = d["P"][i]
    t_first, t_last = F[0]["t0"], min(F[-1]["t0"] + 25, T_EP)               # keep playing ~2.5 s after the decision
    ent = [int(np.argmax(in_box(P[k]))) for k in range(2)]
    true_order = 0 if ent[0] <= ent[1] else 1
    S = json.load(open(ROOT / "results/summary.json")) if (ROOT / "results/summary.json").exists() else None
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    frames = []

    def emit(f, n=1):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            frames.append(rgb)
            if a.show:
                cv2.imshow("PAMR", f)
                cv2.waitKey(1000 // FPS)

    man = ["straight", "left turn", "right turn"]
    desc = (f"A (northbound, {man[int(d['man'][i, 0])]}) vs B (eastbound, {man[int(d['man'][i, 1])]}); free-flow "
            f"arrival gap {d['delta'][i]:+.2f} s; truth: {ONAME[true_order]}")
    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 96 - PAMR: Precedence-Aware Mode Repair for multimodal trajectory forecasting", (130, 240), 0.8,
        COL["txt"], 2)
    put(title, "a frozen K=6 forecaster predicts 4 s of two cars -> who enters the conflict zone FIRST? -> "
        "PAMR re-times modes (monotonic time warp) + re-selects", (60, 290), 0.5, COL["hd"])
    put(title, f"held-out test episode #{i}: " + desc, (120, 330), 0.46, COL["dim"])
    put(title, f"picked as the FIRST of {tried} contested test episodes where the base mode set misses the true order "
        "for >= 5 frames (a chosen case; the tables are the evidence)", (60, 410), 0.44, COL["o1"])
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.09020 from its abstract, not the authors' model or data",
        (150, 370), 0.48, COL["dim"])
    emit(title, 15)
    hist_t, pb_hist, pn_hist = [], [], []
    last = None
    for t in range(t_first, t_last):
        img = np.full((H, W, 3), 22, np.uint8)
        put(img, "Day 96 - PAMR (toy): who enters the conflict zone first?", (12, 24), 0.56, COL["hd"])
        put(img, f"t = {t * DT:4.1f} s   " + desc, (12, 44), 0.4, COL["dim"])
        f = next((g for g in F if g["t0"] == t), None)
        if f is not None:
            last = f
        pans = [Panel(10, 72, 465), Panel(495, 72, 465)]
        for k, (pan, ttl, col) in enumerate(zip(pans, ["BASE forecaster (marginal, K = 6)", "PAMR (warp + select)"],
                                                 [COL["dim"], COL["ok"]])):
            pan.background(img, ttl, col)
            for ag in range(2):                                                 # history trail
                for j in range(max(0, t - H_OBS), t, 2):
                    if (P[ag, j] > VIEW[0] + 0.5).all():                        # stay inside the panel
                        cv2.circle(img, tuple(pan.P(P[ag, j])), 2, COL["A"] if ag == 0 else COL["B"], -1)
            if f is not None:
                key = "base" if k == 0 else "pamr"
                draw_modes(img, pan, f[key], f[key + "_lp"], f[key + "_top"],
                           f["warped"] if k == 1 else np.zeros(6, bool), f["gt_o"])
                for ag in range(2):                                             # truth, hindsight
                    for j in range(5, H_PRED + 1, 5):
                        if t + j <= T_EP:
                            cv2.circle(img, tuple(pan.P(P[ag, t + j])), 4, COL["gt"], 1, cv2.LINE_AA)
                cov = f["cov_b"] if k == 0 else f["cov_p"]
                top = f["top_b"] if k == 0 else f["top_p"]
                yb = pan.y0 + pan.size + 20
                put(img, "true order in the 6 modes: " + ("YES" if cov else "MISSING"), (pan.x0, yb), 0.45,
                    COL["ok"] if cov else COL["bad"], 2 if not cov else 1)
                put(img, f"top-1 says {ONAME[top]} ({'right' if top == f['gt_o'] else 'WRONG'})", (pan.x0 + 250, yb), 0.45,
                    COL["ok"] if top == f["gt_o"] else COL["bad"])
                if k == 1 and f["warped"].any():
                    put(img, f"{int(f['warped'].sum())} re-timed mode(s) (dashed)", (pan.x0, yb + 20), 0.4, COL["o0"])
            else:
                put(img, f"order resolved: {ONAME[true_order]} (forecasts shown until first zone entry)",
                    (pan.x0, pan.y0 + pan.size + 20), 0.42, COL["dim"])
            for ag in range(2):
                hd = P[ag, t] - P[ag, max(t - 3, 0)]
                if np.linalg.norm(hd) < 0.05:
                    hd = np.array([0.0, 1.0]) if ag == 0 else np.array([1.0, 0.0])
                pan.car(img, P[ag, t], hd, COL["A"] if ag == 0 else COL["B"])
                put(img, "A" if ag == 0 else "B", pan.P(P[ag, t] + np.array([2.2, 2.2])), 0.5,
                    COL["A"] if ag == 0 else COL["B"], 2)
        # ---------------- telemetry
        x0, tt = 975, (t_first * DT, t_last * DT)
        if f is not None:
            pb = np.exp(f["base_lp"] - f["base_lp"].max())
            ob = orders(torch.from_numpy(f["base"])[None])[0].numpy()
            hist_t.append(t * DT)
            pb_hist.append(float((pb * (ob == 0)).sum() / pb.sum()))
            pn_hist.append(float(f["prec"][0]))
        p1 = Plot(img, x0, 60, W - 10 - x0, 165, tt, (0, 1), "P(A enters first)")
        p1.grid((0, 0.5, 1))
        p1.line([tt[0], tt[1]], [float(true_order == 0)] * 2, COL["gt"], 1, dashed=True)
        p1.line(hist_t, pb_hist, COL["dim"], 2)
        p1.line(hist_t, pn_hist, COL["ok"], 2)
        put(img, "grey: base modes   green: precedence net   white: truth", (x0 + 6, 240), 0.32, COL["dim"])
        ts = np.arange(t_first, t + 1)
        dist = [np.maximum(np.abs(P[ag, ts]).max(-1) - BOX, 0) for ag in range(2)]
        p2 = Plot(img, x0, 250, W - 10 - x0, 140, tt, (0, 40), "distance to the zone (m, 0 = inside)")
        p2.grid((0, 20, 40))
        p2.line(ts * DT, dist[0], COL["A"])
        p2.line(ts * DT, dist[1], COL["B"])
        spd = [np.linalg.norm(P[ag, ts] - P[ag, ts - 1], axis=-1) / DT for ag in range(2)]
        p3 = Plot(img, x0, 400, W - 10 - x0, 140, tt, (0, 14), "speed (m/s)   A blue  B pink")
        p3.grid((0, 7, 14))
        p3.line(ts * DT, spd[0], COL["A"])
        p3.line(ts * DT, spd[1], COL["B"])
        if S:
            o = S["marginal"]["open"]
            yb = 560
            put(img, "held-out, open windows, marginal, 3 seeds:", (x0, yb), 0.36, COL["hd"])
            L = [f"order coverage {100 * o['base']['coverage']:.1f} -> {100 * o['pamr']['coverage']:.1f} %",
                 f"order collapse {100 * o['base']['collapse']:.1f} -> {100 * o['pamr']['collapse']:.1f} %",
                 f"top-1 order acc {100 * o['base']['top1_order_acc']:.1f} -> {100 * o['pamr']['top1_order_acc']:.1f} %",
                 f"minADE {o['base']['minADE']:.2f} -> {o['pamr']['minADE']:.2f} m"]
            for j, sx in enumerate(L):
                put(img, sx, (x0, yb + 20 + 18 * j), 0.36)
        put(img, "SYNTHETIC world, 432 k-param MLP: a toy of arXiv 2612.09020", (x0 - 10, 662), 0.32, COL["dim"])
        put(img, "cyan = mode says A first   orange = B first   grey = neither   thick = top-1   dashed = re-timed"
                 "   white rings = TRUE future every 0.5 s   dots = 2 s history   filled / hollow dot = zone entry (top-1 / re-timed)", (12, 712), 0.34, COL["dim"])
        emit(img)
    emit(cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), 12)
    if writer is not None:
        writer.close()
    gif = [cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA) for fr in frames[::2]]
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    miss_idx = [k for k, g in enumerate(F) if not g["cov_b"] and g["cov_p"]]
    for nm, k in (("still_miss", 15 + miss_idx[len(miss_idx) // 2]), ("still_start", 15 + 3), ("still_end", len(frames) - 1)):
        cv2.imwrite(str(ROOT / f"assets/{nm}.png"), cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR))
    info = dict(episode=int(i), tried=tried, true_order=ONAME[true_order], frames=len(F),
                base_missing=int(sum(not g["cov_b"] for g in F)), pamr_missing=int(sum(not g["cov_p"] for g in F)),
                base_top_wrong=int(sum(g["top_b"] != g["gt_o"] for g in F)),
                pamr_top_wrong=int(sum(g["top_p"] != g["gt_o"] for g in F)), desc=desc)
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
