"""Real-time synthetic "AI in action" clip (OpenCV): dispersion-gated sensor acquisition.

One continuous 16 s drive (Episode, seed 94, scripted before rendering). Every 0.1 s the VLA-lite planner sees the
FRONT camera only and draws 16 trajectory samples. Split-half dispersion (half A) is compared with the threshold
calibrated on validation (30 % camera-on rate). Above it the planner LOOKS: tele + both side cameras switch on for
that frame and it replans; below it the front-only plan (medoid of half B) is executed.

    left    bird's-eye view, 160 m: TRUE agents (white outlines), what the front camera sees (orange), what the extra
            cameras add when switched on (green), sensor footprints (front always; tele / sides when ON)
    middle  plan panels: 16 front-only samples (half A cyan = dispersion, half B magenta, executed = thick magenta)
            vs the expert's TRUE 3 s plan (white); and the same after LOOK with all cameras (green)
    right   live telemetry: dispersion vs threshold (camera-on spans shaded), plan error front-only vs gated, and the
            held-out numbers
    python simulate.py --out assets/lookorwait_simulation.gif --mp4 assets/lookorwait_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from lookorwait.models import dispersion, medoid, split_half
from lookorwait.world import SENSORS, Episode, LANE_W, perceive_all, visible_mask, config_sensors
from train import ROOT, load_model

W, H, FPS = 1280, 720, 10
K = 16
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), a=(255, 220, 0), b=(230, 90, 255),
           look=(90, 230, 90), front=(0, 165, 255), gt=(255, 255, 255), panel=(70, 70, 70), road=(48, 48, 48),
           tau=(80, 80, 255))


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class View:
    """Metric ego-frame -> pixel mapping for a panel (uniform scale)."""

    def __init__(self, x0, y0, w, h, xr, yr):
        self.x0, self.y0, self.w, self.h, self.xr, self.yr = x0, y0, w, h, xr, yr
        self.s = w / (xr[1] - xr[0])

    def P(self, x, y):
        return (int(round(self.x0 + (x - self.xr[0]) * self.s)), int(round(self.y0 + (self.yr[1] - y) * self.s)))


def draw_road(img, V, d_int):
    for xc in (-LANE_W, 0.0, LANE_W):
        p, q = V.P(xc - LANE_W / 2, V.yr[1]), V.P(xc + LANE_W / 2, V.yr[0])
        cv2.rectangle(img, p, q, COL["road"], -1)
    if d_int > -20:
        p, q = V.P(V.xr[0], d_int + 4.5), V.P(V.xr[1], d_int - 4.5)
        cv2.rectangle(img, p, q, COL["road"], -1)
        a, b = V.P(-LANE_W * 1.5, d_int - 6.0), V.P(LANE_W * 0.5, d_int - 6.0)
        cv2.line(img, a, b, (200, 200, 200), 1)
    for xl in (-LANE_W / 2, LANE_W / 2):
        for y in np.arange(V.yr[0], V.yr[1], 6.0):
            cv2.line(img, V.P(xl, y), V.P(xl, y + 3), (110, 110, 110), 1)


def draw_box(img, V, a, col, fill=False, th=1):
    hl, hw = a[5] / 2, a[6] / 2
    pts = np.array([V.P(a[1] + sx * hw, a[2] + sy * hl) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.int32)
    if fill:
        cv2.fillPoly(img, [pts], col)
    cv2.polylines(img, [pts], True, (255, 255, 255) if fill else col, th, cv2.LINE_AA)


def sector(img, V, name, col, alpha, on=True):
    lo, hi, r = SENSORS[name]
    pts = [V.P(0, 0)] + [V.P(r * math.sin(math.radians(t)), r * math.cos(math.radians(t)))
                         for t in np.linspace(lo, hi, 40)]
    pts = np.array(pts, np.int32)
    if on:
        ov = img.copy()
        cv2.fillPoly(ov, [pts], col)
        cv2.addWeighted(ov, alpha, img, 1 - alpha, 0, img)
        cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)
    else:
        for i in range(0, len(pts) - 1, 2):
            cv2.line(img, tuple(pts[i]), tuple(pts[i + 1]), (90, 90, 90), 1, cv2.LINE_AA)


def ego_box(img, V):
    a = np.array([0, 0.0, 0.0, 0, 0, 4.6, 1.9])
    draw_box(img, V, a, (255, 255, 255), fill=True)


def traj(img, V, P, col, th=1, dots=False):
    pts = [V.P(0, 0)] + [V.P(*p) for p in P]
    for p, q in zip(pts[:-1], pts[1:]):
        cv2.line(img, p, q, col, th, cv2.LINE_AA)
    if dots:
        for p in pts[1:]:
            cv2.circle(img, p, 3, col, 1, cv2.LINE_AA)


class Plot:
    def __init__(self, img, x0, y0, w, h, xl, yl, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xl, yl
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 15), 0.38)
        self.gx, self.gy, self.gw, self.gh = x0 + 34, y0 + 24, w - 44, h - 40

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys, xs):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (48, 48, 48), 1)
            put(self.img, f"{y:g}", (self.x0 + 6, p[1] + 4), 0.3, COL["dim"])
        for x in xs:
            p = self.P(x, self.yl[0])
            put(self.img, f"{x:g}", (p[0] - 6, self.gy + self.gh + 12), 0.3, COL["dim"])

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)

    def span(self, xa, xb, col):
        p, q = self.P(xa, self.yl[1]), self.P(xb, self.yl[0])
        ov = self.img.copy()
        cv2.rectangle(ov, p, q, col, -1)
        cv2.addWeighted(ov, 0.25, self.img, 0.75, 0, self.img)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/lookorwait_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seconds", type=float, default=16.0)
    ap.add_argument("--run", default="vla_s0")
    a = ap.parse_args()
    torch.set_num_threads(2)
    Sm = json.load(open(ROOT / "results/summary.json"))
    R = Sm["runs"][a.run]
    tau = R["tau"]
    net = load_model(a.run)
    ep = Episode(94)
    prng = np.random.default_rng(7)
    torch.manual_seed(94)
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    frames = []
    hist = dict(t=[], disp=[], on=[], ef=[], eg=[])

    def emit(f, n=1):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            frames.append(rgb)
            if a.show:
                cv2.imshow("Look or Wait", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 94 - Look or Wait: let the planner's own SAMPLING DISPERSION decide when to switch on more cameras",
        (60, 260), 0.68, COL["txt"], 2)
    put(title, "front camera only -> 16 trajectory samples -> split-half dispersion > threshold ?  LOOK (tele + side cameras)"
        " : act", (90, 310), 0.52, COL["hd"])
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.04672 (paper: 10B driving VLA, real data), not the "
        "authors' model or data", (110, 360), 0.5, COL["dim"])
    emit(title, 15)
    n_steps = int(round(a.seconds / 0.1))
    big = View(12, 60, 360, 600, (-45, 45), (-30, 120))
    for step in range(n_steps + 1):
        t = round(step * 0.1, 3)
        sc, GT, meta = ep.step(t)
        tok, msk, ego = perceive_all(sc, prng)
        T = lambda c: (torch.from_numpy(tok[c:c + 1]), torch.from_numpy(msk[c:c + 1]), torch.from_numpy(ego[c:c + 1]))
        S0, _ = net.sample(*T(0), k=K)
        d0, plan0 = split_half(S0)
        look = float(d0[0]) > tau
        S7, _ = net.sample(*T(7), k=K)
        _, plan7 = split_half(S7)
        G = torch.from_numpy(GT)
        ef = float((plan0[0] - G).norm(dim=-1).mean())
        e7 = float((plan7[0] - G).norm(dim=-1).mean())
        hist["t"].append(t), hist["disp"].append(float(d0[0])), hist["on"].append(look)
        hist["ef"].append(ef), hist["eg"].append(e7 if look else ef)
        img = np.full((H, W, 3), 22, np.uint8)
        put(img, "Day 94 - Look or Wait (toy): dispersion-gated sensor acquisition for a driving planner", (12, 24), 0.56,
            COL["hd"])
        why = ", ".join(meta["reasons"]) or "cruise"
        put(img, f"t = {t:4.1f} s   ego {sc['v0']:4.1f} m/s   route: {'CHANGE LANE LEFT' if sc['cmd'] else 'keep lane'}"
                 f"   expert (sees everything): {why}{' + lane change' if meta['lane_change'] else ''}", (12, 46), 0.4,
            COL["dim"])
        # ---------------- left: BEV
        sub = img[big.y0:big.y0 + big.h, big.x0:big.x0 + big.w]
        sub[:] = 30
        Vb = View(0, 0, big.w, big.h, big.xr, big.yr)
        draw_road(sub, Vb, sc["d_int_raw"])
        sector(sub, Vb, "front", COL["front"], 0.18)
        for s in ("tele", "left", "right"):
            sector(sub, Vb, s, COL["look"], 0.14, on=look)
        A = sc["A"]
        vf = visible_mask(A, ["front"]) if len(A) else np.zeros(0, bool)
        va = visible_mask(A, config_sensors(7)) if len(A) else np.zeros(0, bool)
        for i, ag in enumerate(A):
            if vf[i]:
                draw_box(sub, Vb, ag, COL["front"], fill=True)
            elif va[i] and look:
                draw_box(sub, Vb, ag, COL["look"], fill=True)
            else:
                draw_box(sub, Vb, ag, (200, 200, 200), th=1)
        ego_box(sub, Vb)
        traj(sub, Vb, GT, COL["gt"], 1)
        put(img, "BEV 90 x 150 m: white outline = TRUE agent (unseen)", (12, 676), 0.36, COL["dim"])
        put(img, "orange = front camera sees   green = extra cameras add (when ON)", (12, 694), 0.36, COL["dim"])
        # ---------------- middle: plan panels
        for j, (S, plan, lab, active) in enumerate(((S0, plan0, "FRONT ONLY: 16 samples", not look),
                                                   (S7, plan7, "AFTER LOOK: front + tele + sides", look))):
            x0 = 386 + j * 262
            V = View(x0, 80, 252, 556, (-12, 12), (-3, 50))
            pan = img[80:636, x0:x0 + 252]
            pan[:] = 28
            Vp = View(0, 0, 252, 556, (-12, 12), (-3, 50))
            draw_road(pan, Vp, sc["d_int_raw"])
            for i in range(K):
                c = COL["a"] if i < K // 2 else COL["b"]
                if j == 1:
                    c = (60, 140, 60)
                traj(pan, Vp, S[0, i].numpy(), c, 1)
            traj(pan, Vp, GT, COL["gt"], 2, dots=True)
            traj(pan, Vp, plan[0].numpy(), COL["b"] if j == 0 else COL["look"], 3)
            ego_box(pan, Vp)
            border = COL["look"] if (active and j == 1) else (COL["b"] if active else COL["panel"])
            cv2.rectangle(img, (x0 - 1, 79), (x0 + 252, 636), border, 2 if active else 1)
            put(img, lab, (x0, 72), 0.4, COL["txt"] if active else COL["dim"])
            err = ef if j == 0 else e7
            put(img, f"plan error (ADE) {err:4.2f} m", (x0, 654), 0.4, COL["txt"])
            if j == 0:
                put(img, f"dispersion (half A) {float(d0[0]):4.2f} m", (x0, 672), 0.4, COL["a"])
            else:
                put(img, "EXECUTED" if look else "(not needed: cameras stay off)", (x0, 672), 0.4,
                    COL["look"] if look else COL["dim"])
        put(img, "cyan = half A (measures dispersion)  magenta = half B (thick = executed medoid)  white = expert's TRUE plan",
            (386, 694), 0.34, COL["dim"])
        # ---------------- right: telemetry
        x0 = 914
        st = "LOOK: cameras ON" if look else "front only: confident, act"
        cv2.rectangle(img, (x0, 60), (W - 10, 96), COL["look"] if look else (60, 60, 60), -1 if look else 1)
        put(img, st, (x0 + 10, 85), 0.6, (20, 20, 20) if look else COL["txt"], 2)
        pl = Plot(img, x0, 106, W - 10 - x0, 190, (0, a.seconds), (0, 3.0), "split-half dispersion (m), front only")
        tt, on = hist["t"], hist["on"]
        for i in range(len(tt)):
            if on[i]:
                pl.span(tt[i] - 0.05, tt[i] + 0.05, COL["look"])
        pl.grid((0, 1, 2, 3), range(0, int(a.seconds) + 1, 4))
        p, q = pl.P(0, tau), pl.P(a.seconds, tau)
        cv2.line(img, p, q, COL["tau"], 1, cv2.LINE_AA)
        put(img, f"threshold {tau:.2f} m (30 % on, val.)", (q[0] - 190, p[1] + 13), 0.32, COL["tau"])
        pl.line(tt, hist["disp"], COL["a"])
        p2 = Plot(img, x0, 306, W - 10 - x0, 170, (0, a.seconds), (0, 4.0), "plan error ADE (m)")
        p2.grid((0, 2, 4), range(0, int(a.seconds) + 1, 4))
        p2.line(tt, hist["ef"], COL["b"])
        p2.line(tt, hist["eg"], COL["look"])
        put(img, f"front only {np.mean(hist['ef']):.2f}", (x0 + 6, 492), 0.36, COL["b"])
        put(img, f"gated {np.mean(hist['eg']):.2f}  (on {100 * np.mean(on):.0f} % of frames)", (x0 + 130, 492), 0.36,
            COL["look"])
        V_ = Sm["vla"]
        yb = 520
        put(img, "held-out, 4,000 synthetic scenes (VLA-lite, 2 seeds)", (x0, yb), 0.37, COL["hd"])
        lines = [f"rho(dispersion, error) {V_['rho_disp']:+.2f}  (own entropy {V_['rho_own']:+.2f})",
                 "camera gain by dispersion quartile:",
                 "  " + " / ".join(f"{g:+.2f}" for g in V_["gain_by_quartile"]) + " m",
                 f"30 % on -> {100 * V_['gate_captured']:.0f} % of benefit (oracle {100 * V_['oracle_captured_30']:.0f} %)",
                 f"defer: closes {100 * V_['defer_gap_closed']:.0f} % of oracle gap",
                 f"3 s gap closed: tele {100 * V_['dose']['tele']:.0f} %, sides {100 * V_['dose']['sides']:.0f} %"]
        for i, s in enumerate(lines):
            put(img, s, (x0, yb + 20 + 18 * i), 0.36, COL["txt"])
        put(img, "SYNTHETIC world + 0.43 M-param planner: a toy of arXiv 2612.04672,", (x0, 676), 0.32, COL["dim"])
        put(img, "not the authors' model or data", (x0, 692), 0.32, COL["dim"])
        emit(img)
    emit(cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), 10)
    if writer is not None:
        writer.close()
    gif = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames[::2]]
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    still = int(np.argmax(hist["on"])) if any(hist["on"]) else 50
    cv2.imwrite(str(ROOT / "assets/still.png"), cv2.cvtColor(frames[15 + still + 5], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(ROOT / "assets/still_junction.png"), cv2.cvtColor(frames[15 + 55], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(ROOT / "assets/still_end.png"), cv2.cvtColor(frames[15 + 150], cv2.COLOR_RGB2BGR))
    info = dict(on_rate=float(np.mean(hist["on"])), ade_front=float(np.mean(hist["ef"])),
                ade_gated=float(np.mean(hist["eg"])),
                on_by_phase={ph: float(np.mean([o for tt_, o in zip(hist["t"], hist["on"]) if lo <= tt_ < hi]))
                             for ph, (lo, hi) in dict(lane_change=(0, 4), junction=(4, 10), far_stop=(11, 16)).items()})
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
