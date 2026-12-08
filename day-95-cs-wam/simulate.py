"""Real-time synthetic "AI in action" clip (OpenCV): conformal safety shield on a latent world-action model.

Two copies of the SAME scripted out-of-distribution scene (same traffic, same sensor-noise draws) are driven by the
same comfort-limited ACC and the same world-action model. Only the safety layer differs:
    top     shield + STATIC conformal bound (calibrated once on in-distribution data)
    bottom  CS-WAM-style shield + ONLINE ADAPTIVE conformal bound (ACI), state carried over from 10 earlier OOD
            episodes driven off-screen
The scene (fixed before rendering): a car in the adjacent lane cuts in ~11 m ahead and brakes, then the lead car
brakes at -8 m/s^2; sensors are 2.5x noisier than in training with a radar range-rate bias.

    each strip  bird's-eye road (true cars grey, noisy detections orange outlines) + space-time inset:
                x = distance ahead (m), y = time ahead (0 ... 2 s): world-model prediction of the obstacle's rear
                bumper (magenta), conformal keep-out bound (orange / cyan), TRUE future obstacle (white rings),
                shielded ego plan (green) and nominal ACC plan (grey dashed)
    right       live telemetry: q_t, ACI alpha_t, accelerations, gaps

    python simulate.py --out assets/cswam_simulation.gif --mp4 assets/cswam_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from cswam.models import ACI, StaticCP, ego_disp, kkt_shield
from cswam.world import CAR_L, DT, H_PRED, World
from evaluate import ALPHA, D_MIN, GAMMA, nominal_acc
from cswam.models import scores
from train import ROOT, load_model

W, H, FPS = 1280, 720, 10
T_CLIP = 110
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), road=(52, 52, 52), lane=(130, 130, 130),
           pred=(230, 90, 255), static=(0, 165, 255), aci=(255, 220, 0), gt=(255, 255, 255), ego=(255, 255, 255),
           shield=(90, 230, 90), red=(60, 60, 255), panel=(70, 70, 70))
TAU = DT * np.arange(1, H_PRED + 1)


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


SCRIPT = dict(ev=22.0, cx=np.array([[42.0, 16.0]]), cv=np.array([[19.0, 19.0]]), cy=np.array([[0.0, 3.5]]),
              cut=True, cut_gap=11.0, cut_vy=2.0, cut_brake=4.0, noise=2.5, dv_bias=0.8)


def lead_profile(T):
    acc = np.zeros((1, T))
    acc[0, 10:30] = -1.0
    acc[0, 62:90] = -8.0
    return acc


@torch.no_grad()
def drive(w, net, sigma, cp, T, rec=None):
    """One car (w.N == 1) for T steps with the KKT shield and conformal predictor cp (updated online)."""
    buf_o, buf_a, buf_g, buf_q = [], [], [], []
    for t in range(T):
        obs = w.obs_hist()
        v = w.ev.copy()
        a_nom, _ = nominal_acc(obs, v)
        g_hat = net(torch.from_numpy(obs), torch.full((1, H_PRED), float(a_nom[0]))).numpy()
        q = cp.quantile()
        g_lo = g_hat - q * sigma[None]
        room = g_lo + ego_disp(v[:, None], a_nom[:, None], TAU[None]) - D_MIN
        a, bind = kkt_shield(a_nom, v, room)
        if rec is not None:
            o = obs[0, -1]
            rec.append(dict(t=t, ex=float(w.ex[0]), ev=float(v[0]), cx=w.cx[0].tolist(), cy=w.cy[0].tolist(),
                            ox=[float(o[2] * 50), float(o[4] * 50)], oy=[0.0, float(o[6] * 3.5)],
                            a_nom=float(a_nom[0]), a=float(a[0]), q=float(q),
                            alpha_t=float(getattr(cp, "a_t", ALPHA)), g_hat=g_hat[0].tolist(),
                            g_lo=g_lo[0].tolist(), nom_disp=ego_disp(v[0], a_nom[0], TAU).tolist(),
                            sh_disp=ego_disp(v[0], a[0], TAU).tolist(), gap=float(w.in_lane_gap()[0]),
                            collided=bool(w.collided[0])))
        buf_o.append(obs); buf_a.append(a); buf_q.append(q)
        w.step(a)
        buf_g.append(w.in_lane_gap())
        j = t - H_PRED + 1
        if j >= 0 and isinstance(cp, ACI) and not w.collided[0]:
            s = scores(net(torch.from_numpy(buf_o[j]), torch.from_numpy(np.stack(buf_a[j:j + H_PRED], 1)
                                                                        .astype(np.float32))).numpy(),
                       np.stack(buf_g[j:j + H_PRED], 1), sigma)
            cp.update(float(s[0]), buf_q[j])


def strip(img, y0, R, t, label, col, sigma):
    """Bird's-eye strip (left) + space-time inset (right) for one controller at step t."""
    r = R[t]
    hS = 250
    put(img, label, (12, y0 + 16), 0.52, col, 2)
    # ---- bird's-eye road: ego at x = 30 px, 7 px/m, 80 m ahead
    x0, s = 30, 7.0
    by = y0 + 30
    cv2.rectangle(img, (10, by), (575, by + 120), COL["road"], -1)
    lane_y = lambda yl: int(by + 90 - yl * 17)
    for yl in (-1.75, 1.75, 5.25):
        for xx in range(10, 575, 24):
            cv2.line(img, (xx, lane_y(yl)), (xx + 12, lane_y(yl)), COL["lane"], 1)
    P = lambda dx: int(x0 + dx * s)

    def car(dx, yl, c, fill=True, th=1):
        p, q = (P(dx), lane_y(yl) - 15), (P(dx + CAR_L), lane_y(yl) + 15)
        if fill:
            cv2.rectangle(img, p, q, c, -1)
        cv2.rectangle(img, p, q, (255, 255, 255) if fill else c, th)
    # keep-out zone: from the conformal bound on the obstacle's rear at t+0.1 s to the right edge
    bound0 = r["g_lo"][0] + r["nom_disp"][0]
    if bound0 < 80:
        ov = img.copy()
        cv2.rectangle(ov, (P(max(bound0, -2)), lane_y(0) - 22), (575, lane_y(0) + 22), col, -1)
        cv2.addWeighted(ov, 0.18, img, 0.82, 0, img)
        cv2.line(img, (P(max(bound0, -2)), lane_y(0) - 24), (P(max(bound0, -2)), lane_y(0) + 24), col, 2)
    for i in range(2):
        dx = r["cx"][i] - r["ex"] - CAR_L
        if -10 < dx < 75:
            car(dx + CAR_L, r["cy"][i], (110, 110, 110))
        if -10 < r["ox"][i] < 75:
            car(r["ox"][i] + CAR_L, r["oy"][i], COL["static"], fill=False, th=1)
    car(0, 0, COL["red"] if r["collided"] else COL["ego"])
    put(img, f"ego {r['ev']:4.1f} m/s   gap {max(r['gap'], 0):5.1f} m   a_nom {r['a_nom']:+.1f}  ->  a {r['a']:+.1f} m/s2",
        (16, by + 140), 0.42, COL["txt"])
    if r["collided"]:
        put(img, "COLLISION", (430, by + 140), 0.6, COL["red"], 2)
    # ---- space-time inset
    ix, iy, iw, ih = 615, y0 + 22, 240, 200
    cv2.rectangle(img, (ix, iy), (ix + iw, iy + ih), COL["panel"], 1)
    put(img, "distance ahead (m) vs time ahead (s)", (ix + 4, iy - 4), 0.34, COL["dim"])
    dmax = 60.0
    PX = lambda d: int(ix + np.clip(d, -2, dmax) / dmax * iw)
    PY = lambda k: int(iy + ih - (k + 1) / H_PRED * (ih - 8))
    for d in (0, 20, 40, 60):
        cv2.line(img, (PX(d), iy), (PX(d), iy + ih), (45, 45, 45), 1)
        put(img, str(d), (PX(d) - 6, iy + ih + 13), 0.3, COL["dim"])
    for k in (0, 9, 19):
        put(img, f"{(k + 1) * DT:.1f}", (ix - 26, PY(k) + 4), 0.3, COL["dim"])

    def poly(vals, c, th=2, dashed=False):
        pts = [(PX(vv), PY(k)) for k, vv in enumerate(vals)]
        for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
            if not dashed or i % 2 == 0:
                cv2.line(img, p, q, c, th, cv2.LINE_AA)
    pred = np.array(r["g_hat"]) + np.array(r["nom_disp"])
    bound = np.array(r["g_lo"]) + np.array(r["nom_disp"])
    ov = img.copy()
    pts = np.array([(PX(b), PY(k)) for k, b in enumerate(bound)] + [(ix + iw, PY(H_PRED - 1)), (ix + iw, PY(0))],
                   np.int32)
    cv2.fillPoly(ov, [pts], col)
    cv2.addWeighted(ov, 0.2, img, 0.8, 0, img)
    poly(bound, col, 2)
    poly(pred, COL["pred"], 2)
    poly(np.array(r["nom_disp"]) + D_MIN, (140, 140, 140), 1, dashed=True)
    poly(np.array(r["sh_disp"]) + D_MIN, COL["shield"], 2)
    for k in range(1, H_PRED, 3):                                                   # ground truth (hindsight)
        if t + k < len(R):
            tr = R[t + k]["ex"] + R[t + k]["gap"] - r["ex"]
            if tr < 79:
                cv2.circle(img, (PX(tr), PY(k - 1)), 4, COL["gt"], 1, cv2.LINE_AA)
    put(img, f"q = {r['q']:.2f}  (bound = prediction - q * sigma_k)", (ix, iy + ih + 28), 0.36, col)


class Plot:
    def __init__(self, img, x0, y0, w, h, xl, yl, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xl, yl
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], 1)
        put(img, title, (x0 + 6, y0 + 14), 0.36)
        self.gx, self.gy, self.gw, self.gh = x0 + 32, y0 + 22, w - 42, h - 36

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (48, 48, 48), 1)
            put(self.img, f"{y:g}", (self.x0 + 4, p[1] + 4), 0.3, COL["dim"])

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/cswam_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scripted", action="store_true", help="render the hand-scripted scene instead")
    a = ap.parse_args()
    torch.set_num_threads(1)
    net, sigma, cal = load_model(a.seed)
    # warm the ACI state on 10 random OOD episodes (off-screen), as a car that has been driving in this regime
    aci = ACI(cal, ALPHA, GAMMA)
    for e in range(10):
        drive(World(1, 140, True, np.random.default_rng(500 + e)), net, sigma, aci, 120)
    warm_alpha = aci.a_t
    import copy

    def play(seed, script=None):
        out = {}
        for name, cp in (("static", StaticCP(cal, ALPHA)), ("aci", copy.deepcopy(aci))):
            sc = dict(script, lead_acc=lead_profile(T_CLIP + 30)) if script else None
            w = World(1, T_CLIP + 30, True, np.random.default_rng(seed), script=sc)
            rec = []
            la = w.lead_acc[0, :T_CLIP]
            hb = np.nonzero(la < -5.5)[0]
            parts = []
            if w.cut[0]:
                parts.append(f"cut-in at ~{w.cut_gap[0]:.0f} m (then brakes {w.cut_brake[0]:.1f} m/s2)")
            if len(hb):
                parts.append(f"lead brakes {la[hb[0]]:.1f} m/s2 at {hb[0] * DT:.1f} s")
            parts.append(f"sensor noise x{w.noise[0]:.1f}, radar bias {w.dv_bias[0]:+.1f} m/s")
            drive(w, net, sigma, cp, T_CLIP + H_PRED, rec)
            out[name] = rec
        out["desc"] = ", ".join(parts)
        return out

    if a.scripted:
        scene_seed, tried = 95, 1
        runs = play(95, SCRIPT)
    else:
        # pre-declared rule: the FIRST random OOD scene (seeds 9500, 9501, ...) in which the static-bound shield
        # collides within the clip. This is a failure case picked on purpose; the tables are the evidence.
        for tried, scene_seed in enumerate(range(9500, 9800), 1):
            runs = play(scene_seed)
            if any(r["collided"] for r in runs["static"][:T_CLIP]):
                break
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
                cv2.imshow("CS-WAM", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 95 - CS-WAM: a conformal safety shield on a latent world-action model", (150, 250), 0.8, COL["txt"], 2)
    put(title, "world model predicts the gap 2 s ahead -> conformal bound (static vs ONLINE ADAPTIVE) -> closed-form brake shield",
        (95, 300), 0.52, COL["hd"])
    put(title, f"same OOD scene twice ({'hand-scripted' if a.scripted else 'random scene ' + str(scene_seed)}): "
        + runs["desc"], (60, 340), 0.46, COL["dim"])
    if not a.scripted:
        put(title, f"picked as the FIRST of {tried} random OOD scenes where the static-bound shield crashes "
            "(a chosen failure case; the tables are the evidence)", (110, 420), 0.46, COL["static"])
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.07204, not the authors' model or data", (230, 380),
        0.5, COL["dim"])
    emit(title, 15)
    tt = np.arange(T_CLIP) * DT
    for t in range(T_CLIP):
        img = np.full((H, W, 3), 22, np.uint8)
        put(img, "Day 95 - CS-WAM (toy): conformal safety-shielded latent world-action model", (12, 24), 0.56, COL["hd"])
        put(img, f"t = {t * DT:4.1f} s   OOD scene: {runs['desc']}", (12, 44), 0.4, COL["dim"])
        strip(img, 52, runs["static"], t, "STATIC conformal bound (calibrated once, in-distribution)", COL["static"], sigma)
        strip(img, 52 + 330, runs["aci"], t, "ONLINE ADAPTIVE conformal bound (ACI) = CS-WAM-style", COL["aci"], sigma)
        x0 = 880
        rs, ra = runs["static"][: t + 1], runs["aci"][: t + 1]
        p1 = Plot(img, x0, 60, W - 10 - x0, 140, (0, T_CLIP * DT), (0, 40), "conformal multiplier q_t")
        p1.grid((0, 10, 20, 30, 40))
        p1.line(tt[: t + 1], [r["q"] for r in rs], COL["static"])
        p1.line(tt[: t + 1], [r["q"] for r in ra], COL["aci"])
        put(img, f"ACI alpha_t {ra[-1]['alpha_t']:+.3f} (target 0.10; warm start {warm_alpha:+.3f})", (x0 + 6, 214), 0.34,
            COL["aci"])
        p2 = Plot(img, x0, 222, W - 10 - x0, 150, (0, T_CLIP * DT), (-9, 2), "acceleration (m/s2): nominal ACC vs shield")
        p2.grid((-8, -4, 0))
        p2.line(tt[: t + 1], [r["a_nom"] for r in ra], (140, 140, 140), 1)
        p2.line(tt[: t + 1], [r["a"] for r in rs], COL["static"])
        p2.line(tt[: t + 1], [r["a"] for r in ra], COL["aci"])
        p3 = Plot(img, x0, 382, W - 10 - x0, 150, (0, T_CLIP * DT), (0, 40), "true in-lane gap (m)")
        p3.grid((0, 10, 20, 30, 40))
        p3.line(tt[: t + 1], [max(r["gap"], 0) for r in rs], COL["static"])
        p3.line(tt[: t + 1], [max(r["gap"], 0) for r in ra], COL["aci"])
        yb = 552
        if S:
            o, c = S["open"], S["closed"]
            put(img, "held-out (3 model seeds; synthetic):", (x0, yb), 0.37, COL["hd"])
            L = [f"OOD coverage: static {100 * o['ood_static']['coverage']:.1f} %  ACI {100 * o['ood_aci']['coverage']:.1f} %",
                 f"OOD collisions: ACC {100 * c['ood_nominal']['collision']:.1f} %  static {100 * c['ood_shield_static']['collision']:.1f} %"
                 f"  ACI {100 * c['ood_cs_wam']['collision']:.1f} %",
                 f"OOD violations: ACC {100 * c['ood_nominal']['violation']:.0f} % -> ACI {100 * c['ood_cs_wam']['violation']:.0f} %",
                 f"KKT shield P99 {S['latency']['kkt']['shield_p99_ms'] * 1000:.0f} us vs CBF-QP "
                 f"{S['latency']['cbf']['shield_p99_ms'] * 1000:.0f} us"]
            for i, sx in enumerate(L):
                put(img, sx, (x0, yb + 20 + 18 * i), 0.35)
        put(img, "SYNTHETIC world + 59 k-param world model:", (x0, 676), 0.32, COL["dim"])
        put(img, "a toy of arXiv 2612.07204, not the authors' model or data", (x0, 692), 0.32, COL["dim"])
        put(img, "grey = true car   orange outline = noisy detection   white rings = TRUE future obstacle   magenta = prediction"
                 "   green = shielded ego plan   grey dashed = nominal ACC plan", (12, 712), 0.33, COL["dim"])
        emit(img)
    emit(cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), 12)
    if writer is not None:
        writer.close()
    gif = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames[::2]]
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    for nm, k in (("still_cutin", 15 + 30), ("still_brake", 15 + 72), ("still_end", len(frames) - 1)):
        cv2.imwrite(str(ROOT / f"assets/{nm}.png"), cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR))
    info = {n: dict(collided=any(r["collided"] for r in R[:T_CLIP]), min_gap=float(min(r["gap"] for r in R[:T_CLIP])),
                    q_mean=float(np.mean([r["q"] for r in R[:T_CLIP]])),
                    min_a=float(min(r["a"] for r in R[:T_CLIP]))) for n, R in runs.items() if n != "desc"}
    info.update(warm_alpha=warm_alpha, scene_seed=scene_seed, scenes_tried=tried, scripted=a.scripted)
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
