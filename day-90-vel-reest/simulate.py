"""Real-time synthetic "AI in action" clip (OpenCV): what velocity re-estimation does to a clean-trained forecaster.

Bird's-eye view of a held-out synthetic intersection, centred on the agent being predicted:
    green dots + green dashed   clean history / ground-truth future (revealed, never seen by the models)
    white dots                  what the tracker reports (jittered positions)
    arrows at "now"             clean velocity (green) vs velocity re-estimated from the jittered track (orange)
    red fan                     clean-trained MTR-lite, 6 modes (line width = mode probability)
    blue fan                    mix-trained MTR-lite (paper's mitigation: 50 % clean / 50 % corrupted histories)
    grey                        constant-velocity extrapolation of the tracker's state
Right: the target's speed and acceleration INPUT features over the 1.1 s history (clean vs re-estimated), the
held-out severity sweep with a marker at the current lambda, and the paired-intervention table.

Scenes (selection rules fixed before rendering):
    1  RANDOM held-out agent (rng 90): lambda sweeps 0 -> 1 with the SAME random numbers, so the jitter just grows
    2  SELECTED BY DATA: the hardest-braking vehicle at "now" (heading change < 5 deg over 0.5 s); lambda = 0.5 ("sensor-level"),
       cycling clean input -> offset only -> velocity re-estimated only -> full corruption
    3  six more RANDOM held-out agents at lambda = 1 (the paper's default severity)

    python simulate.py --out assets/vel_reest_simulation.gif --mp4 assets/vel_reest_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import ONLY_POS
from tracknoise.features import build_batch, sample_index
from tracknoise.noise import corrupt
from tracknoise.sim import DT, T_HIST
from train import ROOT, load, model_from_ckpt

W, H = 1280, 720
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), gt=(90, 225, 90), clean=(80, 80, 240),
           mix=(255, 170, 60), cv=(170, 170, 170), trk=(250, 250, 250), est=(40, 150, 255), lane=(70, 70, 70),
           ego=(230, 200, 60), veh=(120, 120, 120), ped=(200, 140, 200))


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class Plot:
    def __init__(self, img, x0, y0, w, h, xlim, ylim, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xlim, ylim
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
        put(img, title, (x0 + 6, y0 + 15), 0.38)
        self.gx, self.gy, self.gw, self.gh = x0 + 40, y0 + 22, w - 50, h - 38

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys, fmt="{:.0f}", xs=(), xfmt="{:.1f}"):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (50, 50, 50), 1)
            put(self.img, fmt.format(y), (self.x0 + 3, p[1] + 4), 0.3, COL["dim"])
        for x in xs:
            p = self.P(x, self.yl[0])
            put(self.img, xfmt.format(x), (p[0] - 10, self.gy + self.gh + 12), 0.3, COL["dim"])

    def line(self, x, y, col, th=1, marker=False):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)
        if marker:
            for p in pts:
                cv2.circle(self.img, p, 2, col, -1, cv2.LINE_AA)


class BEV:
    """World -> pixels, centred on (cx, cy), heading-up is NOT applied (north-up map), `span` metres wide."""

    def __init__(self, img, x0, y0, w, h, cx, cy, span=70.0):
        self.img, self.x0, self.y0, self.w, self.h = img, x0, y0, w, h
        self.c, self.k = np.array([cx, cy]), w / span

    def P(self, xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        u = self.x0 + self.w / 2 + (xy[:, 0] - self.c[0]) * self.k
        v = self.y0 + self.h / 2 - (xy[:, 1] - self.c[1]) * self.k
        return np.stack([u, v], 1).astype(np.int32)

    def poly(self, xy, col, th=1, closed=False):
        pts = self.P(xy)
        cv2.polylines(self.img, [pts.reshape(-1, 1, 2)], closed, col, th, cv2.LINE_AA)

    def box(self, x, y, h, L, Wd, col, fill=True):
        c, s = np.cos(h), np.sin(h)
        corners = np.array([[L / 2, Wd / 2], [L / 2, -Wd / 2], [-L / 2, -Wd / 2], [-L / 2, Wd / 2]])
        pts = self.P(corners @ np.array([[c, s], [-s, c]]) + [x, y])
        if fill:
            cv2.fillPoly(self.img, [pts], col, cv2.LINE_AA)
        cv2.polylines(self.img, [pts.reshape(-1, 1, 2)], True, (30, 30, 30), 1, cv2.LINE_AA)


def to_world(traj, frame):
    """(K, Tf, 2) target frame -> world, frame = (cx, cy, heading)."""
    c, s = np.cos(frame[2]), np.sin(frame[2])
    return np.stack([traj[..., 0] * c - traj[..., 1] * s, traj[..., 0] * s + traj[..., 1] * c], -1) + frame[:2]


@torch.no_grad()
def run_models(models, d1, past, a):
    b = build_batch(d1["trajs"], past, d1["types"], d1["poly"], d1["pmask"], np.array([0]), np.array([a]))
    out = {}
    for name, (m, ck) in models.items():
        traj, logit = m(b)
        out[name] = (to_world(traj[0].numpy(), b["frame"][0].numpy()), torch.softmax(logit[0], -1).numpy())
    v = b["agent"][0, a, -1, 21:23].numpy()                                     # tracker velocity (target frame)
    cvt = to_world((v[None, None] * (np.arange(1, 81) * DT)[None, :, None]), b["frame"][0].numpy())[0]
    gt = d1["trajs"][0, a, T_HIST:, :2]
    ade = {k: float(np.linalg.norm(t - gt[None], axis=-1).mean(-1).min()) for k, (t, _) in out.items()}
    return out, cvt, ade, b


def render(d1, past, a, preds, cvt, ade, b, S, header, sub, lam, cond_label):
    img = np.full((H, W, 3), 22, np.uint8)
    put(img, header, (12, 22), 0.52, COL["hd"])
    put(img, sub, (12, 42), 0.42, COL["dim"])
    tr = d1["trajs"][0]
    cur = tr[a, T_HIST - 1]
    sub = np.full((600, 720, 3), 22, np.uint8)                                  # BEV canvas (clips drawing)
    bev = BEV(sub, 0, 0, 720, 600, cur[0] + 8 * np.cos(cur[6]), cur[1] + 8 * np.sin(cur[6]), span=78)
    pl, pm = d1["poly"][0], d1["pmask"][0]
    for p, m in zip(pl, pm):
        if m.sum() > 1:
            bev.poly(p[m, :2], COL["lane"], 1)
    # other agents at "now" (as tracked)
    for i in range(tr.shape[0]):
        if d1["types"][0, i] < 0 or i == a:
            continue
        x = past[0, i, -1]
        col = COL["ego"] if i == 0 else COL["veh"] if d1["types"][0, i] == 0 else COL["ped"]
        bev.box(x[0], x[1], x[6], x[3], x[4], col)
    # predictions
    for name, colk in (("clean", "clean"), ("mix", "mix")):
        traj, sc = preds[name]
        for k in np.argsort(sc):
            bev.poly(traj[k], COL[colk], max(1, int(1 + 5 * sc[k])))
        kbest = int(np.argmax(sc))
        cv2.circle(sub, tuple(bev.P(traj[kbest, -1])[0]), 5, COL[colk], -1, cv2.LINE_AA)
    bev.poly(cvt, COL["cv"], 1)
    gt = tr[a, T_HIST:, :2]
    g = bev.P(gt)
    for i in range(0, len(g) - 1, 2):
        cv2.line(sub, tuple(g[i]), tuple(g[i + 1]), COL["gt"], 2, cv2.LINE_AA)
    # history: clean vs tracked
    for t in range(T_HIST):
        cv2.circle(sub, tuple(bev.P(tr[a, t, :2])[0]), 2, COL["gt"], -1, cv2.LINE_AA)
        if past[0, a, t, 9] > 0:
            cv2.circle(sub, tuple(bev.P(past[0, a, t, :2])[0]), 3, COL["trk"], 1, cv2.LINE_AA)
    x = past[0, a, -1]
    bev.box(x[0], x[1], x[6], x[3], x[4], (60, 200, 60), fill=True)
    p0 = bev.P(x[:2])[0]
    for v, col in ((tr[a, T_HIST - 1, 7:9], COL["gt"]), (past[0, a, -1, 7:9], COL["est"])):
        p1 = bev.P(x[:2] + v * 1.0)[0]
        cv2.arrowedLine(sub, tuple(p0), tuple(p1), col, 2, cv2.LINE_AA, tipLength=0.2)
    img[52:652, 12:732] = sub
    cv2.rectangle(img, (12, 52), (732, 652), (70, 70, 70), 1)
    lg = [("clean history / ground-truth future", COL["gt"]), ("tracker positions (input)", COL["trk"]),
          ("velocity: clean (green) vs re-estimated (orange), 1 s arrows", COL["est"]),
          (f"clean-trained MTR-lite   minADE {ade['clean']:.2f} m", COL["clean"]),
          (f"mix-trained MTR-lite     minADE {ade['mix']:.2f} m", COL["mix"]),
          ("constant velocity from the tracker's state", COL["cv"])]
    for q, (n, col) in enumerate(lg):
        put(img, n, (22, 70 + 16 * q), 0.38, col)
    put(img, cond_label, (22, 640), 0.5, COL["hd"], 1)
    put(img, f"lambda = {lam:.2f}", (600, 640), 0.55, COL["txt"], 2)
    # ---- telemetry: speed and acceleration input features of the target
    t = (np.arange(T_HIST) - (T_HIST - 1)) * DT
    sp_c = np.linalg.norm(tr[a, :T_HIST, 7:9], axis=-1)
    sp_n = np.linalg.norm(past[0, a, :, 7:9], axis=-1)
    top = max(4.0, np.ceil(max(sp_c.max(), sp_n.max()) + 1))
    ps = Plot(img, 742, 52, 526, 150, (-1.0, 0.0), (0, top), "target speed input |v| (m/s): clean vs re-estimated")
    ps.grid(np.linspace(0, top, 3), "{:.0f}", (-1.0, -0.5, 0.0))
    ps.line(t, sp_c, COL["gt"], 2, True)
    ps.line(t, sp_n, COL["est"], 2, True)
    acc = b["agent"][0, a, :, 23:25].numpy()
    acc_c = np.diff(tr[a, :T_HIST, 7:9], axis=0, prepend=tr[a, :1, 7:9]) / DT
    acc_c[0] = acc_c[1]
    pa = Plot(img, 742, 208, 526, 130, (-1.0, 0.0), (0, 30), "acceleration input |a| (m/s^2) = diff(v) / 0.1 s  (axis clipped at 30)")
    pa.grid((0, 10, 20, 30), "{:.0f}", (-1.0, -0.5, 0.0))
    pa.line(t, np.linalg.norm(acc_c, axis=-1), COL["gt"], 2, True)
    pa.line(t, np.linalg.norm(acc, axis=-1), COL["est"], 2, True)
    put(img, "theory at lambda 1: velocity error sd 0.95 m/s per axis, acceleration 14 m/s^2 (sigma 0.15 m, rho 0.8)",
        (748, 352), 0.32, COL["dim"])
    # ---- severity sweep from the held-out evaluation
    A = S["agg"]
    lv = [0.0, 0.25, 0.5, 1.0, 2.0]
    pv = Plot(img, 742, 362, 526, 160, (0, 2.0), (0, 0.6), "held-out mAP-lite vs lambda (3 seeds)")
    pv.grid((0, 0.2, 0.4, 0.6), "{:.1f}", (0, 0.5, 1.0, 1.5, 2.0))
    for var, col in (("clean", COL["clean"]), ("mix", COL["mix"]), ("novel", COL["cv"])):
        if var in A:
            pv.line(lv, [A[var][f"level_{x}"]["mAP"][0] for x in lv], col, 2, True)
    px = pv.P(min(lam, 2.0), 0)[0]
    cv2.line(img, (px, pv.gy), (px, pv.gy + pv.gh), COL["txt"], 1)
    put(img, "clean", (pv.gx + pv.gw - 150, pv.gy + 12), 0.34, COL["clean"])
    put(img, "mix", (pv.gx + pv.gw - 100, pv.gy + 12), 0.34, COL["mix"])
    put(img, "no-vel", (pv.gx + pv.gw - 62, pv.gy + 12), 0.34, COL["cv"])
    # ---- paired-intervention table
    y0 = 545
    put(img, "mAP change vs clean input, clean-trained (lambda 0.5)", (742, y0), 0.4, COL["hd"])
    base = A["clean"]["level_0.0"]["mAP"][0]
    rows = [("positions jittered, velocity clean", A["clean"]["offset_0.5"]["mAP"][0] / base - 1, "-4.0%"),
            ("positions clean, velocity re-estimated", A["clean"]["velonly_0.5"]["mAP"][0] / base - 1, "-28.1%"),
            ("full corruption model", A["clean"]["level_0.5"]["mAP"][0] / base - 1, "-36.6%")]
    put(img, "intervention                              toy      paper (WOMD)", (742, y0 + 18), 0.34, COL["dim"])
    for j, (n, v, p) in enumerate(rows):
        put(img, f"{n:<40s}", (742, y0 + 38 + 18 * j), 0.36)
        put(img, f"{100 * v:+.1f}%", (1030, y0 + 38 + 18 * j), 0.36, COL["clean"])
        put(img, p, (1110, y0 + 38 + 18 * j), 0.36, COL["dim"])
    put(img, f"mix-trained at lambda 1: mAP {A['mix']['level_1.0']['mAP'][0]:.3f} vs clean-trained "
             f"{A['clean']['level_1.0']['mAP'][0]:.3f} (paper 0.163 vs 0.087)", (742, y0 + 104), 0.34, COL["mix"])
    put(img, "SYNTHETIC intersections and tracker noise; my toy re-implementation of arXiv 2612.02303 "
             "(paper: MTR on Waymo Open Motion) - not the authors' model or data", (12, 708), 0.36, COL["dim"])
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/vel_reest_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    d = load("test")
    models = {"clean": model_from_ckpt(ROOT / "results/ckpt/clean_s0.pt"),
              "mix": model_from_ckpt(ROOT / "results/ckpt/mix_s0.pt")}
    s_idx, a_idx = sample_index(d["target"])
    rng = np.random.default_rng(90)
    picks = rng.choice(len(s_idx), 7, replace=False)
    # scene 2 rule: the hardest-braking vehicle at "now" among those not turning (data, not results)
    tr = d["trajs"]
    v_now = tr[s_idx, a_idx, T_HIST - 1, 7:9]
    dv = v_now - tr[s_idx, a_idx, T_HIST - 2, 7:9]
    brake = -(dv * v_now).sum(-1) / (np.linalg.norm(v_now, axis=-1) + 1e-3) / DT       # longitudinal deceleration
    dh = np.abs((tr[s_idx, a_idx, T_HIST - 1, 6] - tr[s_idx, a_idx, T_HIST - 6, 6] + np.pi) % (2 * np.pi) - np.pi)
    brake[(d["types"][s_idx, a_idx] != 0) | (dh > np.deg2rad(5))] = -1e9    # vehicles going straight (no turn)
    brake[picks] = -1e9
    p2 = int(np.argmax(brake))
    frames, info = [], []
    writer = imageio.get_writer(ROOT / a.mp4, fps=10, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None

    def emit(f, n=1):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            frames.append(rgb)
            if a.show:
                cv2.imshow("velocity re-estimation", f)
                cv2.waitKey(30)

    def one(sample, cfg, feat_seed, header, sub, lam, cond):
        s, ag = int(s_idx[sample]), int(a_idx[sample])
        d1 = {k: v[s:s + 1] for k, v in d.items()}
        prot = np.zeros(d1["types"].shape, bool)
        prot[0, ag] = True
        past = corrupt(d1["trajs"][:, :, :T_HIST], d1["types"], cfg, np.random.default_rng(feat_seed), protect=prot)
        preds, cvt, ade, b = run_models(models, d1, past, ag)
        return render(d1, past, ag, preds, cvt, ade, b, S, header, sub, lam, cond), ade

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 90 - Velocity re-estimation amplifies motion-forecasting errors under tracking noise", (90, 250),
        0.8, COL["txt"], 2)
    put(title, "0.15 m of position jitter -> ~1 m/s of velocity error -> a clean-trained forecaster falls apart", (150, 300),
        0.62, COL["est"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.02303 (MTR on Waymo Open Motion in the paper)",
        (170, 350), 0.58, COL["dim"])
    emit(title, 15)
    # scene 1: lambda sweep
    sweep = list(np.linspace(0, 1, 41)) + [1.0] * 10
    for lam in sweep:
        f, ade = one(picks[0], dict(LEVEL=float(lam)), 11, "scene 1: RANDOM held-out agent, severity sweep",
                     "same random numbers at every lambda: the jitter only grows", lam, "full corruption model")
        emit(f)
    info.append(dict(scene=1, sample=int(picks[0]), ade_lambda1=ade))
    # scene 2: interventions at lambda 0.5
    conds = [("clean input", dict(LEVEL=0.0)),
             ("offset only: positions jittered, velocity clean", dict(ONLY_POS, LEVEL=0.5, VEL_FROM_POS=False)),
             ("velocity only: positions clean, velocity re-estimated", dict(ONLY_POS, LEVEL=0.5, POS_FOR_VEL_ONLY=True)),
             ("full corruption model", dict(LEVEL=0.5))]
    sc2 = []
    for name, cfg in conds:
        f, ade = one(p2, cfg, 12, "scene 2: SELECTED by data - hardest-braking vehicle at 'now' (not turning)",
                     "lambda 0.5: which part of the noise does the damage?", cfg["LEVEL"], name)
        emit(f, 20)
        sc2.append(dict(cond=name, ade=ade))
    info.append(dict(scene=2, sample=p2, conds=sc2))
    # scene 3: carousel at lambda 1
    sc3 = []
    for j, smp in enumerate(picks[1:]):
        f, ade = one(smp, dict(LEVEL=1.0), 13 + j, f"scene 3: RANDOM held-out agent {j + 1}/6 at lambda 1 (paper default)",
                     "full corruption model", 1.0, "full corruption model")
        emit(f, 14)
        sc3.append(dict(sample=int(smp), ade=ade))
    info.append(dict(scene=3, agents=sc3))
    if writer is not None:
        writer.close()
    gif = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames[::2]]
    imageio.mimsave(ROOT / a.out, gif, duration=0.2, loop=0)
    cv2.imwrite(str(ROOT / "assets/still.png"), cv2.cvtColor(frames[15 + 45], cv2.COLOR_RGB2BGR))
    json.dump(info, open(ROOT / "results/clips.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info))


if __name__ == "__main__":
    main()
