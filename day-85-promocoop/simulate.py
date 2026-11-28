"""Real-time synthetic "AI in action" clip: multi-modal trajectory prediction at a signalised intersection.

Two predictors run live on every vehicle, every 0.2 s:
  BASELINE (red)  : DeepMTP, a neural multi-modal regressor (6 trajectories, winner-takes-all training)
  ProMo-CoOp (blue): GMM behaviour modes -> one convex-QP trajectory per mode -> the red-light STL rule added to
                     the QP when the CFM says it will probably hold (P(phi) >= 0.5)
Ground truth (green) = where each car really drives over the next 3 s.

Layout 1280 x 720 (BGR), one frame = 0.2 s, played at 5 fps (real time):
  left        bird's-eye intersection: signals, stop lines, red "no-go" zones on red arms, tracker boxes with IDs,
              1 s history trails, true futures, both models' trajectories (line width = mode probability)
  top right   FOCUS vehicle in its own frame: noisy history dots (input), truth, the 6 baseline modes, ProMo's
              modes, the 64 CFM samples and the stop-line constraint
  top right   STL gate: P(stop-line rule holds) per car on a red arm, whether the QP enforced it, what the car did
  bottom      live top-1 ADE of the cars in view (both models), and the held-out table

    python simulate.py --out assets/promocoop_simulation.gif --mp4 assets/promocoop_simulation.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import load_gmm, load_net
from pc.model import H_DIM, ProMoCoOp, stl_robustness
from pc.sim import BOX, DT, LANES, STOP_Y, T_FUT, T_HIST, features, light, rot, simulate, stop_constraint

ROOT = Path(__file__).resolve().parent
COL = dict(base=(80, 80, 240), pm=(255, 170, 40), gt=(90, 230, 90), txt=(235, 235, 235), dim=(150, 150, 150),
           box=(60, 220, 255), warn=(40, 160, 255))


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


# --------------------------------------------------------------------------------------------- world
class World:
    """Replays a simulated hour: per 0.2 s frame, every vehicle with >= 2 s of history and 3 s of future."""

    def __init__(self, seed, duration):
        self.veh, self.offset = simulate(seed, duration=duration)
        rng = np.random.default_rng(seed + 1)
        self.tracks = {}
        for v in self.veh:
            r = np.array(v.rec)
            noisy = r[:, 1:3] + rng.normal(0, 0.08, (len(r), 2))
            self.tracks[v.id] = dict(v=v, t=np.round(r[:, 0] / DT).astype(int), rec=r, noisy=noisy)

    def at(self, k):
        """Frame k -> list of dicts (vehicle id, approach, runner flag, canonical hist/fut, cond, world points)."""
        out = []
        for vid, tr in self.tracks.items():
            i = k - tr["t"][0]
            if i < T_HIST - 1 or i + T_FUT >= len(tr["t"]):
                continue
            r, v = tr["rec"], tr["v"]
            if r[i, 2] > 30 or abs(r[i, 1]) > 30:
                continue
            out.append(dict(id=vid, a=v.a, runner=v.runner, beh=v.beh, hist=tr["noisy"][i - T_HIST + 1:i + 1],
                            fut=r[i + 1:i + 1 + T_FUT, 1:3], cond=r[i, 5:9], head=r[i, 3], pos=r[i, 1:3]))
        return out


class Models:
    def __init__(self, sel, seed=0):
        self.mtp, self.mu, self.sd = load_net("mtp", seed)
        K, lam = sel["full"]["K"], sel["full"]["lam"]
        self.pm = ProMoCoOp(load_gmm(K, seed), lam=lam, cfm=load_net("cfm", seed)[0], tau=0.5)
        self.gen = torch.Generator().manual_seed(85)

    @torch.no_grad()
    def __call__(self, cars):
        hist = np.stack([c["hist"] for c in cars]).astype(np.float32)
        cond = np.stack([c["cond"] for c in cars]).astype(np.float32)
        h = torch.from_numpy(features(hist, cond))
        hs = (h - self.mu[:H_DIM]) / self.sd[:H_DIM]
        tr, lg = self.mtp(hs)
        tr = (tr * self.sd[H_DIM:] + self.mu[H_DIM:]).view(len(h), 6, T_FUT, 2)
        p = lg.softmax(-1)
        p, idx = p.sort(-1, descending=True)
        tr = torch.gather(tr, 1, idx[:, :, None, None].expand(-1, -1, T_FUT, 2))
        act, u = stop_constraint(hist, cond)
        u = torch.from_numpy(u)
        hrel = torch.from_numpy(hist - hist[:, -1:])
        ptr, pp, psat, enf = self.pm(h, hrel, u, gate="cfm", gen=self.gen)
        # CFM samples for the focus panel (the same network that produced P(phi))
        smp = self.pm.cfm.sample((h - self.pm.gmm.mu[:H_DIM]) / self.pm.gmm.sd[:H_DIM], 64, gen=self.gen)
        smp = (smp * self.pm.gmm.sd[H_DIM:] + self.pm.gmm.mu[H_DIM:]).view(len(h), 64, T_FUT, 2)
        x0 = hist[:, -1]
        res = []
        for j, c in enumerate(cars):
            f = c["fut"] - x0[j]
            e_b = np.linalg.norm(tr[j].numpy() - f[None], axis=-1).mean(-1)
            e_p = np.linalg.norm(ptr[j].numpy() - f[None], axis=-1).mean(-1)
            truth_viol = bool(act[j] and float(stl_robustness(torch.from_numpy(f[None]), u[j:j + 1])[0]) < 0)
            res.append(dict(base=tr[j].numpy() + x0[j], base_p=p[j].numpy(), pm=ptr[j].numpy() + x0[j],
                            pm_p=pp[j].numpy(), ade_b=float(e_b[0]), ade_p=float(e_p[0]), min_b=float(e_b.min()),
                            min_p=float(e_p.min()), act=bool(act[j]), psat=float(psat[j]) if psat is not None else 1.0,
                            enf=bool(enf[j]), smp=smp[j].numpy() + x0[j], truth_viol=truth_viol, u=u[j].numpy()))
        return res


# --------------------------------------------------------------------------------------------- drawing
S_W, C_W = 5.1, np.array([290, 320])          # world panel: px per metre, centre pixel (within the panel)


def wpx(p, a):
    q = rot(a) @ np.asarray(p, float).T
    q = np.atleast_2d(q.T)
    return np.stack([C_W[0] + q[:, 0] * S_W, C_W[1] - q[:, 1] * S_W], 1).astype(np.int32)


def draw_world(cars, R, t, offset):
    img = np.full((560, 560, 3), 30, np.uint8)
    road = (58, 58, 62)
    w = int(9 * S_W)
    cv2.rectangle(img, (int(C_W[0] - w), 0), (int(C_W[0] + w), 560), road, -1)
    cv2.rectangle(img, (0, int(C_W[1] - w)), (560, int(C_W[1] + w)), road, -1)
    for a in range(4):                           # centre lines, lane dividers, stop lines, red zones, signals
        cv2.line(img, *[tuple(p) for p in wpx([[0, -90], [0, -BOX]], a)], (0, 200, 230), 1)
        cv2.line(img, *[tuple(p) for p in wpx([[3.5, -90], [3.5, -BOX]], a)], (150, 150, 150), 1, cv2.LINE_AA)
        red, ttc = light(a, t, offset)
        cv2.line(img, *[tuple(p) for p in wpx([[0, STOP_Y], [7, STOP_Y]], a)], (240, 240, 240), 2)
        if red:
            ov = img.copy()
            cv2.fillPoly(ov, [wpx([[0, STOP_Y], [7, STOP_Y], [7, STOP_Y + 4], [0, STOP_Y + 4]], a)], (40, 40, 200))
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        sp = wpx([[9.5, STOP_Y - 1]], a)[0]
        cv2.circle(img, tuple(sp), 6, (40, 40, 230) if red else (60, 220, 60), -1, cv2.LINE_AA)
        put(img, f"{ttc:.0f}", (sp[0] - 5, sp[1] + 20), 0.36, COL["dim"])
    for c, r in zip(cars, R):
        a = c["a"]
        for traj, prob, col in ((r["base"], r["base_p"], COL["base"]), (r["pm"], r["pm_p"], COL["pm"])):
            for k in range(len(traj)):
                if prob[k] < 0.04:
                    continue
                pts = wpx(np.vstack([c["hist"][-1], traj[k]]), a)
                cv2.polylines(img, [pts], False, col, 1 + int(prob[k] * 4), cv2.LINE_AA)
        pts = wpx(np.vstack([c["pos"], c["fut"]]), a)
        cv2.polylines(img, [pts], False, COL["gt"], 2, cv2.LINE_AA)
        cv2.polylines(img, [wpx(c["hist"], a)], False, (255, 255, 255), 1, cv2.LINE_AA)
        hd = c["head"]
        R2 = np.array([[np.cos(hd), -np.sin(hd)], [np.sin(hd), np.cos(hd)]])
        corners = (R2 @ np.array([[0.4, -1.0], [0.4, 1.0], [-4.2, 1.0], [-4.2, -1.0]]).T).T + c["pos"]
        col = COL["warn"] if (r["act"] and not r["enf"]) else COL["box"]
        cv2.polylines(img, [wpx(corners, a)], True, col, 1, cv2.LINE_AA)
        q = wpx([c["pos"]], a)[0]
        put(img, f"#{c['id']}", (q[0] + 6, q[1] - 6), 0.32, col)
    return img


def draw_focus(c, r, red):
    """Focus car in its own (canonical, south-approach) frame."""
    W_, H_ = 330, 360
    img = np.full((H_, W_, 3), 26, np.uint8)
    y0 = c["hist"][-1, 1]
    s = 8.0

    def P(p):
        p = np.atleast_2d(p)
        return np.stack([W_ / 2 + (p[:, 0] - 3.5) * s, H_ - 30 - (p[:, 1] - (y0 - 5)) * s], 1).astype(np.int32)
    for xl in (0.0, 3.5, 7.0):
        cv2.line(img, tuple(P([xl, y0 - 20])[0]), tuple(P([xl, min(y0 + 60, STOP_Y)])[0]), (90, 90, 90), 1)
    ys = P([0, STOP_Y])[0][1]
    if 0 <= ys < H_:
        cv2.line(img, (0, ys), (W_, ys), (240, 240, 240), 1)
        if red:
            ov = img.copy()
            cv2.rectangle(ov, (0, 0), (W_, ys), (40, 40, 200), -1)
            img = cv2.addWeighted(ov, 0.16, img, 0.84, 0)
            put(img, "STL: G[0,T_green] y <= stop line", (6, ys + 36 if ys < 80 else ys - 6), 0.38, (150, 150, 255))
    for q in r["smp"].reshape(-1, 2)[::3]:
        cv2.circle(img, tuple(P(q)[0]), 1, (150, 120, 80), -1)
    for k in range(6):
        cv2.polylines(img, [P(np.vstack([c["hist"][-1], r["base"][k]]))], False, COL["base"], 1 + int(r["base_p"][k] * 4),
                      cv2.LINE_AA)
    for k in range(len(r["pm"])):
        cv2.polylines(img, [P(np.vstack([c["hist"][-1], r["pm"][k]]))], False, COL["pm"], 1 + int(r["pm_p"][k] * 4),
                      cv2.LINE_AA)
    cv2.polylines(img, [P(np.vstack([c["pos"], c["fut"]]))], False, COL["gt"], 2, cv2.LINE_AA)
    for q in c["hist"]:
        cv2.circle(img, tuple(P(q)[0]), 3, (255, 255, 255), 1, cv2.LINE_AA)
    put(img, f"FOCUS #{c['id']} ({c['beh']}{', RUNNER' if c['runner'] else ''})", (6, 16), 0.42)
    put(img, f"v = {np.linalg.norm(c['hist'][-1] - c['hist'][-2]) / DT:.1f} m/s  light {'RED' if red else 'green'} "
             f"{c['cond'][1]:.1f}s", (6, 34), 0.38, COL["dim"])
    if r["act"]:
        put(img, f"P(phi_stop) = {r['psat']:.2f} -> {'ENFORCED in QP' if r['enf'] else 'NOT enforced'}", (6, 52), 0.4,
            COL["pm"] if r["enf"] else COL["warn"])
    cv2.rectangle(img, (0, H_ - 26), (W_, H_), (26, 26, 26), -1)
    put(img, f"top-1 ADE  base {r['ade_b']:.2f} m   ProMo {r['ade_p']:.2f} m", (6, H_ - 10), 0.4)
    return img


def draw_gate(cars, R):
    img = np.full((360, 340, 3), 26, np.uint8)
    put(img, "STL gate: P(stop-line rule holds | history)", (6, 16), 0.42)
    put(img, "car   P(phi) from 64 CFM samples     QP    truth", (6, 36), 0.36, COL["dim"])
    rows = sorted([(c, r) for c, r in zip(cars, R) if r["act"]], key=lambda q: q[0]["hist"][-1, 1], reverse=True)
    for j, (c, r) in enumerate(rows[:13]):
        y = 56 + j * 23
        put(img, f"#{c['id']}", (6, y + 4), 0.38)
        cv2.rectangle(img, (50, y - 8), (210, y + 6), (60, 60, 60), 1)
        cv2.rectangle(img, (50, y - 8), (50 + int(160 * r["psat"]), y + 6), COL["pm"] if r["enf"] else COL["warn"], -1)
        cv2.line(img, (130, y - 10), (130, y + 8), (230, 230, 230), 1)
        put(img, "on" if r["enf"] else "off", (220, y + 4), 0.38, COL["pm"] if r["enf"] else COL["warn"])
        put(img, "RAN RED" if r["truth_viol"] else "stops", (262, y + 4), 0.38,
            (80, 80, 255) if r["truth_viol"] else COL["gt"])
    if not rows:
        put(img, "no car approaching a red light", (40, 120), 0.4, COL["dim"])
    put(img, "white tick = tau 0.5; orange = rule NOT enforced", (6, 350), 0.34, COL["dim"])
    return img


def graph(cv, x0, y0, w, h, hb, hp, n):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, "live top-1 ADE (m), mean over cars in view", (x0 + 6, y0 + 16), 0.4)
    gx, gy, gw, gh = x0 + 30, y0 + 26, w - 40, h - 60
    vmax = 2.0
    for v in (0, 0.5, 1.0, 1.5, 2.0):
        yy = int(gy + gh - v / vmax * gh)
        cv2.line(cv, (gx, yy), (gx + gw, yy), (48, 48, 48), 1)
        put(cv, f"{v:.1f}", (x0 + 4, yy + 4), 0.32, COL["dim"])
    for vals, col in ((hb, COL["base"]), (hp, COL["pm"])):
        pts = [(int(gx + i / max(n - 1, 1) * gw), int(gy + gh - min(v, vmax) / vmax * gh)) for i, v in enumerate(vals)]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(cv, a, b, col, 2, cv2.LINE_AA)
    put(cv, f"baseline {np.mean(hb):.2f}", (x0 + 8, y0 + h - 12), 0.4, COL["base"])
    put(cv, f"ProMo-CoOp {np.mean(hp):.2f}", (x0 + w // 2, y0 + h - 12), 0.4, COL["pm"])


def table(cv, x0, y0, w, h, S):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    sc = S["scores"]
    put(cv, f"held-out: {S['n_test']} windows, 3 s, 3 seeds", (x0 + 6, y0 + 16), 0.4)
    put(cv, "minADE6 top-1  illegal*", (x0 + 182, y0 + 34), 0.34, COL["dim"])
    rows = (("cv", "constant velocity", COL["dim"]), ("mtp", "DeepMTP (baseline)", COL["base"]),
            ("cfm", "CFM, 6 samples", COL["dim"]), ("promo", "ProMo: GMM + QP", COL["dim"]),
            ("promo_always", "+ STL always", COL["dim"]), ("promo_cfm", "+ STL, CFM gate (shown)", COL["pm"]))
    for j, (k, lab, col) in enumerate(rows):
        if k not in sc:
            continue
        s = sc[k]
        yy = y0 + 52 + j * 21
        put(cv, lab, (x0 + 6, yy), 0.37, col)
        put(cv, f"{s['minade']:.2f}   {s['ade1']:.2f}   {100 * s['red_ill1']:.1f}%", (x0 + 188, yy), 0.37, col)
    put(cv, "*top-1 crosses on red although the car stopped", (x0 + 6, y0 + h - 22), 0.33, COL["dim"])
    rs = sc.get("promo_always", {}).get("run_ade1"), sc.get("promo_cfm", {}).get("run_ade1")
    if rs[0]:
        put(cv, f"runners' top-1 ADE: always {rs[0]:.1f} m, gated {rs[1]:.1f} m", (x0 + 6, y0 + h - 8), 0.33, COL["dim"])


def legend(cv, x, y):
    items = (("history (input)", (255, 255, 255)), ("truth", COL["gt"]), ("baseline", COL["base"]),
             ("ProMo-CoOp", COL["pm"]), ("rule not enforced", COL["warn"]), ("red no-go zone", (60, 60, 220)))
    for lab, col in items:
        cv2.line(cv, (x, y - 4), (x + 18, y - 4), col, 3)
        put(cv, lab, (x + 22, y), 0.36, (200, 200, 200))
        x += 32 + int(len(lab) * 6.4)


# --------------------------------------------------------------------------------------------- clip
def run_segment(world, models, k0, n):
    """Predict every frame of a segment; returns per-frame (cars, results)."""
    out = []
    for k in range(k0, k0 + n):
        cars = world.at(k)
        out.append((k, cars, models(cars) if cars else []))
    return out


def seg_score(seg):
    b = [np.mean([r["ade_b"] for r in R]) for _, c, R in seg if R]
    p = [np.mean([r["ade_p"] for r in R]) for _, c, R in seg if R]
    return float(np.mean(b)), float(np.mean(p))


def render(seg, world, S, label, note, frames):
    hb, hp = [], []
    focus = None
    for f, (k, cars, R) in enumerate(seg):
        t = k * DT
        if R:
            hb.append(float(np.mean([r["ade_b"] for r in R])))
            hp.append(float(np.mean([r["ade_p"] for r in R])))
        ids = [c["id"] for c in cars]
        runs = [c["id"] for c, r in zip(cars, R) if r["truth_viol"]]
        if runs and focus not in runs:   # a car that is about to run the red light always takes the focus
            focus = runs[0]
        if focus not in ids:   # new focus: the fastest car approaching a red light, else the car nearest the box
            cand = [(c, r) for c, r in zip(cars, R) if r["act"]]
            if cand:
                focus = max(cand, key=lambda q: np.linalg.norm(q[0]["hist"][-1] - q[0]["hist"][-2]))[0]["id"]
            elif cars:
                focus = max(zip(cars, R), key=lambda q: q[0]["hist"][-1, 1])[0]["id"]
        cv = np.full((720, 1280, 3), 22, np.uint8)
        put(cv, f"{label}: {note}   t = {f * DT:4.1f} s   {len(cars)} cars", (12, 20), 0.5, (120, 220, 255))
        w = draw_world(cars, R, t, world.offset)
        cv[40:600, 10:570] = w
        cv2.rectangle(cv, (9, 39), (570, 600), (90, 90, 90), 1)
        put(cv, "INPUT + TRUTH + PREDICTIONS (bird's-eye, every car)", (12, 36), 0.4)
        if focus is not None:
            j = ids.index(focus)
            c, r = cars[j], R[j]
            red = light(c["a"], t, world.offset)[0] == 1
            cv[40:400, 585:915] = draw_focus(c, r, red)
        cv2.rectangle(cv, (584, 39), (915, 400), (90, 90, 90), 1)
        cv[40:400, 930:1270] = draw_gate(cars, R)
        cv2.rectangle(cv, (929, 39), (1270, 400), (90, 90, 90), 1)
        graph(cv, 585, 415, 330, 260, hb, hp, len(seg))
        table(cv, 930, 415, 340, 260, S)
        legend(cv, 12, 625)
        put(cv, "line width = mode probability; numbers by the lights = seconds to the next change", (12, 650), 0.36,
            COL["dim"])
        put(cv, "SYNTHETIC intersection, my re-implementation from the abstract of arXiv 2611.28720 - not the authors' "
                "model, data or benchmark", (12, 712), 0.36, COL["dim"])
        frames.append(cv)
    return dict(base=float(np.mean(hb)), pm=float(np.mean(hp)),
                base_wins=int(np.sum(np.array(hb) < np.array(hp))), frames=len(seg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/promocoop_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--n", type=int, default=60)          # frames per scene (12 s)
    ap.add_argument("--pool", type=int, default=12)
    ap.add_argument("--reuse", action="store_true", help="reuse the pool scores in results/clips.json")
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    sel = json.load(open(ROOT / "results/select.json"))
    models = Models(sel)
    world = World(385, duration=900.0)
    # clip selection rules, fixed before rendering:
    #   scene 1 RANDOM : frames starting at a random time (rng seed 85)
    #   scene 2 RUNNER : the first segment (after 60 s) containing a car whose true future crosses on red
    #   scene 3 TYPICAL: the median segment (by ProMo - baseline top-1 ADE) of a pool of random segments
    rng = np.random.default_rng(85)
    k_rand = int(rng.integers(300, 4000))
    k_run = None
    for k in range(300, 4300, 5):
        cars = world.at(k)
        if any(c["runner"] for c in cars):
            res = models([c for c in cars if c["runner"]])
            if any(r["truth_viol"] for r in res):
                k_run = max(k - 20, 0)
                break
    pool = sorted(rng.integers(300, 4000, a.pool).tolist())
    if a.reuse:
        scores = {int(k): tuple(v) for k, v in json.load(open(ROOT / "results/clips.json"))["pool"].items()}
        assert sorted(scores) == pool, "pool changed"
    else:
        scores = {k: seg_score(run_segment(world, models, k, a.n)) for k in pool}
    diffs = sorted(pool, key=lambda k: scores[k][1] - scores[k][0])
    k_med = diffs[len(diffs) // 2]
    frames = []
    title = np.full((720, 1280, 3), 22, np.uint8)
    put(title, "Day 85 - ProMo-CoOp: behaviour modes + convex optimisation + traffic rules", (150, 280), 0.9, COL["txt"], 2)
    put(title, "a neural multi-modal regressor (red) vs GMM modes -> QP -> STL rule gated by flow matching (blue)",
        (150, 330), 0.6, COL["pm"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2611.28720", (335, 380), 0.68, COL["dim"], 1)
    frames += [title] * 8
    info = [render(run_segment(world, models, k_rand, a.n), world, S, "scene 1", "RANDOM time window", frames)]
    if k_run is not None:
        info.append(render(run_segment(world, models, k_run, a.n), world, S, "scene 2",
                           "SELECTED: first red-light runner", frames))
    info.append(render(run_segment(world, models, k_med, a.n), world, S, "scene 3",
                       f"SELECTED: median of {a.pool} random windows (ProMo - baseline)", frames))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    imageio.mimsave(out, [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in rgb], duration=0.2, loop=0)
    if a.mp4:
        imageio.mimsave(ROOT / a.mp4, rgb, fps=5, codec="libx264", quality=7, macro_block_size=8)
    still = 8 + a.n + 20 if k_run is not None else 8 + 20
    cv2.imwrite(str(out.with_name("still.png")), frames[min(still, len(frames) - 1)])
    clips = dict(info=info, k_rand=k_rand, k_run=k_run, k_med=k_med,
                 pool={str(k): v for k, v in scores.items()},
                 pool_base_wins=int(sum(v[0] < v[1] for v in scores.values())))
    json.dump(clips, open(ROOT / "results/clips.json", "w"), indent=1)
    print(len(frames), "frames ->", out)
    print(json.dumps({k: v for k, v in clips.items() if k != "pool"}, indent=1))


if __name__ == "__main__":
    main()
