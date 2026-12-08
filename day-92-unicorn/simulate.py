"""Real-time synthetic "AI in action" clip (OpenCV): 4D occupancy forecasting + future-oriented QA.

One continuous drive through the synthetic town (seed 92, fixed before rendering): the ego drives north at
6 m/s towards an intersection 30 m ahead. Every 0.1 s the models see ONLY the last 1.5 s of camera-lifted
evidence (4 keyframes, aligned to the current ego frame) and forecast the next 2 s.

    left    INPUT: lifted evidence of the 4 history frames (older = dimmer); occluded space stays black
    middle  PREDICTION vs GROUND TRUTH: UniCORN-lite's GMO forecast for 0.5 / 1.0 / 1.5 / 2.0 s as a colour
            ramp (cyan -> magenta), predicted flow arrows, the TRUE future footprints at 2 s (white outlines)
            and the true 2 s paths (white lines)
    right   the question of the current 2.5 s slot (generated from the simulator's future, asked at the slot
            start), the model's answer probabilities vs the truth, the 36 BEV tokens the semantic-guided
            interaction kept for that question (12 x 12 token map, zone outlined), and a live telemetry
            graph of GMO IoU at +2 s: UniCORN-lite vs OCFNet-lite (no LLM) vs persistence

    python simulate.py --out assets/unicorn_simulation.gif --mp4 assets/unicorn_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from train import ROOT, T, model_from_ckpt
from unicorn.models import N_SIDE
from unicorn.qa import ANSWERS, TOK, TYPES, VALID, describe, make_questions, zone_mask
from unicorn.sim import G, T_FUT, T_HIST, frame_state, make_scene, observe

W, H = 1280, 720
PX = 8                                  # pixels per BEV cell (48 x 8 = 384)
FPS = 10
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), uni=(255, 120, 230), base=(170, 170, 170),
           per=(90, 170, 255), gt=(90, 225, 90), bad=(80, 80, 240), panel=(70, 70, 70))
RAMP = [(255, 230, 0), (255, 170, 60), (255, 110, 160), (255, 60, 255)]   # BGR: 0.5 s cyan -> 2.0 s magenta


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


def cell_xy(xf, yf):
    return int((xf + 24) * PX), int((24 - yf) * PX)


def draw_ego(img):
    c = (G * PX // 2, G * PX // 2)
    cv2.rectangle(img, (c[0] - 8, c[1] - 18), (c[0] + 8, c[1] + 18), (255, 255, 255), -1)
    cv2.arrowedLine(img, (c[0], c[1] - 4), (c[0], c[1] - 30), (40, 40, 40), 2, tipLength=0.4)


def input_panel(obs):
    """obs (4, 5, G, G): history evidence; older frames dimmer."""
    img = np.zeros((G, G, 3), np.float32)
    free = obs[-1, 1]
    img += free[..., None] * np.array([38, 38, 38])
    for f, a in zip(range(4), (0.25, 0.4, 0.6, 1.0)):
        o = obs[f].astype(np.float32)
        img = np.maximum(img, a * (o[2][..., None] * np.array([60, 140, 255]) + o[3][..., None] * np.array([80, 255, 255])
                                   + o[4][..., None] * np.array([170, 170, 170])))
    img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (G * PX, G * PX), interpolation=cv2.INTER_NEAREST)
    draw_ego(img)
    return img


def pred_panel(occ_p, flow, gso_gt, states):
    """occ_p (5, 2, G, G) probabilities; flow (4, 2, G, G); states: GT frame states at T_FUT."""
    img = np.zeros((G, G, 3), np.float32)
    img[gso_gt] = (55, 55, 55)
    for f in range(4, 0, -1):                                   # far horizon first, near on top
        m = occ_p[f, 0] > 0.5
        img[m] = RAMP[f - 1]
    m0 = occ_p[0, 0] > 0.5
    img[m0] = (255, 255, 255)
    img = cv2.resize(img.astype(np.uint8), (G * PX, G * PX), interpolation=cv2.INTER_NEAREST)
    # predicted flow arrows (every 2nd GMO cell of the current frame)
    rr, cc = np.nonzero(m0)
    for r, c in list(zip(rr, cc))[::3]:
        p = (int((c + 0.5) * PX), int((r + 0.5) * PX))
        q = (int(p[0] + flow[0, 0, r, c] * PX * 2), int(p[1] + flow[0, 1, r, c] * PX * 2))
        if abs(q[0] - p[0]) + abs(q[1] - p[1]) > 3:
            cv2.arrowedLine(img, p, q, (0, 255, 120), 1, cv2.LINE_AA, tipLength=0.35)
    # ground truth: 2 s footprint outlines + 0 -> 2 s paths
    gt2 = states[4]["gmo"].astype(np.uint8)
    cnts, _ = cv2.findContours(cv2.resize(gt2, (G * PX, G * PX), interpolation=cv2.INTER_NEAREST),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, (255, 255, 255), 1)
    for i in range(len(states[0]["agents"])):
        pts = [cell_xy(*states[f]["agents"][i][:2]) for f in range(5)]
        if max(abs(pts[0][0] - pts[-1][0]), abs(pts[0][1] - pts[-1][1])) < 4:
            continue
        if not (0 <= pts[0][0] < G * PX and 0 <= pts[0][1] < G * PX):
            continue
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, b, (255, 255, 255), 1, cv2.LINE_AA)
    draw_ego(img)
    return img


class Plot:
    def __init__(self, img, x0, y0, w, h, xlim, ylim, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xlim, ylim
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
            put(self.img, f"{y:.0f}", (self.x0 + 6, p[1] + 4), 0.3, COL["dim"])
        for x in xs:
            p = self.P(x, self.yl[0])
            put(self.img, f"{x:.0f}", (p[0] - 4, self.gy + self.gh + 12), 0.3, COL["dim"])

    def line(self, x, y, col, th=2):
        pts = [self.P(a, b) for a, b in zip(x, y)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


def iou(p, g):
    u = (p | g).sum()
    return 100.0 * (p & g).sum() / u if u else 100.0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/unicorn_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    uni, _ = model_from_ckpt("full_s0")
    base, _ = model_from_ckpt("base_s0")
    rng = np.random.default_rng(92)
    sc = make_scene(rng, t_lo=-2.0, t_hi=a.seconds + 2.5, ego_speed=6.0, inter=30.0, density=1.2)
    orng = np.random.default_rng(7)
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    frames, hist, qa_log = [], dict(t=[], uni=[], base=[], per=[]), []

    def emit(f, n=1):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            frames.append(rgb)
            if a.show:
                cv2.imshow("UniCORN-lite", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 92 - UniCORN: forecast the next 2 s of 4D occupancy AND answer questions about it", (110, 260), 0.75, COL["txt"], 2)
    put(title, "one model, camera-only history, text-guided token selection -> shared 'LLM' -> answers + occupancy refinement",
        (100, 310), 0.55, COL["uni"], 1)
    put(title, "SYNTHETIC demo - toy re-implementation of arXiv 2612.05416 (paper: 7B VLM on nuScenes / OpenOccupancy)",
        (150, 360), 0.55, COL["dim"])
    emit(title, 15)
    slot = None
    n_steps = int(round(a.seconds / 0.1))
    for step in range(n_steps + 1):
        t0 = round(step * 0.1, 3)
        obs = np.stack([observe(sc, t0 + dt, t0, orng) for dt in T_HIST])
        states = [frame_state(sc, t0 + dt, t0) for dt in T_FUT]
        x = T(obs[None]).float()
        out = uni(x, None, None, occ=True)
        occ_p = torch.sigmoid(out["occ"][0]).numpy()
        flow = out["flow"][0].numpy()
        occ_b = torch.sigmoid(base(x, None, None, occ=True)["occ"][0]).numpy()
        cur_obs = (obs[-1, 2] + obs[-1, 3]) > 0.3
        g2 = states[4]["gmo"]
        for k, v in (("uni", iou(occ_p[4, 0] > 0.5, g2)), ("base", iou(occ_b[4, 0] > 0.5, g2)), ("per", iou(cur_obs, g2))):
            hist[k].append(v)
        hist["t"].append(t0)
        # ---- question slot every 2.5 s, asked about the state at the slot start
        if step % 25 == 0 and step <= n_steps - 15:
            qs = make_questions(states, np.random.default_rng(1000 + step))
            want = TYPES[(step // 25) % 4]
            pick = [q for q in qs if q[0] == want] or qs
            typ, tok, ans = pick[0]
            qo = uni(x, T(tok[None]), T(np.array([TYPES.index(typ)])), occ=False)
            prob = torch.softmax(qo["ans"][0], 0).numpy()
            sel = qo["sel"][0].numpy()
            slot = dict(t=t0, typ=typ, tok=tok, ans=ans, prob=prob, sel=sel)
            zm = zone_mask(int(tok[3]) - TOK["S0"], int(tok[4]) - TOK["NEAR"])
            zt = zm.reshape(N_SIDE, 4, N_SIDE, 4).any((1, 3)).ravel()
            qa_log.append(dict(t=t0, type=typ, question=describe(tok), truth=ANSWERS[ans],
                               model=ANSWERS[int(prob.argmax())], p=float(prob.max()),
                               selected_in_zone=float(zt[sel].mean()), zone_share=float(zt.mean())))
        # ---- compose
        img = np.full((H, W, 3), 22, np.uint8)
        put(img, "Day 92 - UniCORN-lite: 4D occupancy forecast + future-oriented QA from 1.5 s of camera-lifted history",
            (12, 24), 0.55, COL["hd"])
        put(img, f"t = {t0:4.1f} s   ego 6 m/s (22 km/h) towards an intersection   grid 48 m x 48 m, 1 m cells",
            (12, 46), 0.4, COL["dim"])
        y0 = 66
        img[y0:y0 + G * PX, 12:12 + G * PX] = input_panel(obs)
        put(img, "INPUT: lifted multi-view evidence, last 1.5 s (older = dimmer)", (12, y0 + G * PX + 18), 0.4)
        put(img, "orange vehicle   yellow pedestrian   grey structure   black = unobserved", (12, y0 + G * PX + 36), 0.36, COL["dim"])
        img[y0:y0 + G * PX, 408:408 + G * PX] = pred_panel(occ_p, flow, states[0]["gso"], states)
        put(img, "PREDICTION vs GROUND TRUTH (next 2 s)", (408, y0 + G * PX + 18), 0.4)
        lx = 408
        for f, c in enumerate(RAMP):
            cv2.rectangle(img, (lx, y0 + G * PX + 28), (lx + 14, y0 + G * PX + 38), c, -1)
            put(img, f"{0.5 * (f + 1):.1f}s", (lx + 17, y0 + G * PX + 37), 0.34, COL["dim"])
            lx += 56
        put(img, "white: now   outline: TRUE 2 s footprint   line: TRUE path   green: flow", (408, y0 + G * PX + 54),
            0.34, COL["dim"])
        # ---- right column: QA
        x0 = 806
        cv2.rectangle(img, (x0, y0), (W - 10, y0 + 262), COL["panel"], 1)
        put(img, f"QUESTION ({slot['typ']}, asked at t = {slot['t']:.1f} s; history-only input)", (x0 + 8, y0 + 18), 0.4, COL["hd"])
        q = describe(slot["tok"])
        words, line, yy = q.split(), "", y0 + 40
        for w_ in words:
            if len(line) + len(w_) > 60:
                put(img, line, (x0 + 8, yy), 0.42)
                line, yy = "", yy + 18
            line += w_ + " "
        put(img, line, (x0 + 8, yy), 0.42)
        yy += 26
        for j, aidx in enumerate(VALID[slot["typ"]]):
            p = float(slot["prob"][aidx])
            col = COL["gt"] if aidx == slot["ans"] else COL["uni"]
            put(img, ANSWERS[aidx], (x0 + 8, yy + 11), 0.4, col)
            cv2.rectangle(img, (x0 + 96, yy), (x0 + 96 + 150, yy + 12), (45, 45, 45), -1)
            cv2.rectangle(img, (x0 + 96, yy), (x0 + 96 + int(150 * p), yy + 12), col, -1)
            put(img, f"{p:.2f}", (x0 + 252, yy + 11), 0.36, COL["dim"])
            yy += 18
        ok = int(slot["prob"].argmax()) == slot["ans"]
        put(img, f"truth: {ANSWERS[slot['ans']]}   model: {ANSWERS[int(slot['prob'].argmax())]}  " + ("CORRECT" if ok else "WRONG"),
            (x0 + 8, yy + 14), 0.42, COL["gt"] if ok else COL["bad"])
        # token map
        tm = np.zeros((N_SIDE * N_SIDE,), np.uint8)
        tm[slot["sel"]] = 1
        tmi = np.zeros((N_SIDE, N_SIDE, 3), np.uint8)
        tmi[tm.reshape(N_SIDE, N_SIDE) == 1] = COL["uni"]
        tmi = cv2.resize(tmi, (132, 132), interpolation=cv2.INTER_NEAREST)
        zm = zone_mask(int(slot["tok"][3]) - TOK["S0"], int(slot["tok"][4]) - TOK["NEAR"]).astype(np.uint8)
        cnts, _ = cv2.findContours(cv2.resize(zm, (132, 132), interpolation=cv2.INTER_NEAREST), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(tmi, cnts, -1, (90, 225, 90), 1)
        cv2.rectangle(tmi, (60, 60), (71, 71), (255, 255, 255), 1)
        img[y0 + 122:y0 + 254, W - 152:W - 20] = tmi
        put(img, "36 of 144 BEV tokens kept", (W - 300, y0 + 238), 0.34, COL["dim"])
        put(img, "for this question (zone: green)", (W - 300, y0 + 252), 0.34, COL["dim"])
        # ---- telemetry
        pl = Plot(img, x0, y0 + 274, W - 10 - x0, 190, (0, a.seconds), (0, 100), "GMO IoU at +2.0 s (%) - live")
        pl.grid((0, 50, 100), range(0, int(a.seconds) + 1, 2))
        for k in ("per", "base", "uni"):
            pl.line(hist["t"], hist[k], COL[k])
        put(img, f"UniCORN-lite {hist['uni'][-1]:.0f}", (x0 + 40, y0 + 274 + 200), 0.38, COL["uni"])
        put(img, f"OCFNet-lite {hist['base'][-1]:.0f}", (x0 + 180, y0 + 274 + 200), 0.38, COL["base"])
        put(img, f"persistence {hist['per'][-1]:.0f}", (x0 + 310, y0 + 274 + 200), 0.38, COL["per"])
        # held-out numbers
        oc, qa = S["occ"], S["qa"]
        yb = y0 + 500
        put(img, "held-out (1,500 synthetic scenes)", (x0, yb), 0.38, COL["hd"])
        put(img, f"avg future GMO IoU: UniCORN-lite {oc['UniCORN-lite (full)']['mean']['gmo_avg']:.1f}  "
                 f"OCFNet-lite {oc['OCFNet-lite (no LLM)']['mean']['gmo_avg']:.1f}  persist. {oc['Persistence (observed)']['mean']['gmo_avg']:.1f}",
            (x0, yb + 18), 0.36)
        put(img, f"QA All: UniCORN-lite {qa['UniCORN-lite (full)']['mean']['All']:.1f}  QA-only {qa['QA-only']['mean']['All']:.1f}  "
                 f"no 4D {qa['Current frame only (no 4D)']['mean']['All']:.1f}  blind {qa['Majority answer per type (blind)']['mean']['All']:.1f}",
            (x0, yb + 36), 0.36)
        # ---- held-out GMO IoU vs horizon (bottom left)
        ph = Plot(img, 12, 520, 776, 178, (0, 2.0), (30, 80), "held-out GMO IoU (%) vs forecast horizon (s), 1,500 scenes")
        ph.grid((30, 55, 80), ())
        for j, hx in enumerate((0, 0.5, 1.0, 1.5, 2.0)):
            p = ph.P(hx, 30)
            put(img, f"{hx:.1f}", (p[0] - 8, ph.gy + ph.gh + 12), 0.3, COL["dim"])
        hz = [0, 0.5, 1.0, 1.5, 2.0]
        for j, (lab, key, col) in enumerate((("OCFNet-lite, occupancy only, no LLM", "OCFNet-lite (no LLM)", COL["base"]),
                                             ("UniCORN-lite, joint occupancy + QA", "UniCORN-lite (full)", COL["uni"]),
                                             ("joint, current frame only (no 4D)", "Current frame only (no 4D)", (200, 200, 60)))):
            cv = oc[key]["mean"]["gmo_curve"]
            ph.line(hz, cv, col)
            put(img, f"{lab}: {cv[0]:.1f} now -> {cv[-1]:.1f} at 2 s", (470, 548 + 16 * j), 0.36, col)
        put(img, "SYNTHETIC town and a 0.3 M-parameter model - a toy of arXiv 2612.05416 (paper: 7B VLM, nuScenes / "
                 "OpenOccupancy / DriveReason-4D), not the authors' model or data", (12, 710), 0.36, COL["dim"])
        emit(img)
    emit(frames[-1][..., ::-1].copy(), 10)
    if writer is not None:
        writer.close()
    gif = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in frames]
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / FPS, loop=0)
    cv2.imwrite(str(ROOT / "assets/still.png"), cv2.cvtColor(frames[15 + 40], cv2.COLOR_RGB2BGR))
    info = dict(mean_iou_2s={k: float(np.mean(v)) for k, v in hist.items() if k != "t"}, questions=qa_log)
    json.dump(info, open(ROOT / "results/clips.json", "w"), indent=1)
    print(len(frames), "frames", json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
