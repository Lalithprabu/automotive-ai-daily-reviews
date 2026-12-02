"""Real-time synthetic "AI in action" clip: reconstructing every car's path through a 125 m road section from two
camera timestamps per car plus a probe car's GPS.

Every frame = 0.4 s of traffic (played at 4x real time at 10 fps):
  top     the road: GROUND TRUTH (green, hidden from the models), PC-NODE reconstruction (blue),
          unconstrained MLP Neural ODE (red). Yellow = probe car (input), cameras flash on each timestamp.
  middle  time-space diagram drawn live: the INPUTS (white entry/exit ticks, yellow GPS fixes), truth (green),
          reconstructions (blue / red); learned speed-density curves with every car's current operating point;
          held-out results table.
  bottom  live position error of the cars inside the section.

    python simulate.py --out assets/pcnode_simulation.gif --mp4 assets/pcnode_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from evaluate import LABEL, reconstruct
from pcnode.sim import CAR_LEN, DT, L_SEG, RHO_JAM, TRUE, v_of_gap, v_true
from train import ROOT, load, load_model

COL = dict(gt=(90, 225, 90), pc=(255, 160, 40), mlp=(80, 80, 235), gs=(170, 170, 170), probe=(40, 220, 245),
           txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), bad=(220, 60, 220))
W, H = 1280, 720
STRIDE = 2                                 # grid steps per frame (0.4 s)


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------------ road view
X0, X1 = -30.0, 160.0
RX0, RX1 = 150, 1265


def rx(x):
    return int(RX0 + (x - X0) / (X1 - X0) * (RX1 - RX0))


def road(cv, y, label, col_lab, xs_true, xs_pred, col, probe_x, flash_in, flash_out, gps, show_truth_ghost):
    h = 34
    cv2.rectangle(cv, (RX0, y), (RX1, y + h), (58, 58, 62), -1)
    for xm in range(-30, 161, 10):
        cv2.line(cv, (rx(xm), y + h // 2), (rx(xm + 4), y + h // 2), (120, 120, 120), 1)
    put(cv, label, (10, y + 21), 0.4, col_lab)
    for xc, fl in ((0.0, flash_in), (L_SEG, flash_out)):
        c = (255, 255, 255) if fl else (140, 140, 140)
        cv2.line(cv, (rx(xc), y - 3), (rx(xc), y + h + 3), c, 2 if fl else 1)
    pl = int(CAR_LEN / (X1 - X0) * (RX1 - RX0))

    def car(x, c, filled):
        if x < X0 - 5 or x > X1 + 5:
            return
        p1 = rx(x)
        cv2.rectangle(cv, (p1 - pl, y + 9), (p1, y + h - 9), c, -1 if filled else 2, cv2.LINE_AA)

    if show_truth_ghost is not None:
        for x in show_truth_ghost:
            car(x, (50, 110, 50), False)
    if xs_true is not None:
        for x in xs_true:
            car(x, COL["gt"], True)
    if xs_pred is not None:
        xs = np.asarray(xs_pred)
        for i, x in enumerate(xs):
            if x <= 0.0:
                continue
            car(x, col, True)
            lead = probe_x if i == 0 else xs[i - 1]
            if lead - x < CAR_LEN and x < L_SEG + 30:
                cv2.drawMarker(cv, (rx(x) - pl // 2, y + h // 2), COL["bad"], cv2.MARKER_TILTED_CROSS, 14, 2)
    car(probe_x, COL["probe"], True)
    if gps is not None:
        cv2.circle(cv, (rx(gps), y + 4), 3, COL["probe"], -1, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------------ panels
def ts_panel(cv, x0, y0, w, h, k, tmax, d, e_idx, xp_pc, xp_mlp, entry, exit_, probe_t, probe_obs):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, "time-space diagram: position (m) vs time (s)", (x0 + 6, y0 + 15), 0.4)
    gx, gy, gw, gh = x0 + 38, y0 + 24, w - 48, h - 46
    ymin, ymax = -10.0, 140.0
    P = lambda t, x: (int(gx + t / tmax * gw), int(gy + gh - (x - ymin) / (ymax - ymin) * gh))
    for xm in (0, 25, 50, 75, 100, 125):
        p = P(0, xm)
        cv2.line(cv, (gx, p[1]), (gx + gw, p[1]), (60, 60, 60) if xm not in (0, 125) else (110, 110, 110), 1)
        put(cv, f"{xm}", (x0 + 6, p[1] + 4), 0.32, COL["dim"])
    for tm in range(0, int(tmax) + 1, 10):
        p = P(tm, ymin)
        put(cv, f"{tm}", (p[0] - 6, gy + gh + 14), 0.32, COL["dim"])
    put(cv, "CAM exit 125 m", (gx + 4, P(0, 125)[1] - 4), 0.32, COL["dim"])
    put(cv, "CAM entry 0 m", (gx + 4, P(0, 0)[1] + 12), 0.32, COL["dim"])
    tnow = (k + 1) * DT
    kk = np.arange(k + 1)
    tt = (kk + 1) * DT
    xt = d["x"][e_idx]                                     # (N+1, T)

    def poly(xrow, col, th=1):
        m = (xrow[:k + 1] >= ymin) & (xrow[:k + 1] <= ymax)
        pts = np.array([P(t, x) for t, x in zip(tt[m], xrow[:k + 1][m])], np.int32)
        if len(pts) > 1:
            cv2.polylines(cv, [pts], False, col, th, cv2.LINE_AA)

    for i in range(1, xt.shape[0]):
        poly(xt[i], (60, 150, 60), 1)
    for i in range(xp_mlp.shape[0]):
        poly(np.where(xp_mlp[i] > 0, xp_mlp[i], np.nan), COL["mlp"], 1)
    for i in range(xp_pc.shape[0]):
        poly(np.where(xp_pc[i] > 0, xp_pc[i], np.nan), COL["pc"], 1)
    for j, (tp, xo) in enumerate(zip(probe_t, probe_obs)):
        if tp <= tnow and ymin <= xo <= ymax:
            cv2.circle(cv, P(tp, xo), 2, COL["probe"], -1, cv2.LINE_AA)
    for te_, lev in ((entry, 0.0), (exit_, L_SEG)):
        for tv in te_:
            if tv <= tnow:
                p = P(tv, lev)
                cv2.line(cv, (p[0], p[1] - 5), (p[0], p[1] + 5), (255, 255, 255), 2)
    cv2.line(cv, P(tnow, ymin), P(tnow, ymax), (110, 110, 110), 1)


def fd_panel(cv, x0, y0, w, h, models, world, ops):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, "learned speed-density relation V(rho)", (x0 + 6, y0 + 15), 0.4)
    gx, gy, gw, gh = x0 + 34, y0 + 26, w - 44, h - 64
    rmax, vmax = 0.24, 18.0
    P = lambda r, v: (int(gx + r / rmax * gw), int(gy + gh - (np.clip(v, -4, vmax) + 4) / (vmax + 4) * gh))
    zero = P(0, 0)[1]
    cv2.rectangle(cv, (gx, zero), (gx + gw, gy + gh), (45, 25, 45), -1)       # V < 0: inadmissible
    put(cv, "V < 0: inadmissible", (gx + gw - 140, gy + gh - 4), 0.32, COL["bad"])
    for v in (0, 5, 10, 15):
        p = P(0, v)
        cv2.line(cv, (gx, p[1]), (gx + gw, p[1]), (60, 60, 60), 1)
        put(cv, f"{v}", (x0 + 8, p[1] + 4), 0.32, COL["dim"])
    for r in (0.0, 0.05, 0.10, 0.15, 0.20):
        p = P(r, -4)
        put(cv, f"{r:.2f}", (p[0] - 12, gy + gh + 14), 0.3, COL["dim"])
    put(cv, "density rho (veh/m)", (gx + gw // 2 - 60, gy + gh + 28), 0.32, COL["dim"])
    pj = P(1 / 4.5, 0)
    cv2.line(cv, (pj[0], gy), (pj[0], gy + gh), (110, 110, 110), 1)
    put(cv, "bumper to bumper", (pj[0] - 118, gy + 12), 0.3, COL["dim"])
    rho = np.linspace(0.0, rmax, 240)
    curves = [("truth" if world == "first" else "nominal driver", v_true(rho), COL["gt"])]
    for name, V, col in models:
        with torch.no_grad():
            curves.append((name, V(torch.from_numpy(rho).float()).numpy(), col))
    for j, (name, v, col) in enumerate(curves):
        pts = np.array([P(r, vv) for r, vv in zip(rho, v)], np.int32)
        cv2.polylines(cv, [pts], False, col, 2, cv2.LINE_AA)
        put(cv, name, (gx + gw - 150, gy + 30 + 15 * j), 0.34, col)
    for (r, v), col in ops:
        for rr, vv in zip(r, v):
            if 0 <= rr <= rmax:
                cv2.circle(cv, P(rr, vv), 3, col, -1, cv2.LINE_AA)


def table(cv, x0, y0, S, world):
    put(cv, "HELD-OUT TEST (64 episodes x 24 cars, 3 seeds)", (x0, y0), 0.4, COL["hd"])
    put(cv, "mean max position error in the section (m)", (x0, y0 + 17), 0.34, COL["dim"])
    put(cv, "  A      B      C    admissible", (x0 + 128, y0 + 34), 0.32, COL["dim"])
    rows = (("oracle", "true V* (floor)", COL["gt"]), ("greenshields", "Greenshields", COL["gs"]),
            ("mlp", "unconstrained MLP", COL["mlp"]), ("pcnode_noregime", "PC-NODE no regime", COL["dim"]),
            ("pcnode", "PC-NODE", COL["pc"]))
    for j, (m, lab, col) in enumerate(rows):
        y = y0 + 54 + 19 * j
        put(cv, lab, (x0, y), 0.36, col)
        vals, adm = [], []
        for w in ("first", "second", "second_h"):
            r = S["mean"].get(f"{w}|{m}|" + ("ref" if m == "oracle" else "n48"))
            vals.append(f"{r['mmpe']:5.1f}" if r else "   - ")
            if r and "admissible" in r:
                adm.append(r["admissible"].split("/")[0])
        a_txt = "" if m == "oracle" else ("/".join(adm) + " of 3")
        put(cv, "  ".join(vals) + "   " + a_txt, (x0 + 128, y), 0.36, col)
    y = y0 + 54 + 19 * 5 + 6
    put(cv, "A 1st-order | B 2nd-order mixed | C 2nd-order", (x0, y), 0.32, COL["dim"])
    put(cv, "paper (abstract): 2.50 m (1st) / 2.51 m (2nd)", (x0, y + 17), 0.34, COL["dim"])
    sp = [(m, S["mean"].get(f"first|{m}|n6")) for m in ("mlp", "pcnode")]
    if all(r for _, r in sp):
        put(cv, "only 6 training episodes (World A):", (x0, y + 39), 0.34, COL["dim"])
        put(cv, f"MLP {sp[0][1]['mmpe']:.2f} m ({sp[0][1]['admissible']} adm.)   "
                f"PC-NODE {sp[1][1]['mmpe']:.2f} m ({sp[1][1]['admissible']})", (x0, y + 56), 0.34, COL["txt"])


def graph(cv, x0, y0, w, h, title, series, n, vmax):
    cv2.rectangle(cv, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
    put(cv, title, (x0 + 6, y0 + 15), 0.38)
    gx, gy, gw, gh = x0 + 34, y0 + 22, w - 42, h - 44
    for v in np.linspace(0, vmax, 5):
        yy = int(gy + gh - v / vmax * gh)
        cv2.line(cv, (gx, yy), (gx + gw, yy), (48, 48, 48), 1)
        put(cv, f"{v:.0f}", (x0 + 6, yy + 4), 0.3, COL["dim"])
    for j, (lab, vals, col) in enumerate(series):
        pts = [(int(gx + i / max(n - 1, 1) * gw), int(gy + gh - min(v, vmax) / vmax * gh)) for i, v in enumerate(vals)]
        for p, q in zip(pts[:-1], pts[1:]):
            cv2.line(cv, p, q, col, 2, cv2.LINE_AA)
        if vals:
            put(cv, f"{lab}: {vals[-1]:.1f} m", (x0 + 10 + j * 250, y0 + h - 8), 0.36, col)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/pcnode_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--world", default="first")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    d = load(a.world, "test")
    Vpc, Vmlp, Vgs = (load_model(a.world, m, a.seed) for m in ("pcnode", "mlp", "greenshields"))
    xpc, _ = reconstruct(Vpc, d)
    xml, _ = reconstruct(Vmlp, d)
    xt = d["x"][:, 1:, :]
    inside = (xt >= 0) & (xt <= L_SEG)
    err_pc = np.where(inside, np.abs(xpc - xt), 0).max(-1).mean(-1)
    err_ml = np.where(inside, np.abs(xml - xt), 0).max(-1).mean(-1)
    # scene selection rules, fixed before rendering (seed-0 models):
    #   1 RANDOM: rng seed 88 | 2 SELECTED by traffic, not by model: most vehicle-steps queued (gap < 10 m) in section
    #   3 TYPICAL: the median episode by PC-NODE MMPE
    rng = np.random.default_rng(88)
    s1 = int(rng.integers(len(xt)))
    gaps = d["x"][:, :-1, :] - d["x"][:, 1:, :]
    s2 = int(np.argmax(((gaps < 10.0) & inside).sum((1, 2))))
    s3 = int(np.argsort(err_pc)[len(err_pc) // 2])
    out = ROOT / a.out
    writer = imageio.get_writer(ROOT / a.mp4, fps=10, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    gif_frames, info, n_frames, still = [], [], 0, None

    def emit(f):                      # stream frames: full-res to the mp4, every 2nd frame at 960x540 to the gif
        nonlocal n_frames
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if writer is not None:
            writer.append_data(rgb)
        if n_frames % 2 == 0:
            gif_frames.append(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA))
        n_frames += 1

    title = np.full((H, W, 3), 22, np.uint8)
    put(title, "Day 88 - PC-NODE: every car's path from two camera timestamps + one probe car", (120, 260), 0.85, COL["txt"], 2)
    put(title, "physics-constrained Neural ODE (blue)  vs  unconstrained MLP Neural ODE (red)  vs  truth (green)",
        (140, 310), 0.6, COL["pc"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation from the abstract of arXiv 2611.30577", (250, 360), 0.65,
        COL["dim"], 1)
    for _ in range(15):
        emit(title)
    wl = "World B: 2nd-order, mixed drivers" if a.world == "second" else "World A: 1st-order"
    for label, note, e in (("scene 1", "RANDOM test episode", s1), ("scene 2", "SELECTED: longest queue", s2),
                           ("scene 3", "TYPICAL: median PC-NODE error", s3)):
        entry, exit_ = d["entry"][e], d["exit"][e]
        T_end = int(min(xt.shape[-1] - 1, np.ceil((d["exit_true"][e].max() + 4.0) / DT)))
        tmax = T_end * DT
        s_pc, s_ml = [], []
        for k in range(0, T_end, STRIDE):
            t = (k + 1) * DT
            cv = np.full((H, W, 3), 22, np.uint8)
            put(cv, f"{label}: {note}   test episode {e}   {wl}   t = {t:5.1f} s", (12, 22), 0.5, COL["hd"])
            probe_x = d["probe"][e, k]
            fl_in = np.any(np.abs(entry - t) < 0.3)
            fl_out = np.any(np.abs(exit_ - t) < 0.3)
            fix = d["probe_t"][d["probe_t"] <= t]
            gps = d["probe_obs"][e, len(fix) - 1] if len(fix) else None
            road(cv, 40, "GROUND TRUTH (hidden)", COL["gt"], xt[e, :, k], None, None, d["x"][e, 0, k], fl_in, fl_out,
                 gps, None)
            road(cv, 84, "PC-NODE", COL["pc"], None, xpc[e, :, k], COL["pc"], probe_x, fl_in, fl_out, gps, xt[e, :, k])
            road(cv, 128, "unconstrained MLP", COL["mlp"], None, xml[e, :, k], COL["mlp"], probe_x, fl_in, fl_out, gps,
                 xt[e, :, k])
            put(cv, "CAM entry", (rx(0) - 30, 180), 0.34, COL["dim"])
            put(cv, "CAM exit", (rx(L_SEG) - 28, 180), 0.34, COL["dim"])
            put(cv, "outlines = truth; X = cars overlapping", (rx(40), 180), 0.34, COL["dim"])
            ts_panel(cv, 10, 192, 560, 360, k, tmax, d, e, xpc[e], xml[e], entry, exit_, d["probe_t"],
                     d["probe_obs"][e])
            ops = []
            for xp_, V_, col in ((xpc[e], Vpc, COL["pc"]), (xml[e], Vmlp, COL["mlp"])):
                lead = np.concatenate([[probe_x], xp_[:-1, k]])
                m = (xp_[:, k] > 0) & (xp_[:, k] < L_SEG)
                rho = 1.0 / np.maximum(lead - xp_[:, k], 1.0)
                with torch.no_grad():
                    vv = V_(torch.from_numpy(rho).float()).numpy()
                ops.append(((rho[m], vv[m]), col))
            fd_panel(cv, 580, 192, 360, 360, [("PC-NODE", Vpc, COL["pc"]), ("MLP", Vmlp, COL["mlp"]),
                                              ("Greenshields", Vgs, COL["gs"])], a.world, ops)
            table(cv, 952, 212, S, a.world)
            m_in = inside[e, :, k]
            s_pc.append(float(np.abs(xpc[e, m_in, k] - xt[e, m_in, k]).mean()) if m_in.any() else 0.0)
            s_ml.append(float(np.abs(xml[e, m_in, k] - xt[e, m_in, k]).mean()) if m_in.any() else 0.0)
            graph(cv, 10, 560, 930, 136, "mean |position error| of the cars inside the section right now (m)",
                  [("PC-NODE", s_pc, COL["pc"]), ("unconstrained MLP", s_ml, COL["mlp"])], T_end // STRIDE,
                  max(10.0, np.ceil(max(max(s_ml), max(s_pc)) / 5) * 5))
            put(cv, f"this episode: max-error mean", (952, 500), 0.36, COL["dim"])
            put(cv, f"PC-NODE {err_pc[e]:.2f} m   MLP {err_ml[e]:.2f} m", (952, 520), 0.4, COL["txt"])
            put(cv, "inputs: white ticks = camera timestamps,", (952, 575), 0.34, COL["dim"])
            put(cv, "yellow dots = probe GPS (1 Hz)", (952, 592), 0.34, COL["dim"])
            put(cv, "dots on V(rho): each car's operating point", (952, 620), 0.34, COL["dim"])
            put(cv, "SYNTHETIC road, drivers and sensors; my re-implementation from the abstract of arXiv 2611.30577 - "
                    "not the authors' model, data or ring-road experiment", (12, 712), 0.36, COL["dim"])
            emit(cv)
            if label == "scene 2" and k // STRIDE == (T_end // STRIDE) // 2:
                still = cv.copy()
            if a.show:
                cv2.imshow("PC-NODE", cv)
                if cv2.waitKey(40) == 27:
                    return
        info.append(dict(scene=label, episode=e, mmpe_pc=float(err_pc[e]), mmpe_mlp=float(err_ml[e]),
                         frames=T_end // STRIDE))
    if writer is not None:
        writer.close()
    imageio.mimsave(out, gif_frames, duration=0.2, loop=0)
    cv2.imwrite(str(out.with_name("still.png")), still)
    json.dump(dict(info=info, rule="s1 rng 88; s2 most queued vehicle-steps; s3 median PC-NODE MMPE"),
              open(ROOT / "results/clips.json", "w"), indent=1)
    print(n_frames, "frames ->", out, json.dumps(info))


if __name__ == "__main__":
    main()
