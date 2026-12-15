"""Real-time synthetic "AI in action" clip (OpenCV): BATPriors planning on held-out synthetic road scenes.

Three test scenes, picked by rules fixed BEFORE rendering (not by how good the clip looks):
    1. first test scene (index order) of type slow_lead with >= 3 feasible behaviours and expert max prob < 0.6
    2. first test scene of type closure (ego lane closed ahead) with >= 2 feasible behaviours
    3. the test scene where BATPriors (seed 0) has its LOWEST toy PDMS (its worst case)

Per scene: an intro (input raster, the 9 behaviour priors fading in, the footprint points the refiner samples),
then a 3 s open-loop rollout at 0.1 s: agents move at constant speed, the ego box follows the BATPriors plan,
an orange ghost follows the single-trajectory regression baseline.

Panels
    INPUT (top-left):  the 4-channel BEV raster the network sees (drivable, lane lines, agents now, agents 0.5 s ago)
    BEV (centre):      GROUND TRUTH demonstration (white), 9 behaviour priors (thin, colour = behaviour, opacity =
                       probability), BATPriors selected refined plan (cyan, thick), regression (orange),
                       fixed-anchor planner (magenta); green ticks = end points of the behaviours the generator
                       knows are feasible
    bars (bottom):     BATPriors behaviour probability vs the expert's probability, demonstrated behaviour boxed
    telemetry (right): toy PDMS of this scene per planner, planned speed vs time, lateral offset vs time,
                       held-out numbers

    python simulate.py --out assets/batpriors_simulation.gif --mp4 assets/batpriors_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from batpriors.models import K, NB, footprint_points
from batpriors.scenes import (BEHAVIORS, EGO_L, EGO_W, FINE, LANE_W, T_WP, XMAX, XMIN, YMAX, YMIN, densify,
                              scene_at, score)
from evaluate import load
from train import ROOT, load_split, tensors

W, HH, FPS = 1280, 720, 10
C = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), panel=(70, 70, 70), road=(58, 58, 58),
         gt=(255, 255, 255), bat=(255, 220, 0), reg=(0, 150, 255), anc=(220, 120, 255), agent=(80, 80, 230),
         bad=(60, 60, 255), ok=(90, 230, 90), grid=(60, 60, 60), closure=(40, 90, 140))
# behaviour colours: lateral -> hue family, longitudinal -> shade
BCOL = [(120, 255, 120), (60, 200, 60), (30, 130, 30),          # left accel / cruise / decel (greens)
        (120, 240, 255), (40, 200, 230), (20, 140, 170),        # keep (yellows)
        (255, 150, 230), (220, 100, 190), (150, 60, 130)]       # right (purples)
S_BEV = 880 / (XMAX - XMIN)                                     # 13.75 px / m
BX, BY = 10, 204


def put(img, t, org, s=0.42, col=C["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


def W2P(x, y):
    return BX + (np.asarray(x) - XMIN) * S_BEV, BY + (YMAX - np.asarray(y)) * S_BEV


def poly_line(img, xy, col, th=1, dashed=False, alpha=1.0):
    px, py = W2P(np.r_[0.0, xy[:, 0]], np.r_[0.0, xy[:, 1]])
    pts = np.stack([px, py], 1)
    tgt = img.copy() if alpha < 1 else img
    for i in range(len(pts) - 1):
        if dashed and i % 2:
            continue
        cv2.line(tgt, tuple(np.round(pts[i]).astype(int)), tuple(np.round(pts[i + 1]).astype(int)), col, th, cv2.LINE_AA)
    if alpha < 1:
        cv2.addWeighted(tgt, alpha, img, 1 - alpha, 0, img)


def box(img, x, y, hx, hy, L, Wd, col, fill=True, th=1):
    px, py = -hy, hx
    c = np.array([[x + s1 * L / 2 * hx + s2 * Wd / 2 * px, y + s1 * L / 2 * hy + s2 * Wd / 2 * py]
                  for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    P = np.stack(W2P(c[:, 0], c[:, 1]), 1)
    P = np.round(P * 4).astype(np.int32)
    if fill:
        cv2.fillPoly(img, [P], col, cv2.LINE_AA, shift=2)
    else:
        cv2.polylines(img, [P], True, col, th, cv2.LINE_AA, shift=2)


def draw_road(img, sc):
    lo, hi = sc["road"]
    x0, y0 = W2P(XMIN, hi)
    x1, y1 = W2P(XMAX, lo)
    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), C["road"], -1)
    for k in range(4):
        yb = lo + k * LANE_W
        _, py = W2P(0, yb)
        if k in (0, 3):
            cv2.line(img, (int(x0), int(py)), (int(x1), int(py)), (200, 200, 200), 1)
        else:
            for xs in np.arange(XMIN, XMAX, 6.0):
                a, _ = W2P(xs, 0)
                b, _ = W2P(xs + 3.0, 0)
                cv2.line(img, (int(a), int(py)), (int(b), int(py)), (170, 170, 170), 1)
    if sc["has_closure"]:
        cx0, cx1, cy0, cy1 = sc["closure"]
        a, b = W2P(cx0, cy1)
        c, d = W2P(min(cx1, XMAX), cy0)
        cv2.rectangle(img, (int(a), int(b)), (int(c), int(d)), C["closure"], -1)
        for xs in np.arange(cx0, min(cx1, XMAX), 2.0):
            p, q = W2P(xs, 0)
            cv2.circle(img, (int(p), int(q)), 3, (0, 140, 255), -1, cv2.LINE_AA)
        put(img, "LANE CLOSED", (a + 6, (b + d) / 2 + 4), 0.38, (0, 170, 255))


def raster_img(R):
    """(4, 36, 128) -> BGR picture, rows flipped so +y (left) is up."""
    img = np.zeros((R.shape[1], R.shape[2], 3), np.uint8)
    img[R[0] > 0] = (60, 60, 60)
    img[R[1] > 0] = (200, 200, 200)
    img[R[3] > 0] = (40, 40, 140)
    img[R[2] > 0] = (80, 80, 255)
    img = img[::-1]
    return cv2.resize(img, (384, 108), interpolation=cv2.INTER_NEAREST)


def ego_state(plan, v0, t_idx):
    pos, vel, _, _ = densify(plan[None], v0)
    sp = max(np.linalg.norm(vel[0, t_idx]), 1e-3)
    h = vel[0, t_idx] / sp if sp > 0.3 else np.array([1.0, 0.0])
    return pos[0, t_idx], h, np.linalg.norm(vel[0], axis=-1), pos[0, :, 1]


def graph(img, x0, y0, w, h, title, xs, series, ylim, yt):
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), C["panel"], 1)
    put(img, title, (x0 + 6, y0 + 15), 0.38)
    gx, gy, gw, gh = x0 + 34, y0 + 22, w - 44, h - 36
    P = lambda x, y: (gx + x / 3.0 * gw, gy + gh - (np.clip(y, *ylim) - ylim[0]) / (ylim[1] - ylim[0]) * gh)
    for yv in yt:
        _, py = P(0, yv)
        cv2.line(img, (gx, int(py)), (gx + gw, int(py)), C["grid"], 1)
        put(img, f"{yv:g}", (x0 + 4, py + 4), 0.3, C["dim"])
    for t in (0, 1, 2, 3):
        px, _ = P(t, ylim[0])
        put(img, f"{t}s", (px - 6, gy + gh + 12), 0.3, C["dim"])
    for ys, col, th in series:
        px, py = P(xs, ys)
        for i in range(len(px) - 1):
            cv2.line(img, (int(px[i]), int(py[i])), (int(px[i + 1]), int(py[i + 1])), col, th, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/batpriors_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    D = load_split("test")
    bat, reg, anc = load("bat_full", 0), load("regress", 0), load("anchors", 0)
    pb = np.load(ROOT / "results/pred_bat_full_s0.npz")
    # ------------------------------------------------------------- scene choice (rules fixed before rendering)
    nf = D["feasible"].sum(1)
    pmax = D["probs"].max(1)
    s1 = int(np.where((D["kind"] == "slow_lead") & (nf >= 3) & (pmax < 0.6))[0][0])
    s2 = int(np.where((D["kind"] == "closure") & (nf >= 2))[0][0])
    s3 = int(np.argmin(pb["pdms"]))
    scenes = [(s1, "slow lead, several valid futures (first such test scene)"),
              (s2, "ego lane closed ahead (first closure test scene)"),
              (s3, "BATPriors' WORST test scene (lowest toy PDMS)")]
    S = json.load(open(ROOT / "results/summary.json"))
    writer = imageio.get_writer(ROOT / a.mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    gif, stills, info = [], {}, {}

    def emit(f, n=1, keep=True):
        for _ in range(n):
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            if writer is not None:
                writer.append_data(rgb)
            if keep:
                gif.append(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA))
            if a.show:
                cv2.imshow("BATPriors", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((HH, W, 3), 22, np.uint8)
    put(title, "Day 100 - BATPriors: behaviour-aware trajectory priors for end-to-end planning", (150, 220), 0.8, C["txt"], 2)
    put(title, "9 behaviour queries (left/keep/right x accel/cruise/decel) -> multi-layer attention -> scene-conditioned priors", (120, 270), 0.52, C["hd"])
    put(title, "-> 4 candidates each -> refined with BEV features sampled at the vehicle's footprint -> pick", (240, 300), 0.52, C["hd"])
    put(title, "white = the ONE demonstration   cyan = BATPriors   orange = single-trajectory regression   magenta = fixed anchors", (110, 345), 0.5, C["dim"])
    put(title, "3 scenes picked by fixed rules before rendering, including BATPriors' worst test scene", (230, 390), 0.5, C["reg"])
    put(title, "SYNTHETIC 3-lane road world - toy re-implementation of arXiv 2612.13257 from its abstract, not the authors' model or NAVSIM", (70, 430), 0.46, C["dim"])
    emit(title, 15)

    for si, (i, stitle) in enumerate(scenes):
        sc = scene_at(D, i)
        idx = np.array([i])
        with torch.no_grad():
            ob = bat(*tensors(D, idx))
            orr = reg(*tensors(D, idx))
            oa = anc(*tensors(D, idx))
        beh_p = ob["beh_logit"].softmax(-1)[0].numpy()
        refined = ob["refined"][0].numpy()                                 # (9, K, T, 2)
        prior = ob["prior"][0].numpy()
        rlog = ob["ref_logit"][0].log_softmax(-1).numpy()
        topk = rlog.argmax(-1)                                             # best candidate per behaviour
        jsel = int(ob["cand_logp"][0].argmax())
        bsel, ksel = divmod(jsel, K)
        P_bat, P_reg, P_anc = ob["select"][0].numpy(), orr["select"][0].numpy(), oa["select"][0].numpy()
        demo = D["demo"][i]
        plans = np.stack([P_bat, P_reg, P_anc, demo])
        sc_s = score(plans, sc)
        v0 = sc["v0"]
        pts = footprint_points(torch.from_numpy(prior[bsel, ksel][None]))[0].numpy()   # (T, 6, 2)
        info[f"scene{si + 1}"] = dict(test_index=i, kind=sc["kind"], feasible=[BEHAVIORS[b] for b in np.where(D["feasible"][i])[0]],
                                      demo_behaviour=BEHAVIORS[int(D["label"][i])], bat_behaviour=BEHAVIORS[bsel],
                                      pdms=dict(bat=float(sc_s["pdms"][0]), regress=float(sc_s["pdms"][1]),
                                                anchors=float(sc_s["pdms"][2]), demo=float(sc_s["pdms"][3])),
                                      subs_bat={k: float(v[0]) for k, v in sc_s.items()},
                                      subs_reg={k: float(v[1]) for k, v in sc_s.items()})
        dens = {n: densify(p[None], v0) for n, p in (("bat", P_bat), ("reg", P_reg), ("demo", demo))}
        n_intro, n_roll = 14, len(FINE)
        for f in range(n_intro + n_roll + 10):
            img = np.full((HH, W, 3), 22, np.uint8)
            t_idx = int(np.clip(f - n_intro, 0, n_roll - 1))
            tsec = FINE[t_idx]
            put(img, f"Day 100 - BATPriors (toy)   scene {si + 1}/3: {stitle}", (12, 24), 0.55, C["hd"])
            put(img, f"test scene {i}   ego {v0:.1f} m/s   type {sc['kind']}   feasible behaviours: {int(D['feasible'][i].sum())}/9   "
                     f"t = {tsec:.1f} s", (12, 44), 0.4, C["dim"])
            # ---------------- INPUT raster
            cv2.rectangle(img, (10, 54), (404, 194), C["panel"], 1)
            put(img, "INPUT (what the network sees): BEV raster + ego speed", (16, 68), 0.38)
            img[78:186, 16:400] = raster_img(D["raster"][i])
            put(img, "grey drivable   white lanes   red agents now   dark red agents 0.5 s ago", (16, 192 + 0), 0.3, C["dim"])
            # ---------------- explanation block
            ex = ["GROUND TRUTH: white dashed = the ONE expert demonstration",
                  "green ticks = end points of every behaviour the generator knows is feasible",
                  "thin coloured = BATPriors' 9 behaviour priors (opacity = probability)",
                  "cyan = BATPriors' selected plan after geometry-aware refinement",
                  "orange = single-trajectory regression   magenta = fixed-anchor planner",
                  "dots (intro) = footprint points the refiner samples along the chosen prior"]
            for j, s in enumerate(ex):
                put(img, s, (420, 72 + 19 * j), 0.38, C["dim"] if j else C["txt"])
            # ---------------- BEV (drawn on a copy, then clipped to its panel)
            pre = img.copy()
            cv2.rectangle(img, (BX, BY - 6), (BX + 880, BY + 254), C["panel"], 1)
            draw_road(img, sc)
            for b in np.where(D["feasible"][i])[0]:
                ex_, ey_ = D["oracle"][i][b][-1]
                px, py = W2P(ex_, ey_)
                cv2.drawMarker(img, (int(px), int(py)), C["ok"], cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA)
            A = sc["agents"][:sc["n_agents"]]
            for ag in A:
                box(img, ag[0] + ag[2] * tsec, ag[1], 1.0, 0.0, ag[3], ag[4], C["agent"])
            intro_frac = min(1.0, f / (n_intro * 0.7))
            for b in range(NB):
                alpha = float(np.clip(0.15 + 0.85 * beh_p[b] / beh_p.max(), 0, 1)) * intro_frac
                if alpha > 0.02:
                    poly_line(img, refined[b, topk[b]], BCOL[b], 1, alpha=alpha)
            poly_line(img, demo, C["gt"], 2, dashed=True)
            poly_line(img, P_anc, C["anc"], 1)
            poly_line(img, P_reg, C["reg"], 2)
            poly_line(img, P_bat, C["bat"], 3)
            if f < n_intro + 4:
                for tt in range(len(pts)):
                    for q in pts[tt]:
                        px, py = W2P(q[0], q[1])
                        cv2.circle(img, (int(px), int(py)), 2, (255, 255, 160), -1, cv2.LINE_AA)
            # ego boxes (regression ghost, BATPriors solid)
            pr, hr, _, _ = ego_state(P_reg, v0, t_idx)
            box(img, pr[0], pr[1], hr[0], hr[1], EGO_L, EGO_W, C["reg"], fill=False, th=2)
            pbp, hb, _, _ = ego_state(P_bat, v0, t_idx)
            box(img, pbp[0], pbp[1], hb[0], hb[1], EGO_L, EGO_W, C["bat"])
            # collision flash if the scorer flagged it (shown from the first overlapping step)
            for name, col, k in (("BATPriors", C["bat"], 0), ("regression", C["reg"], 1)):
                if sc_s["nc"][k] == 0 or sc_s["dac"][k] == 0:
                    what = "COLLISION" if sc_s["nc"][k] == 0 else "OFF DRIVABLE AREA"
                    put(img, f"{name}: {what} (scored 0)", (BX + 560, BY + 14 + 18 * k), 0.42, C["bad"], 2)
            put(img, "x forward (m)", (BX + 790, BY + 250), 0.3, C["dim"])
            pre[BY - 6:BY + 255, BX:BX + 881] = img[BY - 6:BY + 255, BX:BX + 881]
            img = pre
            # ---------------- behaviour bars
            y0 = 470
            cv2.rectangle(img, (10, y0), (890, y0 + 196), C["panel"], 1)
            put(img, "behaviour probability: BATPriors (bar) vs expert's own choice probability (white tick); box = demonstrated, * = selected",
                (16, y0 + 15), 0.38)
            for b in range(NB):
                yy = y0 + 24 + 19 * b
                cv2.rectangle(img, (16, yy), (30, yy + 13), BCOL[b], -1)
                lab = BEHAVIORS[b] + ("  (infeasible)" if not D["feasible"][i][b] else "")
                put(img, lab, (36, yy + 11), 0.36, C["txt"] if D["feasible"][i][b] else C["dim"])
                bw = int(500 * beh_p[b] * intro_frac)
                cv2.rectangle(img, (240, yy + 1), (240 + bw, yy + 12), BCOL[b], -1)
                ex_x = 240 + int(500 * D["probs"][i][b])
                cv2.line(img, (ex_x, yy - 1), (ex_x, yy + 14), C["gt"], 2)
                put(img, f"{beh_p[b]:.2f} / {D['probs'][i][b]:.2f}", (750, yy + 11), 0.36, C["dim"])
                if b == int(D["label"][i]):
                    cv2.rectangle(img, (12, yy - 2), (232, yy + 15), C["gt"], 1)
                if b == bsel:
                    put(img, "*", (220, yy + 13), 0.6, C["bat"], 2)
            # ---------------- telemetry (right)
            x0 = 905
            cv2.rectangle(img, (x0, 54), (1270, 214), C["panel"], 1)
            put(img, "toy PDMS of THIS scene (0-1)", (x0 + 6, 69), 0.38)
            rows = [("BATPriors", 0, C["bat"]), ("regression", 1, C["reg"]), ("anchors", 2, C["anc"]), ("demo", 3, C["gt"])]
            for j, (nm, k, col) in enumerate(rows):
                yy = 84 + 30 * j
                put(img, nm, (x0 + 6, yy + 10), 0.36, col)
                bw = int(150 * sc_s["pdms"][k] * min(1.0, (f + 1) / n_intro))
                cv2.rectangle(img, (x0 + 90, yy), (x0 + 90 + bw, yy + 12), col, -1)
                subs = " ".join(f"{n}{int(sc_s[n][k])}" for n in ("nc", "dac", "ttc", "comf")) + f" ep{sc_s['ep'][k]:.2f}"
                put(img, f"{sc_s['pdms'][k]:.2f}", (x0 + 246, yy + 10), 0.36, col)
                put(img, subs, (x0 + 90, yy + 24), 0.3, C["dim"])
            xs = FINE[:t_idx + 1]
            spd = {n: np.linalg.norm(d[1][0], axis=-1)[:t_idx + 1] for n, d in dens.items()}
            lat = {n: d[0][0, :t_idx + 1, 1] for n, d in dens.items()}
            vmax = float(np.ceil(max(max(np.linalg.norm(d[1][0], axis=-1).max() for d in dens.values()), 5) / 5) * 5)
            graph(img, x0, 222, 365, 150, "planned speed (m/s)", xs,
                  [(spd["demo"], C["gt"], 1), (spd["reg"], C["reg"], 1), (spd["bat"], C["bat"], 2)],
                  (0, vmax), np.linspace(0, vmax, 3))
            graph(img, x0, 380, 365, 150, "lateral offset (m); dashed = lane centres", xs,
                  [(lat["demo"], C["gt"], 1), (lat["reg"], C["reg"], 1), (lat["bat"], C["bat"], 2)],
                  (-4.5, 4.5), (-3.5, 0, 3.5))
            tb, tr_, ta = S["variants"]["bat_full"], S["variants"]["regress"], S["variants"]["anchors"]
            put(img, f"held-out: {S['meta']['n_test']} test scenes, 2 seeds", (x0 + 2, 548), 0.36, C["hd"])
            Ls = [f"toy PDMS: BATPriors {tb['pdms']:.3f}  regress {tr_['pdms']:.3f}",
                  f"         anchors {ta['pdms']:.3f}  WTA {S['variants']['wta']['pdms']:.3f}",
                  f"ends between lanes: {100 * tb['straddle']:.1f} % vs regress {100 * tr_['straddle']:.1f} %",
                  f"valid futures covered @2m: {100 * tb['coverage']:.0f} % vs anchors {100 * ta['coverage']:.0f} %",
                  f"expert demonstration PDMS {S['reference']['expert (demonstration)']['pdms']:.3f}"]
            for j, s in enumerate(Ls):
                put(img, s, (x0 + 2, 566 + 17 * j), 0.35)
            put(img, "white dashed = ground truth (one demonstration)   cyan = BATPriors   orange = regression (ghost box)   "
                     "magenta = fixed anchors   red boxes = other vehicles", (12, 684), 0.36, C["dim"])
            put(img, "SYNTHETIC road world, toy of arXiv 2612.13257 (abstract only). Open-loop: agents do not react.", (12, 704), 0.34, C["dim"])
            emit(img, keep=(f % 2 == 0))
            if f == n_intro + n_roll // 2:
                stills[f"still_scene{si + 1}"] = img.copy()
        emit(img, 8)
    if writer is not None:
        writer.close()
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    for kk, v in stills.items():
        cv2.imwrite(str(ROOT / f"assets/{kk}.png"), v)
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
