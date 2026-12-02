"""Real-time synthetic "AI in action" clip: forecasting a Li-ion cell's surface temperature 10 / 100 / 300 s ahead
while the online LoRA adapters learn the (aged, never seen) cell as it drives.

The online pass runs LIVE: every 60 s of cell time the adapters update on already-observed temperatures, then
forecasts are drawn as they are produced (OpenCV). Each frame = one forecast origin (10 s of cell time).

    top-left   the cell: surface colour = measured Ts, inner ring = TRUE core temperature (hidden from all models),
               ECM schematic with the EKF's live state estimates (SOC, V1, V2, hysteresis) vs truth
    top-right  temperature: measured past (white), ground truth future (green, revealed later), forecasts:
               ECM-iTGRU + online LoRA (blue), raw-signal iTransformer+GRU without adaptation (red),
               nominal physics model (grey); error tags at +10 / +100 / +300 s
    middle     current: measured past + the known load plan over the horizon; terminal voltage
    bottom     running 300 s RMSE once truth is revealed; LoRA update counter and adapter norm; results table

    python simulate.py --out assets/ecm_itgru_simulation.gif --mp4 assets/ecm_itgru_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from batt.model import BLOCK
from evaluate import HZ, physics, predict, online_lora
from train import H, L, ROOT, STRIDE, load, load_model

W, HH = 1280, 720
COL = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), gt=(90, 225, 90), ours=(255, 160, 40),
           raw=(80, 80, 235), phys=(170, 170, 170), meas=(245, 245, 245), cur=(60, 200, 245), bad=(220, 60, 220))


def put(img, t, org, s=0.42, col=COL["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


def heat(T, lo=5.0, hi=50.0):
    v = np.uint8(np.clip((T - lo) / (hi - lo), 0, 1) * 255)
    return tuple(int(c) for c in cv2.applyColorMap(np.array([[v]], np.uint8), cv2.COLORMAP_INFERNO)[0, 0])


class Plot:
    def __init__(self, img, x0, y0, w, h, xlim, ylim, title):
        self.img, self.x0, self.y0, self.w, self.h, self.xl, self.yl = img, x0, y0, w, h, xlim, ylim
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
        put(img, title, (x0 + 6, y0 + 15), 0.4)
        self.gx, self.gy, self.gw, self.gh = x0 + 44, y0 + 22, w - 54, h - 40

    def P(self, x, y):
        return (int(self.gx + (x - self.xl[0]) / (self.xl[1] - self.xl[0]) * self.gw),
                int(self.gy + self.gh - (np.clip(y, *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0]) * self.gh))

    def grid(self, ys, fmt="{:.0f}", xs=(), xfmt="{:+.0f}"):
        for y in ys:
            p = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, p[1]), (self.gx + self.gw, p[1]), (52, 52, 52), 1)
            put(self.img, fmt.format(y), (self.x0 + 4, p[1] + 4), 0.32, COL["dim"])
        for x in xs:
            p = self.P(x, self.yl[0])
            put(self.img, xfmt.format(x), (p[0] - 12, self.gy + self.gh + 13), 0.3, COL["dim"])

    def line(self, x, y, col, th=1, dashed=False):
        pts = [self.P(a, b) for a, b in zip(x, y) if self.xl[0] <= a <= self.xl[1] and np.isfinite(b)]
        for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
            if not dashed or (i // 3) % 2 == 0:
                cv2.line(self.img, p, q, col, th, cv2.LINE_AA)


def cell_panel(cv, d, prof, t, ekf_now):
    x0, y0 = 12, 34
    cv2.rectangle(cv, (x0, y0), (x0 + 405, y0 + 426), (70, 70, 70), 1)
    put(cv, "the cell (aged, never seen in training)", (x0 + 6, y0 + 15), 0.4)
    Ts, Tc, Ta = d["Ts"][prof, t], d["Tc_true"][prof, t], d["Ta"][prof, t]
    cx, cy = x0 + 85, y0 + 155
    cv2.rectangle(cv, (cx - 45, cy - 105), (cx + 45, cy + 105), heat(Ts), -1)          # surface colour
    cv2.rectangle(cv, (cx - 45, cy - 105), (cx + 45, cy + 105), (200, 200, 200), 1)
    cv2.rectangle(cv, (cx - 14, cy - 115), (cx + 14, cy - 105), (200, 200, 200), -1)   # terminal
    cv2.circle(cv, (cx, cy), 26, heat(Tc), -1)
    cv2.circle(cv, (cx, cy), 26, COL["gt"], 1, cv2.LINE_AA)
    put(cv, f"Ts {Ts:5.2f} C", (cx - 40, cy + 128), 0.42)
    put(cv, f"core {Tc:5.2f} C", (cx - 40, cy + 4), 0.34, (20, 20, 20) if Tc > 35 else COL["txt"])
    put(cv, "(core: truth, hidden)", (cx - 62, cy + 143), 0.3, COL["gt"])
    put(cv, f"ambient {Ta:4.1f} C", (cx - 45, y0 + 38), 0.36, COL["dim"])
    I = d["I"][prof, t]
    put(cv, f"I {I:+5.2f} A  {'discharge' if I > 0.05 else 'charge' if I < -0.05 else 'rest'}", (x0 + 185, y0 + 40), 0.42,
        COL["cur"])
    # ECM schematic: OCV - R0 - R1||C1 - R2||C2 - hysteresis
    sx, sy = x0 + 185, y0 + 70
    put(cv, "2nd-order ECM + hysteresis, EKF estimates", (sx, sy), 0.36, COL["hd"])
    rows = [("SOC", ekf_now["z"], d["z_true"][prof, t], "{:.3f}"), ("V1 (fast RC)", ekf_now["v1"], None, "{:+.3f} V"),
            ("V2 (slow RC)", ekf_now["v2"], None, "{:+.3f} V"), ("hysteresis h", ekf_now["h"], None, "{:+.2f}"),
            ("est. heat q", ekf_now["q"], None, "{:5.2f} W")]
    for j, (n, v, tr, f) in enumerate(rows):
        y = sy + 24 + 26 * j
        put(cv, n, (sx, y), 0.36, COL["dim"])
        put(cv, f.format(v), (sx + 105, y), 0.4)
        if tr is not None:
            put(cv, f"true {tr:.3f}", (sx + 160, y), 0.34, COL["gt"])
        frac = np.clip(abs(v) / {"SOC": 1.0, "V1 (fast RC)": 0.15, "V2 (slow RC)": 0.2, "hysteresis h": 1.0,
                                 "est. heat q": 4.0}[n], 0, 1)
        cv2.rectangle(cv, (sx, y + 5), (sx + int(200 * frac), y + 9), COL["ours"], -1)
    put(cv, "these 5 channels + I, V, Ts, Ta feed the", (sx, sy + 168), 0.34, COL["dim"])
    put(cv, "iTransformer as one token per variable", (sx, sy + 184), 0.34, COL["dim"])
    notes = ["The EKF and the grey physics model use NOMINAL", "parameters. This cell is aged (more resistance,",
             "less capacity), so their SOC and heat estimates", "drift. The online LoRA adapters learn the", "difference from temperatures already measured."]
    for j, n in enumerate(notes):
        put(cv, n, (x0 + 10, y0 + 330 + 17 * j), 0.36, COL["dim"])


def table(cv, x0, y0, S, chem):
    put(cv, f"HELD-OUT ({chem.upper()}-like, 10 aged cells, 3 seeds)", (x0, y0), 0.4, COL["hd"])
    put(cv, "RMSE vs true surface temp (degC)    10 s    100 s   300 s", (x0, y0 + 18), 0.32, COL["dim"])
    rows = (("persistence", "persistence", COL["dim"]), ("physics (nominal ECM+thermal)", "physics only", COL["phys"]),
            ("full|raw|load|offline", "iTr+GRU raw, offline", COL["raw"]),
            ("full|ecm|load|offline", "ECM-iTGRU offline", (200, 200, 120)),
            ("full|ecm|load|lora", "ECM-iTGRU + LoRA", COL["ours"]))
    for j, (k, lab, col) in enumerate(rows):
        r = S["rmse"].get(f"{chem}|{k}")
        if r:
            put(cv, f"{lab:<22s}", (x0, y0 + 38 + 18 * j), 0.36, col)
            put(cv, f"{r['10']:.3f}   {r['100']:.3f}   {r['300']:.3f}", (x0 + 200, y0 + 38 + 18 * j), 0.36, col)
    put(cv, "paper (real cells): LCO 0.049 / 0.170 / 0.587", (x0, y0 + 38 + 18 * 5 + 4), 0.32, COL["dim"])
    put(cv, "                    NMC 0.0065 / 0.104 / 0.256", (x0, y0 + 38 + 18 * 6 + 4), 0.32, COL["dim"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/ecm_itgru_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--chem", default="lco")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    S = json.load(open(ROOT / "results/summary.json"))
    d = load(a.chem, "test")
    m_ecm, n_ecm, ck = load_model(a.chem, "full", "ecm", "load", a.seed)
    m_raw, n_raw, _ = load_model(a.chem, "full", "raw", "load", a.seed)
    T = d["I"].shape[1]
    t0s = np.arange(L - 1, T - H, STRIDE)
    kk = BLOCK * np.arange(1, H // BLOCK + 1)
    # scene rules, fixed before rendering: (1) RANDOM test cell (rng 89), its FIRST profile (adapters start from
    # zero); (2) SELECTED by data, not by result: the profile with the largest surface-temperature range (whole
    # cell streamed so the adapters carry over from the cell's earlier profile when it is the second one;
    # scene 1's profile excluded).
    rng = np.random.default_rng(89)
    cells = np.unique(d["cell"])
    c1 = int(rng.choice(cells))
    p1 = int(np.where(d["cell"] == c1)[0][0])
    swing = d["Ts_true"].max(1) - d["Ts_true"].min(1)
    swing[p1] = -1.0                                                  # never the same profile as scene 1
    p2 = int(np.argmax(swing))
    scenes = [("scene 1", "RANDOM aged test cell, first hour (adapters start at zero)", p1),
              ("scene 2", "SELECTED: largest temperature swing in the test set", p2)]
    writer = imageio.get_writer(ROOT / a.mp4, fps=10, codec="libx264", quality=7, macro_block_size=8) if a.mp4 else None
    gif, nfr, still, info = [], [0], None, []

    def emit(f):
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if writer is not None:
            writer.append_data(rgb)
        if nfr[0] % 2 == 0:
            gif.append(cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_AREA))
        nfr[0] += 1

    title = np.full((HH, W, 3), 22, np.uint8)
    put(title, "Day 89 - ECM-iTGRU: forecasting battery temperature 10 / 100 / 300 s ahead", (130, 250), 0.85, COL["txt"], 2)
    put(title, "physics states (ECM + EKF) -> iTransformer + GRU -> online LoRA on an aged cell it never saw",
        (150, 300), 0.6, COL["ours"], 2)
    put(title, "SYNTHETIC demo - toy re-implementation from the abstract of arXiv 2611.41213", (250, 350), 0.65, COL["dim"])
    for _ in range(15):
        emit(title)

    for label, note, prof in scenes:
        cell = int(d["cell"][prof])
        profs = np.where(d["cell"] == cell)[0]
        pp = np.full(len(t0s), prof)
        off_raw = predict(m_raw, n_raw, d, pp, t0s)                    # (N, K)
        phy = physics(a.chem, d, pp, t0s)
        tk = t0s[:, None] + kk[None]
        Ytrue = d["Ts_true"][prof][tk]
        ours = np.full((len(t0s), len(kk)), np.nan, np.float32)
        state = dict(updates=0, norm=0.0)
        frames = []

        def on_step(pi, c, out_chunk, lg):
            if profs[pi] != prof:
                return                                                 # earlier profile of the same cell: adapt only
            ours[c:c + len(out_chunk)] = out_chunk
            if lg:
                state["updates"] += 1
                state["norm"] = lg["lora_norm"]
            for j in range(c, min(c + len(out_chunk), len(t0s))):
                if j % 2 == 0:
                    frames.append(render(j))

        def render(j):
            t = int(t0s[j])
            cv = np.full((HH, W, 3), 22, np.uint8)
            put(cv, f"{label}: {note}   cell {cell}   t = {t:4d} s", (12, 22), 0.5, COL["hd"])
            cell_panel(cv, d, prof, t, {k: d[k][prof, t] for k in ("z", "v1", "v2", "h", "q")})
            # ---- temperature panel
            xs = np.arange(-600, H + 1)
            lo_t, hi_t = max(0, t - 600), min(T - 1, t + H)
            seg = d["Ts_true"][prof, lo_t:hi_t + 1]
            ymin, ymax = np.floor(seg.min() - 1), np.ceil(seg.max() + 1)
            if ymax - ymin < 4:
                ymin, ymax = ymin - 1, ymin + 4
            pl = Plot(cv, 425, 34, 843, 300, (-600, H), (ymin, ymax), "surface temperature (degC): past 600 s | forecast 300 s")
            pl.grid(np.linspace(ymin, ymax, 5), "{:.1f}", (-600, -300, 0, 100, 200, 300))
            nowx = pl.P(0, ymin)[0]
            cv2.rectangle(cv, (nowx, pl.gy), (pl.gx + pl.gw, pl.gy + pl.gh), (34, 34, 40), -1)
            pl.grid(np.linspace(ymin, ymax, 5), "{:.1f}")
            past_t = np.arange(lo_t, t + 1)
            pl.line(past_t - t, d["Ts"][prof, past_t], COL["meas"], 2)
            fut_t = np.arange(t, hi_t + 1)
            pl.line(fut_t - t, d["Ts_true"][prof, fut_t], COL["gt"], 2, dashed=True)
            Tnow = d["Ts"][prof, t]
            for arr, col, th in ((phy[j], COL["phys"], 1), (off_raw[j], COL["raw"], 2), (ours[j], COL["ours"], 2)):
                pl.line(np.r_[0, kk], np.r_[Tnow, arr], col, th)
            cv2.line(cv, (nowx, pl.gy), (nowx, pl.gy + pl.gh), (130, 130, 130), 1)
            put(cv, "now", (nowx - 14, pl.gy + 12), 0.34, COL["dim"])
            for h, i in HZ.items():
                p_ = pl.P(kk[i], ours[j, i])
                cv2.drawMarker(cv, p_, COL["ours"], cv2.MARKER_DIAMOND, 10, 2)
                e = ours[j, i] - Ytrue[j, i]
                put(cv, f"+{h}s err {e:+.2f}", (min(p_[0] - 40, pl.gx + pl.gw - 110), pl.gy + pl.gh - 8 - 14 * list(HZ).index(h)),
                    0.34, COL["ours"])
            lg_ = [("measured Ts (input)", COL["meas"]), ("ground truth (revealed later)", COL["gt"]),
                   ("ECM-iTGRU + online LoRA", COL["ours"]), ("iTr+GRU raw signals, offline", COL["raw"]),
                   ("physics only (nominal)", COL["phys"])]
            for q, (n, col) in enumerate(lg_):
                put(cv, n, (pl.gx + 6, pl.gy + 14 + 15 * q), 0.34, col)
            # ---- current / voltage strip
            pc = Plot(cv, 425, 340, 843, 120, (-600, H), (-4.5, 8.5), "current (A): measured | known load plan     voltage (V, right)")
            pc.grid((-4, 0, 4, 8), "{:+.0f}")
            pc.line(past_t - t, d["I"][prof, past_t], COL["cur"], 1)
            pc.line(fut_t - t, d["I"][prof, fut_t], (40, 120, 150), 1, dashed=True)
            vv = d["V"][prof, past_t]
            pc.line(past_t - t, (vv - 2.8) / 1.6 * 13 - 4.5, (200, 120, 200), 1)
            put(cv, f"V {d['V'][prof, t]:.3f}", (pc.gx + pc.gw - 70, pc.gy + 12), 0.36, (200, 120, 200))
            # ---- running 300 s RMSE (only origins whose 300 s truth is already revealed)
            rev = np.where(t0s + H <= t)[0]
            pr = Plot(cv, 12, 470, 680, 220, (0, len(t0s)), (0, 1.5), "running RMSE of the 300 s forecast, truth revealed (degC)")
            pr.grid((0, 0.5, 1.0, 1.5), "{:.1f}")
            for arr, col, name, q in ((ours, COL["ours"], "ECM-iTGRU+LoRA", 0), (off_raw, COL["raw"], "raw iTr+GRU", 1),
                                      (phy, COL["phys"], "physics", 2)):
                if len(rev) > 1:
                    run = np.sqrt(np.cumsum((arr[rev, -1] - Ytrue[rev, -1]) ** 2) / np.arange(1, len(rev) + 1))
                    pr.line(rev, run, col, 2)
                    put(cv, f"{name}: {run[-1]:.2f}", (pr.gx + 10 + 190 * q, pr.gy + pr.gh + 14), 0.36, col)
            put(cv, f"LoRA updates on observed temps: {state['updates']}   |dW| {state['norm']:.2f}  (rank 4, base frozen)",
                (pr.gx + 6, pr.gy + 14), 0.34, COL["ours"])
            table(cv, 712, 490, S, a.chem)
            put(cv, "SYNTHETIC cells, loads and sensors; my re-implementation from the abstract of arXiv 2611.41213 - "
                    "not the authors' model or data", (12, 712), 0.36, COL["dim"])
            return cv

        online_lora(m_ecm, n_ecm, d, profs, ck["sd_k"], "load", a.seed, on_step=on_step)
        for f in frames:
            emit(f)
            if a.show:
                cv2.imshow("ECM-iTGRU", f)
                if cv2.waitKey(30) == 27:
                    return
        if label == "scene 2":
            still = frames[len(frames) // 2]
        e_o = ours[:, -1] - Ytrue[:, -1]
        e_r = off_raw[:, -1] - Ytrue[:, -1]
        info.append(dict(scene=label, profile=prof, cell=cell, rmse300_ours=float(np.sqrt(np.nanmean(e_o ** 2))),
                         rmse300_raw=float(np.sqrt(np.mean(e_r ** 2))),
                         rmse300_phys=float(np.sqrt(np.mean((phy[:, -1] - Ytrue[:, -1]) ** 2))), frames=len(frames)))
    if writer is not None:
        writer.close()
    imageio.mimsave(ROOT / a.out, gif, duration=0.2, loop=0)
    cv2.imwrite(str((ROOT / a.out).with_name("still.png")), still)
    json.dump(dict(info=info, rule="s1 rng 89 random cell first profile; s2 largest Ts range"),
              open(ROOT / "results/clips.json", "w"), indent=1)
    print(nfr[0], "frames", json.dumps(info))


if __name__ == "__main__":
    main()
