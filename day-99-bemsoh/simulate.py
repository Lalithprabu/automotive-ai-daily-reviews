"""Real-time synthetic "AI in action" clip (OpenCV): a BMS estimating state of health from partial charge windows.

Two cells, picked by rules fixed BEFORE rendering (not by how good the clip looks):
    1. in-distribution test cell whose BEM-SOH (seed 0) MAE is the MEDIAN of the 48 test cells
    2. shift set, cell 0 in index order (8-15 degC ambient, 6.5-8C protocol: never seen in training)
Each frame = one new measurement as the cell ages (every 6th cycle, subsampled to ~90 frames per cell).

Panels
    INPUT (top):    the partial charge window the model sees: voltage vs charged Ah (white) and its smoothed dV/dAh
                    (yellow; the bumps are the graphite steps); below it BEM-SOH's attention over the 32 encoder
                    steps (heat strip).
    SOH (bottom):   GROUND TRUTH SOH (white line), BEM-SOH estimates (cyan dots) with the CALIBRATED 90 % band
                    (filled) and the RAW evidential band (thin outline), LSTM estimates (orange dots), EOL line 80 %.
    Telemetry:      |error| (BEM vs LSTM), aleatoric vs epistemic std, running 90 % coverage raw vs calibrated,
                    held-out numbers.

    python simulate.py --out assets/bemsoh_simulation.gif --mp4 assets/bemsoh_simulation.mp4 [--show]
"""
from __future__ import annotations

import argparse
import json

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from bemsoh.cells import DAH
from bemsoh.models import IsotonicCalibrator, cdf, predictive, raw_interval
from evaluate import load
from train import ROOT, load_split, predict

W, HH, FPS = 1280, 720, 10
C = dict(txt=(235, 235, 235), dim=(150, 150, 150), hd=(120, 220, 255), bg=(22, 22, 22), panel=(70, 70, 70),
         gt=(255, 255, 255), bem=(255, 220, 0), lstm=(0, 150, 255), alea=(0, 210, 255), epi=(220, 120, 255),
         bad=(60, 60, 255), grid=(60, 60, 60), ok=(90, 230, 90))


def put(img, t, org, s=0.42, col=C["txt"], th=1):
    cv2.putText(img, t, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, s, col, th, cv2.LINE_AA)


class Axes:
    def __init__(self, img, x0, y0, w, h, xl, yl, title, pad=(40, 24, 10, 22)):
        self.img, self.xl, self.yl = img, xl, yl
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), C["panel"], 1)
        put(img, title, (x0 + 6, y0 + 15), 0.4)
        self.gx, self.gy = x0 + pad[0], y0 + pad[1]
        self.gw, self.gh = w - pad[0] - pad[2], h - pad[1] - pad[3]

    def P(self, x, y):
        fx = (np.asarray(x, float) - self.xl[0]) / (self.xl[1] - self.xl[0])
        fy = (np.clip(np.asarray(y, float), *self.yl) - self.yl[0]) / (self.yl[1] - self.yl[0])
        return (self.gx + fx * self.gw).astype(int), (self.gy + self.gh - fy * self.gh).astype(int)

    def yticks(self, ys, fmt="{:g}"):
        for y in ys:
            _, py = self.P(self.xl[0], y)
            cv2.line(self.img, (self.gx, int(py)), (self.gx + self.gw, int(py)), C["grid"], 1)
            put(self.img, fmt.format(y), (self.gx - 36, int(py) + 4), 0.32, C["dim"])

    def xticks(self, xs, fmt="{:g}"):
        for x in xs:
            px, _ = self.P(x, self.yl[0])
            put(self.img, fmt.format(x), (int(px) - 10, self.gy + self.gh + 15), 0.32, C["dim"])

    def line(self, x, y, col, th=1, dashed=False):
        px, py = self.P(x, y)
        for i in range(len(px) - 1):
            if dashed and i % 2:
                continue
            cv2.line(self.img, (int(px[i]), int(py[i])), (int(px[i + 1]), int(py[i + 1])), col, th, cv2.LINE_AA)

    def dots(self, x, y, col, r=2):
        px, py = self.P(x, y)
        for a, b in zip(px, py):
            cv2.circle(self.img, (int(a), int(b)), r, col, -1, cv2.LINE_AA)

    def band(self, x, lo, hi, col, alpha=0.3):
        if len(x) < 2:
            return
        px, plo = self.P(x, lo)
        _, phi = self.P(x, hi)
        poly = np.concatenate([np.stack([px, phi], 1), np.stack([px[::-1], plo[::-1]], 1)]).astype(np.int32)
        over = self.img.copy()
        cv2.fillPoly(over, [poly], col)
        cv2.addWeighted(over, alpha, self.img, 1 - alpha, 0, self.img)

    def hline(self, y, col, dashed=True):
        self.line([self.xl[0], self.xl[1]], [y, y], col, 1, False)


def cell_preds(split, data, cell, bem, lstm, cal):
    m = data[split]["cell"] == cell
    xn = data[split]["xn"][m]
    with torch.no_grad():
        ob = bem(torch.from_numpy(xn), return_attn=True)
    pb = predictive(ob, "evidential")
    pl = predictive(predict(lstm, xn), "point")
    lo, hi = raw_interval(pb, 0.9)
    clo, chi = cal.interval(pb, 0.9)
    return dict(x=data[split]["x"][m], y=data[split]["y"][m], cyc=data[split]["cycle"][m], bem=pb["mean"],
                lstm=pl["mean"], lo=lo, hi=hi, clo=clo, chi=chi, alea=pb["alea_std"], epi=pb["epi_std"],
                attn=ob["attn"].numpy(), sig_v=data[split]["sig_v"][m], soc0=data[split]["soc0"][m])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/bemsoh_simulation.gif")
    ap.add_argument("--mp4", default="")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    data = {s: load_split(s) for s in ("cal", "test", "shift")}
    bem, lstm = load("bem_evid", 0), load("lstm", 0)
    cal = IsotonicCalibrator().fit(cdf(predictive(predict(bem, data["cal"]["xn"]), "evidential"), data["cal"]["y"]))
    # ------------------------------------------------ cell choice (rules fixed before rendering)
    pt = predictive(predict(bem, data["test"]["xn"]), "evidential")
    cells = np.unique(data["test"]["cell"])
    maes = np.array([np.abs(pt["mean"] - data["test"]["y"])[data["test"]["cell"] == c].mean() for c in cells])
    med_cell = int(cells[np.argsort(maes)[len(maes) // 2]])
    d = np.load(ROOT / "data/fleet.npz")
    scenes = [("in-distribution test cell (median-error cell of 48)", "test", med_cell,
               f"{d['id_crate'][med_cell]:.1f}C fast charge, {d['id_tamb'][med_cell]:.0f} degC ambient"),
              ("SHIFT: cold + faster charging than any training cell (cell 0)", "shift", 0,
               f"{d['shift_crate'][0]:.1f}C fast charge, {d['shift_tamb'][0]:.0f} degC ambient")]
    S = json.load(open(ROOT / "results/summary.json")) if (ROOT / "results/summary.json").exists() else None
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
                cv2.imshow("BEM-SOH", f)
                cv2.waitKey(1000 // FPS)

    title = np.full((HH, W, 3), 22, np.uint8)
    put(title, "Day 99 - BEM-SOH: battery state of health WITH an honest error bar", (210, 230), 0.8, C["txt"], 2)
    put(title, "multi-scale conv -> bidirectional Mamba -> attention pooling -> evidential head -> isotonic calibration", (150, 280), 0.55, C["hd"])
    put(title, "input: one partial charge window (V, I, T, Ah). Cyan = BEM-SOH with its calibrated 90 % band. Orange = LSTM, no band.", (90, 320), 0.5, C["dim"])
    put(title, "2 cells picked by fixed rules before rendering: median-error test cell, and shift-set cell 0", (190, 370), 0.5, C["lstm"])
    put(title, "SYNTHETIC LFP fleet - toy re-implementation of arXiv 2612.17076 from its abstract, not the authors' model or data", (110, 410), 0.48, C["dim"])
    emit(title, 15)

    for si, (stitle, split, cell, cond) in enumerate(scenes):
        P = cell_preds(split, data, cell, bem, lstm, cal)
        n = len(P["y"])
        frames = np.unique(np.linspace(0, n - 1, min(n, 90)).astype(int))
        cmax = P["cyc"][-1] * 1.04
        ylo = float(min(77, max(55, np.floor(min(P["bem"].min(), np.percentile(P["clo"], 2))) - 1)))
        emax = float(max(4, np.ceil(np.percentile(np.abs(np.r_[P["bem"] - P["y"], P["lstm"] - P["y"]]), 98))))
        smax = float(max(2, np.ceil(np.percentile(np.r_[P["alea"], P["epi"]], 98))))
        covr, covc = [], []
        info[split] = dict(cell=cell, condition=cond, windows=int(n), eol_cycle=int(P["cyc"][-1]),
                           mae_bem=float(np.abs(P["bem"] - P["y"]).mean()), mae_lstm=float(np.abs(P["lstm"] - P["y"]).mean()),
                           picp_raw=float(((P["y"] >= P["lo"]) & (P["y"] <= P["hi"])).mean()),
                           picp_cal=float(((P["y"] >= P["clo"]) & (P["y"] <= P["chi"])).mean()),
                           mpiw_raw=float((P["hi"] - P["lo"]).mean()), mpiw_cal=float((P["chi"] - P["clo"]).mean()),
                           epi_med=float(np.median(P["epi"])), alea_med=float(np.median(P["alea"])))
        for fi, k in enumerate(frames):
            img = np.full((HH, W, 3), 22, np.uint8)
            put(img, f"Day 99 - BEM-SOH (toy)   cell {si + 1}/2: {stitle}", (12, 24), 0.55, C["hd"])
            put(img, f"{cond}   cycle {P['cyc'][k]}   window {k + 1}/{n}   (one measurement every 6 cycles)", (12, 44), 0.4, C["dim"])
            # ---------------- INPUT panel
            x = P["x"][k]
            ax = Axes(img, 10, 56, 880, 230, (0, DAH), (3.05, 3.45),
                      f"INPUT: partial charge window   start SOC {100 * P['soc0'][k]:.0f} %   {x[0, 1] / 1.1:.1f}C   "
                      f"sensor noise {1e3 * P['sig_v'][k]:.1f} mV   temp rise {x[-1, 2] - x[0, 2]:.1f} K", pad=(44, 24, 10, 40))
            ax.yticks((3.1, 3.2, 3.3, 3.4), "{:.1f}")
            ax.xticks((0, 0.1, 0.2, 0.3, 0.4, 0.5), "{:.1f}")
            put(img, "charged Ah", (ax.gx + ax.gw - 70, ax.gy + ax.gh + 15), 0.32, C["dim"])
            put(img, "V", (16, ax.gy + 10), 0.35, C["dim"])
            ax.line(x[:, 3], x[:, 0], C["gt"], 2)
            # smoothed dV/dAh, drawn in the lower part of the panel: its peaks are the graphite steps (the SOH cue)
            vs = np.convolve(x[:, 0], np.ones(9) / 9, mode="same")
            dv = np.gradient(vs, x[:, 3])[6:-6]
            dvn = 3.06 + 0.10 * np.clip(dv / 1.2, 0, 1)
            ax.line(x[6:-6, 3], dvn, C["alea"], 1)
            put(img, "white = cell voltage (V)   yellow = smoothed dV/dAh: its peaks are the graphite steps, which slide left as capacity fades",
                (ax.gx + 6, ax.gy + 14), 0.36, C["dim"])
            # attention strip
            att = P["attn"][k]
            att = att / max(att.max(), 1e-9)
            ys = ax.gy + ax.gh + 20
            for j, w in enumerate(att):
                xa = int(ax.gx + j / len(att) * ax.gw)
                xb = int(ax.gx + (j + 1) / len(att) * ax.gw)
                col = tuple(int(c * (0.15 + 0.85 * w)) for c in C["bem"])
                cv2.rectangle(img, (xa, ys), (xb - 1, ys + 10), col, -1)
            put(img, "attn", (14, ys + 9), 0.32, C["dim"])
            # ---------------- SOH panel
            sx = Axes(img, 10, 296, 880, 340, (0, cmax), (ylo, 101), "SOH over the cell's life (%)", pad=(44, 24, 10, 26))
            sx.yticks([v for v in range(60, 101, 5 if ylo > 70 else 10) if v >= ylo])
            sx.xticks(np.linspace(0, cmax, 6).round(-1))
            sx.hline(80, C["bad"])
            put(img, "EOL 80 %", (sx.gx + sx.gw - 70, int(sx.P(0, 80)[1]) - 5), 0.35, C["bad"])
            sl = slice(0, k + 1)
            sx.band(P["cyc"][sl], P["clo"][sl], P["chi"][sl], C["bem"], 0.28)
            sx.line(P["cyc"][sl], P["lo"][sl], (150, 130, 0), 1, dashed=True)
            sx.line(P["cyc"][sl], P["hi"][sl], (150, 130, 0), 1, dashed=True)
            sx.line(P["cyc"][sl], P["y"][sl], C["gt"], 2)
            sx.dots(P["cyc"][sl], P["lstm"][sl], C["lstm"], 2)
            sx.dots(P["cyc"][sl], P["bem"][sl], C["bem"], 2)
            px, py = sx.P(P["cyc"][k], P["bem"][k])
            cv2.circle(img, (int(px), int(py)), 6, C["bem"], 2, cv2.LINE_AA)
            inside = P["clo"][k] <= P["y"][k] <= P["chi"][k]
            put(img, f"truth {P['y'][k]:.2f} %   BEM-SOH {P['bem'][k]:.2f} % [{P['clo'][k]:.2f}, {P['chi'][k]:.2f}]   LSTM {P['lstm'][k]:.2f} %",
                (sx.gx + 180, sx.gy - 8), 0.42, C["txt"])
            put(img, "inside band" if inside else "OUTSIDE band", (sx.gx + 720, sx.gy - 8), 0.42, C["ok"] if inside else C["bad"], 2 if not inside else 1)
            # ---------------- telemetry
            covr.append(P["lo"][k] <= P["y"][k] <= P["hi"][k])
            covc.append(inside)
            cx = P["cyc"][frames[:fi + 1]]
            ix = frames[:fi + 1]
            t1 = Axes(img, 905, 56, 365, 150, (0, cmax), (0, emax), "|error| (SOH %)")
            t1.yticks(np.linspace(0, emax, 5).round(1))
            t1.line(cx, np.abs(P["lstm"][ix] - P["y"][ix]), C["lstm"], 1)
            t1.line(cx, np.abs(P["bem"][ix] - P["y"][ix]), C["bem"], 2)
            t2 = Axes(img, 905, 214, 365, 150, (0, cmax), (0, smax), "BEM-SOH std (SOH %)")
            t2.yticks(np.linspace(0, smax, 5).round(1), "{:.1f}")
            t2.line(cx, P["alea"][ix], C["alea"], 2)
            t2.line(cx, P["epi"][ix], C["epi"], 2)
            put(img, "yellow = aleatoric   magenta = epistemic", (t2.gx + 120, t2.gy - 9), 0.32, C["dim"])
            t3 = Axes(img, 905, 372, 365, 150, (0, cmax), (0.0, 1.0), "running 90 % coverage")
            t3.yticks((0.0, 0.5, 0.9, 1.0), "{:.1f}")
            t3.line([0, cmax], [0.9, 0.9], C["dim"], 1, dashed=True)
            run = np.arange(1, len(covr) + 1)
            t3.line(cx, np.cumsum(covr) / run, (150, 130, 0), 1)
            t3.line(cx, np.cumsum(covc) / run, C["bem"], 2)
            put(img, f"raw {100 * np.mean(covr):.0f} % (dashed band)   calibrated {100 * np.mean(covc):.0f} %", (t3.gx + 150, t3.gy - 9), 0.32, C["dim"])
            if S:
                tb, tl = S["test"]["bem_evid"], S["test"]["lstm"]
                sh = S["shift"]["bem_evid"]
                put(img, "held-out: 48 test cells, 3 seeds", (908, 548), 0.36, C["hd"])
                Ls = [f"MAE: BEM-SOH {tb['mae']:.2f} %  vs  LSTM {tl['mae']:.2f} %",
                      f"90 % band: raw {100 * tb['picp_raw']:.0f} % cover, {tb['mpiw_raw']:.2f} wide",
                      f"calibrated {100 * tb['picp_cal']:.0f} % cover, {tb['mpiw_cal']:.2f} wide",
                      f"shift cells: MAE {sh['mae']:.2f} %, calibrated cover {100 * sh['picp_cal']:.0f} %"]
                for j, s in enumerate(Ls):
                    put(img, s, (908, 566 + 17 * j), 0.35)
            put(img, "white = ground-truth SOH   cyan dots = BEM-SOH   filled cyan = calibrated 90 % band   dashed = raw evidential band   "
                     "orange dots = LSTM (no band)", (12, 662), 0.36, C["dim"])
            put(img, "SYNTHETIC LFP/graphite fleet, toy of arXiv 2612.17076 (abstract only)", (12, 682), 0.34, C["dim"])
            emit(img, keep=(fi % 2 == 0))
            if fi == int(len(frames) * 0.75):
                stills[f"still_{split}"] = img.copy()
        emit(img, 12)
    if writer is not None:
        writer.close()
    imageio.mimsave(ROOT / a.out, gif, duration=1000 / (FPS / 2), loop=0)
    for kk, v in stills.items():
        cv2.imwrite(str(ROOT / f"assets/{kk}.png"), v)
    json.dump(info, open(ROOT / "results/clip.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
