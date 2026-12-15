"""'AI in action' clip: python simulate.py [--out assets/pado_simulation.gif] [--mp4 ...] [--show]

Three test scenes are picked by rules fixed before rendering (see SIMULATION_SCRIPT.md) and animated: every car
drives along its heading (3 m/s), pedestrians walk (1.2 m/s), the four cameras re-render each 0.1 s frame and three
trained models (seed 0) run on every frame:
    PaDO (full)           cyan boxes
    separate decoding     orange boxes (late fusion)
    bottom-up occupancy   no boxes (centre heatmap + offsets)
Layout: top = the four camera images (the network's only input) with PaDO's 3D boxes projected onto them; middle =
bird's-eye panoptic maps (ground truth | PaDO | separate | bottom-up), instance colours follow the matched ground
truth, magenta = a predicted instance that matches nothing (false positive or two objects fused); bottom = the front
camera re-rendered from each panoptic volume (ground truth vs PaDO vs bottom-up), and per-frame telemetry.
"""
import argparse
import json
import math
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from pado.metrics import PanopticMeter
from pado.models import PanopticOcc, panoptic
from pado.scenes import (CAM_POS, CENT, IMG_H, IMG_W, NX, NY, NZ, VOX, XMIN, YMIN, _box_mask, make_scene, project,
                         render, scene_tags)
from train import load

W, H = 1280, 720
BG = (22, 24, 28)
STUFF_COL = {1: (76, 70, 70), 2: (128, 142, 150), 3: (80, 120, 180), 4: (40, 140, 40)}       # BGR
FP_COL = (255, 0, 255)
CYAN, ORANGE, WHITE, GREY = (255, 230, 0), (0, 150, 255), (255, 255, 255), (150, 150, 150)
GREEN = (90, 210, 90)
UNASSIGNED = (40, 90, 120)                                            # thing voxel, no instance
FONT = cv2.FONT_HERSHEY_SIMPLEX


def inst_colour(k):
    h = ((k * 0.618034) % 1.0) * 0.72                                 # skip purple/magenta (reserved for no-match)
    hsv = np.uint8([[[int(h * 179), 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def txt(img, s, x, y, col=WHITE, sc=0.45, th=1):
    cv2.putText(img, s, (x, y), FONT, sc, col, th, cv2.LINE_AA)


# ------------------------------------------------------------------------------------------ scenes
def replay(seed, j):
    """Re-create scene j of a split (same RNG stream as build_split) with its colour grid."""
    rng = np.random.default_rng(seed)
    for _ in range(j):
        s = make_scene(rng)
        render(s, rng)
    s = make_scene(rng)
    render(s, rng)
    return s


def objects_of(s):
    objs = []
    for k in range(s["n_obj"]):
        x, y, z, l, w, h, yaw, c = s["boxes"][k]
        m = s["inst"] == k + 1
        paint = s["col"][m & (np.arange(NZ)[None, None] < 3)].reshape(-1, 3).mean(0)
        objs.append(dict(x=x, y=y, l=l, w=w, yaw=yaw, cls=int(c), paint=paint, v=3.0 if c == 5 else 1.2))
    return objs


def rasterise(base, objs):
    sem, col = base["sem"].copy(), base["col"].copy()
    inst = np.zeros_like(sem)
    boxes = np.zeros((16, 8), np.float32)
    n = 0
    for o in objs:
        m = _box_mask(o["x"], o["y"], o["l"], o["w"], o["yaw"], 1, 4)
        if not m.any() or (sem[m] != 0).any():
            continue
        sem[m] = o["cls"]
        inst[m] = n + 1
        col[m] = o["paint"]
        if o["cls"] == 5:
            col[m & (np.arange(NZ)[None, None] == 3)] = o["paint"] * 0.45 + 60
        boxes[n] = [o["x"], o["y"], 1.25, o["l"], o["w"], 1.5, o["yaw"], o["cls"]]
        n += 1
    return dict(sem=sem, inst=inst, col=col, boxes=boxes, n_obj=n)


def step(base, objs, dt=0.1):
    for o in objs:
        nx, ny = o["x"] + o["v"] * dt * math.cos(o["yaw"]), o["y"] + o["v"] * dt * math.sin(o["yaw"])
        m = _box_mask(nx, ny, o["l"], o["w"], o["yaw"], 1, 4)
        blocked = (base["sem"][m] != 0).any() or (abs(nx) < 6.5 and abs(ny) < 2.2 and abs(nx) < abs(o["x"]))   # stop short of the ego car
        if not blocked:
            o["x"], o["y"] = nx, ny


# ------------------------------------------------------------------------------------------ drawing
def bev_image(sem, inst, colours, boxes=None, box_col=None, scale=4):
    img = np.zeros((NX, NY, 3), np.uint8)
    top = np.zeros((NX, NY), np.int64)
    tid = np.zeros((NX, NY), np.int64)
    for z in range(NZ):
        occ = sem[:, :, z] > 0
        top = np.where(occ, sem[:, :, z], top)
        tid = np.where(occ & (inst[:, :, z] > 0), inst[:, :, z], tid)
    for c, bgr in STUFF_COL.items():
        img[top == c] = bgr
    img[np.isin(top, (5, 6)) & (tid == 0)] = UNASSIGNED
    for k in np.unique(tid[tid > 0]):
        img[tid == k] = colours.get(int(k), FP_COL)
    img = img[::-1, ::-1]                                              # x forward = up, y left = left
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if boxes is not None:
        for (x, y, z, l, w, h, yaw, c) in boxes:
            pts = box_corners_2d(x, y, l, w, yaw)
            pix = np.stack([(NY - (p[1] - YMIN) / VOX) * scale for p in pts]), np.stack(
                [(NX - (p[0] - XMIN) / VOX) * scale for p in pts])
            poly = np.stack([pix[0], pix[1]], 1).astype(np.int32)
            cv2.polylines(img, [poly], True, box_col, 1, cv2.LINE_AA)
    cx, cy = NY // 2 * scale, NX // 2 * scale
    cv2.rectangle(img, (cx - 4, cy - 9), (cx + 4, cy + 9), WHITE, -1)  # ego
    return img


def box_corners_2d(x, y, l, w, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]


EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def draw_boxes_on_cams(cams, boxes, col, scale=3, th=1):
    for (x, y, z, l, w, h, yaw, c) in boxes:
        base = box_corners_2d(x, y, l, w, yaw)
        pts = np.array([[px, py, z - h / 2] for px, py in base] + [[px, py, z + h / 2] for px, py in base], np.float32)
        uv, _, ok = project(pts)
        for ci in range(4):
            if ok[ci].sum() < 4:
                continue
            for a, b in EDGES:
                if ok[ci, a] and ok[ci, b]:
                    pa = (int(uv[ci, a, 0] * scale), int(uv[ci, a, 1] * scale))
                    pb = (int(uv[ci, b, 0] * scale), int(uv[ci, b, 1] * scale))
                    cv2.line(cams[ci], pa, pb, col, th, cv2.LINE_AA)


def render_volume(sem, inst, colours):
    """Render a panoptic volume from the front camera with flat colours (what the model 'believes')."""
    col = np.zeros(sem.shape + (3,), np.uint8)
    for c, bgr in STUFF_COL.items():
        col[sem == c] = bgr[::-1]
    for k in np.unique(inst[inst > 0]):
        col[inst == k] = colours.get(int(k), FP_COL)[::-1]
    imgs, _, _ = render(dict(sem=sem, col=col))
    return imgs[0][:, :, ::-1]                                         # BGR front view


def match_colours(gt_inst, gt_sem, p_inst, p_sem, vis):
    """Pred instance id -> colour of the GT instance it matches at IoU > 0.5 (else magenta)."""
    out = {}
    for p in np.unique(p_inst[p_inst > 0]):
        pm = (p_inst == p) & vis
        best, bk = 0, None
        for g in np.unique(gt_inst[pm & (gt_inst > 0)]):
            gm = (gt_inst == g) & vis
            iou = (gm & pm).sum() / max((gm | pm).sum(), 1)
            if iou > best:
                best, bk = iou, g
        out[int(p)] = inst_colour(int(bk)) if best > 0.5 else FP_COL
    return out


def frame_pq(r, sc, vis):
    m = PanopticMeter()
    m.add(r["sem"], r["inst"], sc["sem"], sc["inst"], vis, r["dets"], sc["boxes"], sc["n_obj"], r["boxes"])
    s = m.summary()
    return s["PQ_th"], m.merges


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="assets/pado_simulation.gif")
    ap.add_argument("--mp4", default="assets/pado_simulation.mp4")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    names = [("pado", "PaDO"), ("separate", "Separate + late fusion"), ("occ_center", "Bottom-up occupancy")]
    models, thr = {}, {}
    for v, _ in names:
        m = PanopticOcc(v)
        m.load_state_dict(torch.load(f"results/ckpt/{v}_s0.pt"))
        models[v] = m.eval()
        thr[v] = json.load(open(f"results/eval_{v}_s0.json"))["thr"]
    clip = json.load(open("results/clip.json"))
    frames = []
    title = np.full((H, W, 3), BG, np.uint8)
    txt(title, "Day 101 - PaDO: detection + occupancy queries that talk to each other", 60, 200, WHITE, 0.9, 2)
    txt(title, "Camera-only 3D panoptic occupancy: 4 RGB cameras -> 64 x 64 x 8 voxels (0.5 m), each car / pedestrian", 60, 260, CYAN, 0.55)
    txt(title, "its own instance. Detection queries and occupancy queries update each other; interaction tokens feed", 60, 285, CYAN, 0.55)
    txt(title, "the shared context back into the image features; an alignment loss ties boxes to voxels.", 60, 310, CYAN, 0.55)
    txt(title, "cyan = PaDO, orange = separate decoding + late fusion, bottom-up = occupancy + centre offsets.", 60, 350, GREY, 0.55)
    txt(title, "Magenta = a predicted instance that matches no single real object; brown = car/ped voxels with no instance.", 60, 375, GREY, 0.55)
    txt(title, "3 test scenes picked by fixed rules, including PaDO's worst scene. Objects move at constant speed.", 60, 415, ORANGE, 0.55)
    txt(title, "SYNTHETIC street world, toy re-implementation of arXiv 2612.16394 from its abstract - not Occ3D-nuScenes.", 60, 470, GREY, 0.5)
    frames += [title] * 15
    for si, sel in enumerate(clip["scenes"]):
        base0 = replay(303, sel["index"])
        objs = objects_of(base0)
        base = dict(base0)
        base["sem"] = np.where(np.isin(base0["sem"], (5, 6)), 0, base0["sem"]).astype(np.uint8)
        base["col"] = np.where(np.isin(base0["sem"], (5, 6))[..., None], 0, base0["col"]).astype(np.uint8)
        rng = np.random.default_rng(si)
        hist = {v: [] for v, _ in names}
        for f in range(a.frames):
            sc = rasterise(base, objs)
            imgs, _, vis = render(sc, rng)
            x = torch.as_tensor(imgs[None]).permute(0, 1, 4, 2, 3).float() / 255 - 0.5
            res = {}
            with torch.no_grad():
                for v, _ in names:
                    res[v] = panoptic(models[v], models[v](x), thr[v])[0]
            canvas = np.full((H, W, 3), BG, np.uint8)
            txt(canvas, f"Scene {si + 1}/3 - {sel['label']}   (test scene {sel['index']}, t = {f * 0.1:.1f} s)", 20, 24, WHITE, 0.55, 1)
            # --- cameras with projected boxes
            cams = [cv2.resize(im[:, :, ::-1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST).copy() for im in imgs]
            gtb = [tuple(b) for b in sc["boxes"][:sc["n_obj"]]]
            draw_boxes_on_cams(cams, gtb, WHITE, th=1)
            if res["pado"]["boxes"]:
                draw_boxes_on_cams(cams, res["pado"]["boxes"], CYAN, th=2)
            for ci, (cam, nm) in enumerate(zip(cams, ["FRONT", "LEFT", "BACK", "RIGHT"])):
                x0 = 20 + ci * 312
                canvas[40:160, x0:x0 + 288] = cam
                txt(canvas, nm, x0 + 4, 54, WHITE, 0.4)
            txt(canvas, "INPUT: 4 cameras (all the network sees). 3D boxes: white = ground truth, cyan = PaDO", 20, 176, GREY, 0.42)
            # --- BEV panels
            gcols = {int(k): inst_colour(int(k)) for k in np.unique(sc["inst"][sc["inst"] > 0])}
            panels = [("GROUND TRUTH", bev_image(sc["sem"], sc["inst"], gcols, gtb, WHITE), WHITE)]
            for v, nm in names:
                r = res[v]
                cols = match_colours(sc["inst"], sc["sem"], r["inst"], r["sem"], vis)
                bc = {"pado": CYAN, "separate": ORANGE, "occ_center": GREEN}[v]
                panels.append((nm.upper(), bev_image(r["sem"], r["inst"], cols, r["boxes"], bc), bc))
                pq, mg = frame_pq(r, sc, vis)
                hist[v].append(pq)
                r["cols"], r["pq"], r["mg"] = cols, pq, mg
            for pi, (nm, im, c) in enumerate(panels):
                x0 = 20 + pi * 272
                canvas[200:456, x0:x0 + 256] = im
                txt(canvas, nm, x0, 194, c, 0.42)
                if pi > 0:
                    r = res[names[pi - 1][0]]
                    txt(canvas, f"PQ things {r['pq'] * 100:.0f}   fused {r['mg']}", x0, 472, c, 0.42)
            txt(canvas, "Bird's-eye map (top voxel per column). Colour = matched instance, magenta = matches no single object, brown = car/ped voxel left without an instance.", 20, 490, GREY, 0.4)
            # --- re-rendered beliefs (front camera)
            views = [("GT volume", render_volume(sc["sem"], sc["inst"], gcols), WHITE),
                     ("PaDO volume", render_volume(res["pado"]["sem"], res["pado"]["inst"], res["pado"]["cols"]), CYAN),
                     ("bottom-up volume", render_volume(res["occ_center"]["sem"], res["occ_center"]["inst"], res["occ_center"]["cols"]), GREEN)]
            for vi, (nm, im, c) in enumerate(views):
                x0 = 20 + vi * 300
                canvas[515:635, x0:x0 + 288] = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                txt(canvas, nm + " seen from the FRONT camera", x0, 509, c, 0.4)
            # --- telemetry: PQ over time
            gx0, gy0, gw, gh = 920, 520, 340, 115
            cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (60, 60, 60), 1)
            txt(canvas, "per-frame PQ (things), 0-100 (noisy: few objects)", gx0, gy0 - 6, GREY, 0.4)
            for li, (v, c, nm) in enumerate((("pado", CYAN, "PaDO"), ("separate", ORANGE, "separate"), ("occ_center", GREEN, "bottom-up"))):
                txt(canvas, nm, gx0 + 8 + li * 90, gy0 + gh + 16, c, 0.4)
                ys = hist[v]
                pts = [(gx0 + int(i * gw / (a.frames - 1)), gy0 + gh - int(np.nan_to_num(p) * gh)) for i, p in enumerate(ys)]
                if len(pts) > 1:
                    cv2.polylines(canvas, [np.array(pts, np.int32)], False, c, 2, cv2.LINE_AA)
            hold = clip["headline"]
            txt(canvas, "Held-out test (1,000 scenes, mean of seeds):", 20, 660, WHITE, 0.45)
            txt(canvas, hold, 20, 682, CYAN, 0.45)
            txt(canvas, "SYNTHETIC world, toy model - not Occ3D-nuScenes numbers", 20, 706, GREY, 0.4)
            if f == 0:
                txt(canvas, sel["note"], 560, 24, ORANGE, 0.45)
            frames.append(canvas)
            if a.show:
                cv2.imshow("PaDO", canvas)
                cv2.waitKey(1)
            step(base, objs)
        frames += [frames[-1]] * 8
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    rgb = [f[:, :, ::-1] for f in frames]
    if a.mp4:
        imageio.mimsave(a.mp4, rgb, fps=10, codec="libx264", quality=8, macro_block_size=1)
    small = [cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA) for f in rgb]
    imageio.mimsave(a.out, small[::2], duration=0.2, loop=0)
    for i, k in enumerate([20, 15 + a.frames + 8 + 20, 15 + 2 * (a.frames + 8) + 20]):
        cv2.imwrite(f"assets/still_scene{i + 1}.png", frames[min(k, len(frames) - 1)])
    print("frames", len(frames))


if __name__ == "__main__":
    main()
