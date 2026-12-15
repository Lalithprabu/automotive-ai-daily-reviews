"""Synthetic street scenes for a toy camera-based 3D panoptic occupancy task.

World frame: ego at the origin, x forward, y left, z up. Voxel grid 64 x 64 x 8 at 0.5 m
(x, y in [-16, 16) m, z in [0, 4) m). Index order of every grid: [ix, iy, iz].

Classes (Occ3D-like, reduced):
    0 empty, 1 road, 2 sidewalk, 3 building, 4 vegetation, 5 car (thing), 6 pedestrian (thing)
Layer iz = 0 is the ground (road or sidewalk). Objects stand on it (iz >= 1).

Four pinhole cameras (front / left / back / right, 90 deg horizontal FOV, 96 x 40 px, 2.0 m high,
pitched 10 deg down) see the scene by ray casting. The network only gets the four RGB images.
Everything here is my construction; it is not Occ3D-nuScenes.
"""
from __future__ import annotations

import math

import numpy as np

VOX = 0.5
NX, NY, NZ = 64, 64, 8
XMIN, YMIN = -16.0, -16.0
CLASSES = ["empty", "road", "sidewalk", "building", "vegetation", "car", "pedestrian"]
NC = len(CLASSES)
THING = (5, 6)
IMG_W, IMG_H = 96, 40
N_CAM = 4
CAM_H = 2.0
PITCH = math.radians(-10.0)
CAM_YAWS = [0.0, math.pi / 2, math.pi, -math.pi / 2]            # front, left, back, right
FX = (IMG_W / 2) / math.tan(math.radians(45.0))                  # 48 px
FY = FX
CX, CY = (IMG_W - 1) / 2, (IMG_H - 1) / 2
T_MAX, T_STEP = 26.0, 0.1
MAX_OBJ = 16


# ------------------------------------------------------------------------------------------- cameras
def cam_rot(yaw: float, pitch: float = PITCH) -> np.ndarray:
    """Rotation camera(forward, left, up) -> world."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])        # pitch about the left axis (neg = down)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry


ROTS = np.stack([cam_rot(y) for y in CAM_YAWS]).astype(np.float32)   # (4, 3, 3)
CAM_POS = np.array([0.0, 0.0, CAM_H], dtype=np.float32)


def pixel_rays() -> np.ndarray:
    """(4, H, W, 3) unit ray directions in the world frame."""
    u, v = np.meshgrid(np.arange(IMG_W), np.arange(IMG_H))
    d = np.stack([np.ones_like(u, dtype=np.float64), -(u - CX) / FX, -(v - CY) / FY], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.einsum("cij,hwj->chwi", ROTS, d).astype(np.float32)


RAYS = pixel_rays()


def voxel_centres() -> np.ndarray:
    ix, iy, iz = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
    return np.stack([XMIN + (ix + 0.5) * VOX, YMIN + (iy + 0.5) * VOX, (iz + 0.5) * VOX], -1).astype(np.float32)


def project(points: np.ndarray):
    """points (..., 3) world -> per camera (4, ..., 2) pixel (u, v), depth (4, ...) euclidean, valid mask."""
    r = points - CAM_POS
    c = np.einsum("cji,...j->c...i", ROTS, r)                     # world -> camera (R^T r)
    f = c[..., 0]
    ok = f > 0.1
    fs = np.where(ok, f, 1.0)
    u = CX - FX * c[..., 1] / fs
    v = CY - FY * c[..., 2] / fs
    ok &= (u >= -0.5) & (u <= IMG_W - 0.5) & (v >= -0.5) & (v <= IMG_H - 0.5)
    return np.stack([u, v], -1), np.linalg.norm(r, axis=-1)[None].repeat(N_CAM, 0), ok


# ------------------------------------------------------------------------------------------- scene
def _fill_rect(grid, x0, x1, y0, y1, z0, z1, val):
    i0, i1 = int(np.clip((x0 - XMIN) / VOX, 0, NX)), int(np.clip((x1 - XMIN) / VOX, 0, NX))
    j0, j1 = int(np.clip((y0 - YMIN) / VOX, 0, NY)), int(np.clip((y1 - YMIN) / VOX, 0, NY))
    grid[i0:i1, j0:j1, z0:z1] = val
    return (slice(i0, i1), slice(j0, j1), slice(z0, z1))


CENT = voxel_centres()


def _box_mask(x, y, l, w, yaw, z0, z1):
    dx, dy = CENT[:, :, 0, 0] - x, CENT[:, :, 0, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = c * dx + s * dy, -s * dx + c * dy
    m2 = (np.abs(a) <= l / 2) & (np.abs(b) <= w / 2)
    if not m2.any():                                              # tiny objects: nearest voxel column
        i, j = int((x - XMIN) / VOX), int((y - YMIN) / VOX)
        if 0 <= i < NX and 0 <= j < NY:
            m2[i, j] = True
    m = np.zeros((NX, NY, NZ), bool)
    m[:, :, z0:z1] = m2[:, :, None]
    return m


def make_scene(rng: np.random.Generator):
    sem = np.zeros((NX, NY, NZ), np.uint8)
    inst = np.zeros((NX, NY, NZ), np.uint8)                       # thing instance ids 1..N
    col = np.zeros((NX, NY, NZ, 3), np.float32)
    # ---- ground: sidewalk everywhere, then roads
    sem[:, :, 0] = 2
    road_w = rng.uniform(7.0, 11.0)
    yc = rng.uniform(-(road_w / 2 - 1.8), road_w / 2 - 1.8)
    _fill_rect(sem, -99, 99, yc - road_w / 2, yc + road_w / 2, 0, 1, 1)
    roads = [("x", yc, road_w)]
    if rng.random() < 0.45:
        cw = rng.uniform(7.0, 10.0)
        xc = rng.uniform(-11, 11)
        _fill_rect(sem, xc - cw / 2, xc + cw / 2, -99, 99, 0, 1, 1)
        roads.append(("y", xc, cw))
    sw = rng.uniform(2.0, 3.5)
    road2d = sem[:, :, 0] == 1
    # ---- buildings along the x road, outside the sidewalk, avoiding the cross road
    for side in (+1, -1):
        edge = yc + side * (road_w / 2 + sw + rng.uniform(0, 1.0))
        x = -16.0 + rng.uniform(-3, 2)
        while x < 16:
            L = rng.uniform(4, 10)
            if rng.random() < 0.8:
                h = int(rng.integers(5, 9))
                y0, y1 = (edge, 99) if side > 0 else (-99, edge)
                tmp = np.zeros_like(sem)
                _fill_rect(tmp, x, x + L, y0, y1, 1, h, 3)
                tmp[road2d[:, :, None].repeat(NZ, 2)] = 0
                cross_free = tmp == 3
                if len(roads) > 1:                                # keep sidewalk around the cross road
                    xc, cw = roads[1][1], roads[1][2]
                    _ = _fill_rect(cross_free, xc - cw / 2 - sw, xc + cw / 2 + sw, -99, 99, 0, NZ, False)
                sem[cross_free] = 3
                base = rng.uniform(90, 200, 3)
                col[cross_free] = base
            x += L + rng.uniform(0, 4)
    # ---- trees on the sidewalks
    side_cells = np.argwhere((sem[:, :, 0] == 2) & (sem[:, :, 1] == 0))
    for _ in range(int(rng.integers(0, 5))):
        if len(side_cells) == 0:
            break
        i, j = side_cells[rng.integers(len(side_cells))]
        if sem[i, j, 1:].any():
            continue
        sem[i, j, 1:4] = 4
        r = int(rng.integers(1, 3))
        crown = np.zeros((NX, NY, NZ), bool)
        crown[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1, 4:7] = True
        crown &= sem == 0
        sem[crown] = 4
        col[(sem == 4) & (col.sum(-1) == 0)] = rng.uniform([20, 90, 20], [70, 150, 60])
    # ---- cars and pedestrians
    objs = []
    free = lambda m: not (sem[m] != 0).any()

    def add(cls, x, y, l, w, yaw, z1):
        if abs(x) < 3.2 and abs(y) < 1.8:                         # ego vehicle footprint
            return False
        if len(objs) >= MAX_OBJ:
            return False
        m = _box_mask(x, y, l, w, yaw, 1, z1)
        if not m.any() or not free(m):
            return False
        sem[m] = cls
        inst[m] = len(objs) + 1
        objs.append([x, y, z1 * VOX / 2 + VOX / 2, l, w, (z1 - 1) * VOX, yaw, cls])
        if cls == 5:
            paint = rng.uniform(30, 230, 3)
            col[m] = paint
            col[m & (np.arange(NZ)[None, None] == 3)] = paint * 0.45 + 60   # darker "window" row on top
        else:
            col[m] = rng.uniform(40, 220, 3)
        return True

    lane_dirs = [(0.0, yc + o) for o in (-road_w / 4, road_w / 4)]
    # moving / queued traffic on the x road
    for _ in range(int(rng.integers(1, 5))):
        _, ly = lane_dirs[rng.integers(2)]
        add(5, rng.uniform(-14, 14), ly + rng.normal(0, 0.3), rng.uniform(4.2, 4.8), rng.uniform(1.8, 2.0),
            (0.0 if ly > yc else math.pi) + rng.normal(0, 0.08), 4)
    # parked rows (tight gaps: the hard case for bottom-up instance grouping)
    if rng.random() < 0.7:
        side = rng.choice([-1, 1])
        py = yc + side * (road_w / 2 - 1.1)
        x = rng.uniform(-15, -6)
        for _ in range(int(rng.integers(2, 5))):
            l = rng.uniform(4.2, 4.8)
            add(5, x + l / 2, py + rng.normal(0, 0.1), l, rng.uniform(1.8, 2.0), rng.normal(0, 0.04), 4)
            x += l + rng.uniform(0.3, 1.5)
    if len(roads) > 1:
        xc, cw = roads[1][1], roads[1][2]
        for _ in range(int(rng.integers(0, 3))):
            add(5, xc + rng.choice([-1, 1]) * cw / 4 + rng.normal(0, 0.3), rng.uniform(-14, 14), rng.uniform(4.2, 4.8),
                rng.uniform(1.8, 2.0), math.pi / 2 * rng.choice([-1, 1]) + rng.normal(0, 0.08), 4)
    # pedestrians: singles and small groups on sidewalks / crossing
    side_cells = np.argwhere((sem[:, :, 0] == 2) & ~(sem[:, :, 1:] != 0).any(-1))
    for _ in range(int(rng.integers(0, 4))):
        if rng.random() < 0.7 and len(side_cells):
            i, j = side_cells[rng.integers(len(side_cells))]
            x, y = XMIN + (i + 0.5) * VOX, YMIN + (j + 0.5) * VOX
        else:
            x, y = rng.uniform(-12, 12), yc + rng.uniform(-road_w / 2, road_w / 2)
        n = int(rng.integers(1, 4))
        d = rng.uniform(0, 2 * math.pi)
        for k in range(n):
            gap = rng.uniform(0.9, 1.4)
            add(6, x + k * gap * math.cos(d), y + k * gap * math.sin(d), 0.6, 0.6, d, 4)
    boxes = np.zeros((MAX_OBJ, 8), np.float32)
    if objs:
        boxes[:len(objs)] = np.array(objs, np.float32)
    # ---- ground colours
    g = sem[:, :, 0]
    col[:, :, 0][g == 1] = [70, 70, 76]
    col[:, :, 0][g == 2] = [150, 142, 128]
    # lane markings: dashed white centre line of the x road
    iy_c = int((yc - YMIN) / VOX)
    if 0 <= iy_c < NY:
        dash = (np.arange(NX) // 4) % 2 == 0
        col[dash & (g[:, iy_c] == 1), iy_c, 0] = [230, 230, 230]
    col *= rng.uniform(0.9, 1.1, (NX, NY, NZ, 1))                  # per-voxel texture
    return dict(sem=sem, inst=inst, col=np.clip(col, 0, 255).astype(np.uint8), boxes=boxes, n_obj=len(objs))


# ------------------------------------------------------------------------------------------- render
TS = np.arange(0.3, T_MAX, T_STEP, dtype=np.float32)


def render(scene, rng: np.random.Generator | None = None):
    """Ray-cast the 4 cameras. Returns imgs (4, H, W, 3) uint8, depth (4, H, W) m, visible (NX, NY, NZ) bool
    (voxels a ray passed through or hit: the camera-visibility mask, as in Occ3D's mask_camera)."""
    sem, col = scene["sem"], scene["col"]
    d = RAYS.reshape(-1, 3)                                        # (R, 3)
    p = CAM_POS[None, None] + TS[None, :, None] * d[:, None]       # (R, T, 3)
    ix = np.floor((p[..., 0] - XMIN) / VOX).astype(np.int32)
    iy = np.floor((p[..., 1] - YMIN) / VOX).astype(np.int32)
    iz = np.floor(p[..., 2] / VOX).astype(np.int32)
    inside = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (iz >= 0) & (iz < NZ)
    ixc, iyc, izc = np.clip(ix, 0, NX - 1), np.clip(iy, 0, NY - 1), np.clip(iz, 0, NZ - 1)
    occ = inside & (sem[ixc, iyc, izc] > 0)
    far_ground = ~inside & (p[..., 2] < VOX)                       # ground plane outside the grid
    stop = occ | far_ground
    hit = stop.any(1)
    k = np.where(hit, stop.argmax(1), len(TS) - 1)
    R = np.arange(len(d))
    hx, hy, hz = ixc[R, k], iyc[R, k], izc[R, k]
    is_vox = occ[R, k]
    rgb = np.empty((len(d), 3), np.float32)
    sky = np.array([135, 180, 230], np.float32) * (1 - 0.3 * np.clip(d[:, 2:3] * 3, 0, 1))
    rgb[:] = sky
    rgb[hit & ~is_vox] = [105, 105, 105]
    vc = col[hx, hy, hz].astype(np.float32)
    # face shading from which index changed on entry
    kp = np.maximum(k - 1, 0)
    face = np.where(ix[R, k] != ix[R, kp], 0.82, np.where(iy[R, k] != iy[R, kp], 0.68, 1.0))
    rgb[is_vox] = vc[is_vox] * face[is_vox, None]
    t = TS[k]
    rgb *= np.clip(1.0 - 0.018 * t, 0.5, 1.0)[:, None]
    if rng is not None:
        rgb += rng.normal(0, 6, rgb.shape)
    imgs = np.clip(rgb, 0, 255).astype(np.uint8).reshape(N_CAM, IMG_H, IMG_W, 3)
    depth = np.where(hit, t, T_MAX).reshape(N_CAM, IMG_H, IMG_W).astype(np.float32)
    # visibility: every in-grid sample up to and including the hit sample
    upto = TS[None, :] <= t[:, None]
    vm = inside & upto
    visible = np.zeros((NX, NY, NZ), bool)
    visible[ix[vm], iy[vm], iz[vm]] = True
    return imgs, depth, visible


def scene_tags(scene) -> dict:
    """Scene-level tags for slicing results: tight parked pair (two cars with gap < 0.8 m), ped group."""
    b = scene["boxes"][: scene["n_obj"]]
    cars = b[b[:, 7] == 5]
    peds = b[b[:, 7] == 6]
    tight = False
    for i in range(len(cars)):
        for j in range(i + 1, len(cars)):
            dx, dy = abs(cars[i, 0] - cars[j, 0]), abs(cars[i, 1] - cars[j, 1])
            if dy < 1.0 and dx - (cars[i, 3] + cars[j, 3]) / 2 < 0.8:
                tight = True
    group = False
    for i in range(len(peds)):
        for j in range(i + 1, len(peds)):
            if np.hypot(*(peds[i, :2] - peds[j, :2])) < 1.5:
                group = True
    return dict(tight_cars=tight, ped_group=group)


def build_split(n: int, seed: int):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ["imgs", "sem", "inst", "vis", "boxes", "n_obj", "tight", "group"]}
    for _ in range(n):
        s = make_scene(rng)
        imgs, _, vis = render(s, rng)
        tg = scene_tags(s)
        out["imgs"].append(imgs)
        out["sem"].append(s["sem"])
        out["inst"].append(s["inst"])
        out["vis"].append(vis)
        out["boxes"].append(s["boxes"])
        out["n_obj"].append(s["n_obj"])
        out["tight"].append(tg["tight_cars"])
        out["group"].append(tg["ped_group"])
    return {k: np.stack(v) if k not in ("n_obj", "tight", "group") else np.array(v) for k, v in out.items()}
