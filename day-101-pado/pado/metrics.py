"""Panoptic-occupancy metrics on camera-visible voxels (my stand-ins for Occ3D's RayPQ / RayIoU).

* PQ per class: segments = instances (things: car, ped) or the whole class (stuff), restricted to visible voxels;
  a prediction matches a GT segment at IoU > 0.5. PQ = sum IoU(TP) / (TP + FP/2 + FN/2). PQ_th = mean over things,
  PQ = mean over all 6 classes.
* mIoU over the 6 non-empty classes, visible voxels, accumulated over the split.
* Detection mAP: BEV centre-distance matching at 0.5 / 1 / 2 m (nuScenes-style), GT objects with >= 1 visible voxel.
* Merges: predicted thing segments that hold >= 25 % of two or more GT instances (two parked cars fused into one).
* Agreement: share of predicted thing voxels inside a kept predicted box of the same class (box vs occupancy).
"""
from __future__ import annotations

import numpy as np

from .scenes import CENT, NC, THING

STUFF = (1, 2, 3, 4)


class PanopticMeter:
    def __init__(self):
        self.tp = np.zeros(NC)
        self.fp = np.zeros(NC)
        self.fn = np.zeros(NC)
        self.iou = np.zeros(NC)
        self.inter = np.zeros(NC)
        self.union = np.zeros(NC)
        self.merges = 0
        self.n_gt_inst = 0
        self.dets = {5: [], 6: []}                                        # (scene, x, y, score)
        self.gts = {5: [], 6: []}                                         # (scene, x, y)
        self.agree = [0, 0]
        self.scene = 0

    def add(self, sem_p, inst_p, sem_g, inst_g, vis, dets, boxes_g, n_obj, boxes_p=None):
        v = vis
        sp, sg = sem_p[v], sem_g[v]
        ip, ig = inst_p[v], inst_g[v]
        for c in range(1, NC):
            self.inter[c] += ((sp == c) & (sg == c)).sum()
            self.union[c] += ((sp == c) | (sg == c)).sum()
        for c in STUFF:
            a, b = sp == c, sg == c
            if a.sum() == 0 and b.sum() == 0:
                continue
            u = (a | b).sum()
            iou = (a & b).sum() / u if u else 0
            if iou > 0.5:
                self.tp[c] += 1
                self.iou[c] += iou
            else:
                self.fp[c] += a.sum() > 0
                self.fn[c] += b.sum() > 0
        for c in THING:
            gid = np.unique(ig[(sg == c) & (ig > 0)])
            pid = np.unique(ip[(sp == c) & (ip > 0)])
            matched_p = set()
            for g in gid:
                gm = (ig == g) & (sg == c)
                best, bi = 0.0, None
                for p in pid:
                    if p in matched_p:
                        continue
                    pm = (ip == p) & (sp == c)
                    inter = (gm & pm).sum()
                    if inter == 0:
                        continue
                    iou = inter / (gm | pm).sum()
                    if iou > best:
                        best, bi = iou, p
                if best > 0.5:
                    matched_p.add(bi)
                    self.tp[c] += 1
                    self.iou[c] += best
                else:
                    self.fn[c] += 1
            self.fp[c] += len(pid) - len(matched_p)
            # merges: a predicted segment covering >= 25 % of two or more GT instances of the class
            for p in pid:
                pm = (ip == p) & (sp == c)
                cover = 0
                for g in gid:
                    gm = (ig == g) & (sg == c)
                    if (gm & pm).sum() >= 0.25 * gm.sum():
                        cover += 1
                self.merges += cover >= 2
            self.n_gt_inst += len(gid)
        # detection
        vis_ids = set(np.unique(inst_g[vis & (inst_g > 0)]).tolist())
        for k in range(n_obj):
            if (k + 1) in vis_ids:
                self.gts[int(boxes_g[k, 7])].append((self.scene, boxes_g[k, 0], boxes_g[k, 1]))
        for x, y, c, s in dets:
            self.dets[c].append((self.scene, x, y, s))
        if boxes_p is not None:
            th = np.isin(sem_p, THING)
            if th.any():
                pts = CENT[th]
                cls = sem_p[th]
                inside = np.zeros(len(pts), bool)
                for (x, y, z, l, w, h, yaw, c) in boxes_p:
                    ca, sa = np.cos(yaw), np.sin(yaw)
                    dx, dy = pts[:, 0] - x, pts[:, 1] - y
                    a, b = ca * dx + sa * dy, -sa * dx + ca * dy
                    inside |= (np.abs(a) <= l / 2) & (np.abs(b) <= w / 2) & (np.abs(pts[:, 2] - z) <= h / 2) & (cls == c)
                self.agree[0] += inside.sum()
                self.agree[1] += len(pts)
        self.scene += 1

    def ap(self, c, thr):
        gts = self.gts[c]
        if not gts:
            return float("nan")
        by_scene = {}
        for s, x, y in gts:
            by_scene.setdefault(s, []).append([x, y, False])
        dets = sorted(self.dets[c], key=lambda d: -d[3])
        tp = np.zeros(len(dets))
        for i, (s, x, y, _) in enumerate(dets):
            best, bj = thr, None
            for j, g in enumerate(by_scene.get(s, [])):
                if g[2]:
                    continue
                d = np.hypot(g[0] - x, g[1] - y)
                if d < best:
                    best, bj = d, j
            if bj is not None:
                by_scene[s][bj][2] = True
                tp[i] = 1
        if len(dets) == 0:
            return 0.0
        ctp = np.cumsum(tp)
        rec = ctp / len(gts)
        prec = ctp / np.arange(1, len(dets) + 1)
        rs = np.linspace(0, 1, 101)
        return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in rs]))

    def summary(self):
        pq = np.where(self.tp + self.fp + self.fn > 0, self.iou / np.maximum(self.tp + 0.5 * self.fp + 0.5 * self.fn, 1e-9), np.nan)
        sq = np.where(self.tp > 0, self.iou / np.maximum(self.tp, 1), np.nan)
        rq = np.where(self.tp + self.fp + self.fn > 0, self.tp / np.maximum(self.tp + 0.5 * self.fp + 0.5 * self.fn, 1e-9), np.nan)
        iou = self.inter / np.maximum(self.union, 1)
        aps = {c: np.mean([self.ap(c, t) for t in (0.5, 1.0, 2.0)]) for c in (5, 6)}
        return dict(PQ=float(np.nanmean(pq[1:])), PQ_th=float(np.nanmean(pq[list(THING)])),
                    PQ_car=float(pq[5]), PQ_ped=float(pq[6]), SQ_th=float(np.nanmean(sq[list(THING)])),
                    RQ_th=float(np.nanmean(rq[list(THING)])), mIoU=float(iou[1:].mean()),
                    IoU={c: float(iou[c]) for c in range(1, NC)}, mAP=float(np.mean(list(aps.values()))),
                    AP_car=float(aps[5]), AP_ped=float(aps[6]),
                    merges_per100=100.0 * self.merges / max(self.n_gt_inst, 1),
                    agreement=float(self.agree[0] / self.agree[1]) if self.agree[1] else float("nan"))
