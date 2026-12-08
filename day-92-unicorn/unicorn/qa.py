"""Future-oriented question answering over the synthetic scenes: a toy DriveReason-4D.

UniCORN's DriveReason-4D (102,864 QA pairs on 854 nuScenes scenes) asks about the FUTURE from history-only input,
with perception categories Temporal Existence (TE), Status Evolution (SE), Temporal Comparison (TC) and a
multiple-choice Behavior category. Here each question is a short structured token sequence (the stand-in for
text; no free-form language, no chain-of-thought):

    [TYPE, TIME, CLASS, SECTOR, RING]
    TE   "In <TIME> s, will there be a <CLASS> in the <SECTOR> <RING> zone?"                      yes / no
    SE   "The <CLASS> now in the <SECTOR> <RING> zone: moving or stopped in <TIME> s?"           moving / stopped
    TC   "The <CLASS> now in the <SECTOR> <RING> zone: closer to us in <TIME> s than now?"        yes / no
    BEH  "The vehicle now in the <SECTOR> <RING> zone, next 2 s:"   straight / turn / stop / stationary

Zones: 8 sectors of 45 degrees around the ego (0 = front, counter-clockwise) x 2 rings (near < 10 m, far 10-24 m).
SE/TC/BEH refer to a UNIQUE object of that class whose centre is in the zone now (otherwise not asked).
The prompt for occupancy forecasting is the single task token OCC.
"""
from __future__ import annotations

import math

import numpy as np

from .sim import HALF, KIND_PED, KIND_VEH, T_FUT

TYPES = ["TE", "SE", "TC", "BEH"]
TIMES = ["T0.5", "T1.0", "T1.5", "T2.0"]
CLASSES = ["VEH", "PED", "ANY"]
SECTORS = [f"S{i}" for i in range(8)]
RINGS = ["NEAR", "FAR"]
VOCAB = ["PAD", "OCC"] + TYPES + TIMES + CLASSES + SECTORS + RINGS
TOK = {w: i for i, w in enumerate(VOCAB)}
QLEN = 5
ANSWERS = ["no", "yes", "moving", "stopped", "straight", "turn", "stop", "stationary"]
VALID = {"TE": [0, 1], "SE": [2, 3], "TC": [0, 1], "BEH": [4, 5, 6, 7]}
SECTOR_NAMES = ["front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right"]


def zone_of(x, y):
    """(sector, ring) of a point in the ego frame, or None outside the grid."""
    r = math.hypot(x, y)
    if r > HALF or abs(x) > HALF or abs(y) > HALF or r < 1e-6:
        return None
    ang = (math.degrees(math.atan2(y, x)) - 90 + 360 + 22.5) % 360        # 0 = front, counter-clockwise
    return int(ang // 45), 0 if r < 10 else 1


def zone_mask(sector, ring, G=48):
    """(G, G) bool mask of a zone (for TE answers and for visualisation)."""
    cx = (np.arange(G) + 0.5) - G / 2
    cy = G / 2 - (np.arange(G) + 0.5)
    X, Y = np.meshgrid(cx, cy)
    R = np.hypot(X, Y)
    ang = (np.degrees(np.arctan2(Y, X)) - 90 + 360 + 22.5) % 360
    sec = (ang // 45).astype(int)
    rg = np.where(R < 10, 0, 1)
    return (sec == sector) & (rg == ring) & (R <= HALF)


def encode(qtype, ti, cls, sector, ring):
    return np.array([TOK[qtype], TOK[TIMES[ti]], TOK[CLASSES[cls]], TOK[SECTORS[sector]], TOK[RINGS[ring]]], np.int64)


OCC_PROMPT = np.array([TOK["OCC"]] + [TOK["PAD"]] * (QLEN - 1), np.int64)


def _unique_objects(agents, kind):
    """Map zone -> agent index for zones holding exactly one agent (of `kind`) at t0."""
    seen = {}
    for i, (x, y, h, v, k) in enumerate(agents):
        if k != kind:
            continue
        z = zone_of(x, y)
        if z is None:
            continue
        seen.setdefault(z, []).append(i)
    return {z: v[0] for z, v in seen.items() if len(v) == 1}


def make_questions(sc_states, rng, sc=None, t0=0.0):
    """sc_states: frame_state() dicts at T_FUT (current + 4 future). Returns a list of (qtype, tokens, answer).
    One question per type when possible; answers balanced by rejection where cheap."""
    out = []
    cur = sc_states[0]["agents"]
    # ---- TE: random zone/time/class, try to balance yes/no
    want_yes = rng.random() < 0.5
    for _ in range(30):
        ti, cls = int(rng.integers(4)), int(rng.integers(3))
        sec, ring = int(rng.integers(8)), int(rng.integers(2))
        st = sc_states[ti + 1]
        m = zone_mask(sec, ring)
        if cls == 0:
            occ = st["cls"] == 1
        elif cls == 1:
            occ = st["cls"] == 2
        else:
            occ = st["gmo"]
        ans = int((occ & m).any())
        if ans == int(want_yes):
            break
    out.append(("TE", encode("TE", ti, cls, sec, ring), ans))
    # objects with a unique zone at t0 (vehicles and pedestrians)
    uv = _unique_objects(cur, KIND_VEH)
    up = _unique_objects(cur, KIND_PED)
    pool = [(z, i, 0) for z, i in uv.items()] + [(z, i, 1) for z, i in up.items()]
    # ---- SE: moving / stopped at a future time (balance)
    if pool:
        want_moving = rng.random() < 0.5
        for _ in range(12):
            (sec, ring), i, cls = pool[int(rng.integers(len(pool)))]
            ti = int(rng.integers(4))
            v = sc_states[ti + 1]["agents"][i][3]
            ans = 2 if v > 0.5 else 3
            if (ans == 2) == want_moving:
                break
        out.append(("SE", encode("SE", ti, cls, sec, ring), ans))
        # ---- TC: closer to the (current) ego position in T s than now?
        want_yes = rng.random() < 0.5
        for _ in range(12):
            (sec, ring), i, cls = pool[int(rng.integers(len(pool)))]
            ti = int(rng.integers(4))
            x0, y0 = cur[i][:2]
            x1, y1 = sc_states[ti + 1]["agents"][i][:2]
            d0, d1 = math.hypot(x0, y0), math.hypot(x1, y1)
            if abs(d1 - d0) < 0.3:                      # ambiguous: stationary objects are "no"
                ans = 0
            else:
                ans = int(d1 < d0)
            if ans == int(want_yes):
                break
        out.append(("TC", encode("TC", ti, cls, sec, ring), ans))
    # ---- BEH: vehicles only, horizon 2 s; rarer answer classes up-weighted (balance)
    if uv:
        by_ans = {}
        for (sec, ring), i in uv.items():
            hs = [s["agents"][i][2] for s in sc_states]
            vs = [s["agents"][i][3] for s in sc_states]
            dh = abs(np.unwrap(hs)[-1] - hs[0])
            if max(vs) < 0.5:
                ans = 7                                 # stationary
            elif vs[-1] < 0.5:
                ans = 6                                 # comes to a stop
            elif dh > math.radians(30):
                ans = 5                                 # turns
            else:
                ans = 4                                 # straight
            by_ans.setdefault(ans, []).append((sec, ring))
        keys = sorted(by_ans)
        w = np.array([{4: 1.0, 5: 4.0, 6: 4.0, 7: 0.6}[k] for k in keys])
        ans = keys[int(rng.choice(len(keys), p=w / w.sum()))]
        sec, ring = by_ans[ans][int(rng.integers(len(by_ans[ans])))]
        out.append(("BEH", encode("BEH", 3, 0, sec, ring), ans))
    return out


def describe(tokens, answer=None):
    """Human-readable question (for the simulation overlay)."""
    w = [VOCAB[t] for t in tokens]
    qt, tm, cl, se, rg = w
    t = tm[1:]
    zone = f"{SECTOR_NAMES[int(se[1:])]} {rg.lower()}"
    obj = {"VEH": "vehicle", "PED": "pedestrian", "ANY": "road user"}[cl]
    if qt == "TE":
        q = f"In {t} s, will there be a {obj} in the {zone} zone?"
    elif qt == "SE":
        q = f"The {obj} now in the {zone} zone: moving or stopped in {t} s?"
    elif qt == "TC":
        q = f"The {obj} now in the {zone} zone: closer to us in {t} s than now?"
    else:
        q = f"The vehicle now in the {zone} zone, next 2 s: straight / turn / stop / stationary?"
    return q if answer is None else f"{q}  ->  {ANSWERS[answer]}"
