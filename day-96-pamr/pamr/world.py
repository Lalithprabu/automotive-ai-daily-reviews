"""Synthetic two-agent unprotected-intersection world (10 Hz) for a toy PAMR study.

Geometry (metres, box centre at the origin, conflict zone = the junction box |x| < 7, |y| < 7):
    agent 0 ("A")  northbound on x = +1.75;  agent 1 ("B") eastbound on y = -1.75.
    each agent goes STRAIGHT (50 %), turns LEFT (25 %, radius 8.75 m, <= 6.5 m/s) or RIGHT (25 %, radius 5.25 m,
    <= 5 m/s). 3 x 3 path combinations x 2 orders = 18 joint outcomes for a K = 6 predictor to cover.
Every path crosses the box, so "who enters the box first" is the PRECEDENCE relation of the scene.

Behaviour (my construction):
    * cruise speed v0 ~ U(8, 13) m/s, start distance to the box edge d0 ~ U(28, 60) m, OU acceleration noise
    * who goes first: free-flow arrival gap delta = tB - tA plus a HIDDEN driver term theta ~ N(0, 0.7 s):
      A goes first iff delta + theta > 0. Near delta = 0 the outcome is a coin flip from the history's point of view
    * the yielder starts braking only when it is d_dec ~ U(12, 30) m from the box (before that the history carries no
      order cue), stops ~1.5 m before the box and goes when the leader has cleared it (+2 m), accelerating at 2 m/s^2
    * 30 % of agents (either role) also do a mild "cautious" slowdown near the box: braking is not a perfect yield cue
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.1
T_EP = 120                # 12 s episodes
H_OBS = 20                # 2 s of history (21 points incl. the current one)
H_PRED = 40               # 4 s horizon
BOX = 7.0                 # half-size of the conflict box
LANE = 1.75
FEAT = 4                  # x, y, vx, vy per agent per step


# ---------------------------------------------------------------------------------------------------- geometry
STRAIGHT, LEFT, RIGHT = 0, 1, 2
R_LEFT, R_RIGHT = BOX + LANE, BOX - LANE                              # 8.75 m, 5.25 m
L_IN_BOX = np.array([2 * BOX, 0.5 * math.pi * R_LEFT, 0.5 * math.pi * R_RIGHT])
V_TURN = np.array([99.0, 6.5, 5.0])                                   # approach speed cap per manoeuvre
P_IN = np.array([[LANE, -BOX], [-BOX, -LANE]])                        # where each agent enters the box
H_IN = np.array([[0.0, 1.0], [1.0, 0.0]])                             # its heading there (A north, B east)


def path_xy(agent: int, s: np.ndarray, d0: np.ndarray, man: np.ndarray) -> np.ndarray:
    """Arc length s along an agent's path (s = d0 at the box edge), manoeuvre man (0 straight, 1 left, 2 right),
    all broadcastable -> (..., 2) positions. Turns are quarter circles inside the box, then straight lines."""
    u = np.asarray(s - d0, float)
    man = np.broadcast_to(man, u.shape)
    p, h = P_IN[agent], H_IN[agent]
    n_l = np.array([-h[1], h[0]])                                       # left normal
    sign = np.where(man == RIGHT, -1.0, 1.0)[..., None]
    R = np.where(man == LEFT, R_LEFT, R_RIGHT)[..., None]
    nrm = sign * n_l                                                    # normal towards the turn centre
    c = p + R * nrm
    phi = np.clip(u / R[..., 0], 0, math.pi / 2)[..., None]
    arc = c + R * (-nrm * np.cos(phi) + h * np.sin(phi))
    past = (u - np.where(man == LEFT, L_IN_BOX[1], L_IN_BOX[2]))[..., None]
    after = c + R * h + nrm * past                                      # straight on after the quarter turn
    turn_xy = np.where(past > 0, after, arc)
    straight = p + h * u[..., None]
    out = np.where((u[..., None] <= 0) | (man[..., None] == STRAIGHT), straight, turn_xy)
    return out


def in_box(xy: np.ndarray) -> np.ndarray:
    return (np.abs(xy[..., 0]) < BOX) & (np.abs(xy[..., 1]) < BOX)


# ---------------------------------------------------------------------------------------------------- simulator
def simulate(n: int, rng: np.random.Generator) -> dict:
    """Vectorised over n episodes. Returns positions (n, 2, T+1, 2), speeds, ground-truth roles and scene params."""
    v0 = rng.uniform(8, 13, (n, 2))
    d0 = rng.uniform(28, 60, (n, 2))
    man = rng.choice(3, (n, 2), p=[0.5, 0.25, 0.25])
    lbox = L_IN_BOX[man]
    vt = np.minimum(V_TURN[man], v0)
    # free-flow arrival times (turners approach the box at their turn speed over the last ~25 m)
    t_ff = (d0 - 25) / v0 + 25 / (0.5 * (v0 + vt))
    delta = t_ff[:, 1] - t_ff[:, 0]                                    # > 0: A would arrive first
    theta = rng.normal(0, 0.7, n)
    a_first = (delta + theta) > 0
    leader = np.where(a_first, 0, 1)
    d_dec = rng.uniform(12, 30, n)
    cautious = rng.random((n, 2)) < 0.3
    s = np.zeros((n, 2))
    v = v0.copy()
    noise = np.zeros((n, 2))
    S = np.zeros((n, 2, T_EP + 1))
    V = np.zeros((n, 2, T_EP + 1))
    V[:, :, 0] = v
    released = np.zeros(n, bool)
    idx = np.arange(n)
    for t in range(T_EP):
        noise = 0.9 * noise + rng.normal(0, 0.12, (n, 2))
        dist = d0 - s                                                   # distance to the box edge
        a = 0.6 * (v0 - v) + noise                                      # cruise tracking
        # turner speed cap before / inside the box
        cap = np.where((dist < 25) & (s < d0 + lbox), vt, 99.0)
        # cautious slowdown 8-25 m before the box
        cz = cautious & (dist > 8) & (dist < 25)
        cap = np.where(cz, np.minimum(cap, 0.75 * v0), cap)
        a = np.where(v > cap, np.maximum(-(v - cap) / 1.5, -3.0), a)
        # yielder
        yl = 1 - leader
        lead_clear = s[idx, leader] > d0[idx, leader] + lbox[idx, leader] + 2.0
        released |= lead_clear
        ys, yv, yd = s[idx, yl], v[idx, yl], d0[idx, yl] - 1.5
        braking = (~released) & ((d0[idx, yl] - ys) < d_dec)
        a_y = -yv ** 2 / (2 * np.maximum(yd - ys, 0.3))
        a_y = np.clip(a_y, -7.0, 0.0)
        cur = a[idx, yl]
        a[idx, yl] = np.where(braking, np.minimum(a_y, cur), np.where(released, np.minimum(cur, 2.0), cur))
        stop_here = braking & (ys >= yd - 0.05)
        a[idx[stop_here], yl[stop_here]] = -v[idx[stop_here], yl[stop_here]] / DT
        a = np.clip(a, -8.0, 2.5)
        v = np.maximum(v + a * DT, 0.0)
        s = s + v * DT
        S[:, :, t + 1] = s
        V[:, :, t + 1] = v
    P = np.stack([path_xy(a, S[:, a], d0[:, a, None], man[:, a, None]) for a in range(2)], 1)
    return dict(P=P.astype(np.float32), S=S, V=V, d0=d0, v0=v0, man=man, delta=delta, theta=theta,
                a_first=a_first)


# ---------------------------------------------------------------------------------------------------- precedence
def entry_times(fut: np.ndarray) -> np.ndarray:
    """fut (..., 2 agents, K steps, 2) -> first step index (1-based) inside the box, inf if never. (..., 2)."""
    inside = in_box(fut)
    k = inside.shape[-1]
    first = np.where(inside.any(-1), inside.argmax(-1) + 1, np.inf)
    return first.astype(np.float64)


def order_of(fut: np.ndarray) -> np.ndarray:
    """Precedence class of a joint future: 0 = A enters the box first, 1 = B first, 2 = neither within the horizon."""
    e = entry_times(fut)
    ea, eb = e[..., 0], e[..., 1]
    return np.where(np.isinf(ea) & np.isinf(eb), 2, np.where(ea <= eb, 0, 1)).astype(np.int64)


# ---------------------------------------------------------------------------------------------------- dataset
def features(P: np.ndarray, t0: int) -> np.ndarray:
    """P (2, T+1, 2) -> (2, H_OBS+1, 4) history features in the box frame (scaled)."""
    h = P[:, t0 - H_OBS: t0 + 1]
    vel = np.diff(P[:, t0 - H_OBS - 1: t0 + 1], axis=1) / DT          # needs t0 > H_OBS (windows start at H_OBS+1)
    return np.concatenate([h / 50.0, vel / 15.0], -1).astype(np.float32)


def make_windows(ep: dict, stride: int = 2) -> dict:
    """All windows where neither agent has entered the box at t0 and the 4 s future is inside the episode."""
    P = ep["P"]
    X, Y, C, O, E, T0, CON = [], [], [], [], [], [], []
    for i in range(P.shape[0]):
        inside = in_box(P[i])                                           # (2, T+1)
        for t0 in range(H_OBS + 1, T_EP - H_PRED + 1, stride):
            if inside[:, : t0 + 1].any():
                break
            fut = P[i, :, t0 + 1: t0 + 1 + H_PRED]
            X.append(features(P[i], t0))
            Y.append(fut - P[i, :, t0, None])                           # displacements from the current position
            C.append(P[i, :, t0])
            O.append(order_of(fut))
            E.append(i)
            T0.append(t0)
            CON.append(abs(ep["delta"][i]) < 1.0)
    return dict(X=np.stack(X), Y=np.stack(Y).astype(np.float32), C=np.stack(C).astype(np.float32),
                O=np.array(O), ep=np.array(E), t0=np.array(T0), contested=np.array(CON))
