"""Synthetic signalised 4-way intersection (my construction; the ProMo-CoOp abstract names no dataset).

Canonical frame = the SOUTH approach: vehicles drive north (+y) toward a stop line at y = STOP_Y = -12 m. The
intersection box is |x|, |y| <= 12. Right-hand traffic, 2 inbound lanes per arm:
    inner lane x = 1.75  -> straight (65%) or LEFT  turn  (arc centre (-12, -12), r 13.75, exits west at y = +1.75)
    outer lane x = 5.25  -> straight (65%) or RIGHT turn  (arc centre (+12, -12), r  6.75, exits east at y = -5.25)
The other three arms are the same picture rotated by 90/180/270 degrees (approach a: rotate a*90 deg CCW, a = 0 S,
1 E, 2 N, 3 W). Each vehicle's data are stored in ITS OWN canonical frame, so the models only ever see "south".

Longitudinal control: IDM toward min(desired speed, curve-speed limit ahead), following the leader in the same
lane, and treating a red stop line as a stopped virtual leader when it can stop at <= 4.5 m/s^2 (dilemma zone:
otherwise it proceeds). RUNNERS (6% of vehicles) ignore red lights. Lateral: an Ornstein-Uhlenbeck offset from the
lane centre (sigma 0.25 m). Signals: 24 s cycle, N-S green 0-10 s, all-red 10-12 s, E-W green 12-22 s, all-red.
Recorded at 5 Hz (DT = 0.2 s); the HISTORY positions carry 0.08 m measurement noise, the FUTURE is clean.
"""
from __future__ import annotations

import math

import numpy as np

SIM_DT = 0.1
DT = 0.2                    # recording / prediction step
T_HIST = 10                 # 2 s of history (incl. the current point)
T_FUT = 15                  # 3 s ahead
STOP_Y = -12.0
BOX = 12.0
LANES = (1.75, 5.25)
SPAWN_Y = -80.0
CYCLE, GREEN = 24.0, 10.0
P_RUNNER = 0.06
CAR_L = 4.6
BEH = ("straight", "left", "right")


def rot(a):
    """Rotation matrix for approach a (CCW a*90 deg): canonical -> world."""
    c, s = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
    return np.array([[c, -s], [s, c]])


class Path:
    """Arc-length parametrised centre line in the canonical frame, sampled every 0.1 m."""

    def __init__(self, lane, beh, length=150.0):
        xl = LANES[lane]
        pts = []
        s_stop = STOP_Y - SPAWN_Y                         # 68 m of straight approach
        ds = 0.1
        if beh == "straight":
            for s in np.arange(0, length, ds):
                pts.append((xl, SPAWN_Y + s))
            self.curve = None
        elif beh == "left":
            c, r = np.array([-BOX, STOP_Y]), BOX + xl     # quarter circle (1.75,-12) -> (-12, 1.75)
            pts += [(xl, SPAWN_Y + s) for s in np.arange(0, s_stop, ds)]
            pts += [tuple(c + r * np.array([math.cos(t), math.sin(t)])) for t in np.arange(0, math.pi / 2, ds / r)]
            pts += [(-BOX - s, xl) for s in np.arange(0, length - len(pts) * ds, ds)]
            self.curve = (s_stop, s_stop + r * math.pi / 2, r)
        else:                                             # right: (5.25,-12) -> (12,-5.25)
            c, r = np.array([BOX, STOP_Y]), BOX - xl
            pts += [(xl, SPAWN_Y + s) for s in np.arange(0, s_stop, ds)]
            pts += [tuple(c + r * np.array([math.cos(math.pi - t), math.sin(math.pi - t)]))
                    for t in np.arange(0, math.pi / 2, ds / r)]
            pts += [(BOX + s, -xl) for s in np.arange(0, length - len(pts) * ds, ds)]
            self.curve = (s_stop, s_stop + r * math.pi / 2, r)
        self.p = np.array(pts, float)
        d = np.diff(self.p, axis=0)
        self.h = np.arctan2(d[:, 1], d[:, 0])
        self.h = np.append(self.h, self.h[-1])
        self.ds = ds
        self.s_stop = s_stop
        self.L = (len(self.p) - 1) * ds

    def at(self, s):
        i = min(int(s / self.ds), len(self.p) - 2)
        f = s / self.ds - i
        return self.p[i] * (1 - f) + self.p[i + 1] * f, self.h[i]

    def v_allowed(self, s, b=2.0, a_lat=2.5):
        """Speed limit from the curve ahead (decelerate at b before entering it)."""
        if self.curve is None:
            return 99.0
        s0, s1, r = self.curve
        vc = math.sqrt(a_lat * r)
        if s > s1:
            return 99.0
        if s >= s0:
            return vc
        return math.sqrt(vc * vc + 2 * b * (s0 - s))


def light(approach, t, offset):
    """-> (is_red, time_to_change) for this approach.  N-S = approaches 0, 2; E-W = 1, 3."""
    ph = (t + offset) % CYCLE
    if approach % 2 == 1:
        ph = (ph - CYCLE / 2) % CYCLE
    if ph < GREEN:
        return 0, GREEN - ph
    return 1, CYCLE - ph


class Vehicle:
    __slots__ = ("id", "a", "lane", "beh", "path", "s", "v", "v0", "runner", "lat", "rec", "stopping")

    def __init__(self, vid, a, lane, beh, v0, runner, rng):
        self.id, self.a, self.lane, self.beh = vid, a, lane, beh
        self.path = Path(lane, beh)
        self.s, self.v0, self.runner = 0.0, v0, runner
        self.v = v0 * rng.uniform(0.8, 1.0)
        self.lat = rng.normal(0, 0.25)
        self.rec = []           # 5 Hz records
        self.stopping = False


def idm(v, v0, gap, dv, a_max=2.0, b=2.5, s0=2.0, T=1.2):
    s_star = s0 + max(0.0, v * T + v * dv / (2 * math.sqrt(a_max * b)))
    return a_max * (1 - (v / max(v0, 0.1)) ** 4 - (s_star / max(gap, 0.1)) ** 2)


def simulate(seed, duration=1800.0, rate=1 / 7.0, record_every=2):
    """Run the intersection. Returns a list of finished vehicles (each with .rec) plus the light offset.
    rec rows: [t, x, y, heading, v, is_red, ttc, gap, lead_v, s] in the canonical frame (clean x, y)."""
    rng = np.random.default_rng(seed)
    offset = rng.uniform(0, CYCLE)
    veh, done, vid = [], [], 0
    n_steps = int(duration / SIM_DT)
    for k in range(n_steps):
        t = k * SIM_DT
        # spawn
        for a in range(4):
            for lane in (0, 1):
                if rng.random() < rate * SIM_DT:
                    last = [v for v in veh if v.a == a and v.lane == lane]
                    if last and min(v.s for v in last) < 18:
                        continue
                    beh = "straight" if rng.random() < 0.65 else ("left" if lane == 0 else "right")
                    veh.append(Vehicle(vid, a, lane, beh, rng.uniform(9.0, 15.0), rng.random() < P_RUNNER, rng))
                    vid += 1
        # leaders: same approach and lane, ahead on the shared straight approach (until the vehicle exits the box)
        groups = {}
        for v in veh:
            groups.setdefault((v.a, v.lane), []).append(v)
        lead = {}
        for g in groups.values():
            g.sort(key=lambda q: q.s)
            for i, v in enumerate(g):
                lead[v.id] = None
                for w in g[i + 1:]:
                    if w.s < v.path.s_stop + 24:      # leader still on / in the box along a shared stretch
                        lead[v.id] = w
                        break
        for v in veh:
            red, ttc = light(v.a, t, offset)
            v0 = min(v.v0, v.path.v_allowed(v.s))
            gap, dv, lv = 999.0, 0.0, v.v0
            L = lead[v.id]
            if L is not None:
                gap, dv, lv = L.s - v.s - CAR_L, v.v - L.v, L.v
            d_line = v.path.s_stop - v.s
            if red and not v.runner and d_line > -0.5:
                need = v.v * v.v / (2 * max(d_line, 0.1))
                if v.stopping or need <= 4.5:
                    v.stopping = True
                    if d_line < gap:
                        gap, dv = max(d_line + 1.5, 0.05), v.v
            if not red:
                v.stopping = False
            acc = float(np.clip(idm(v.v, v0, gap, dv), -6.0, 2.5))
            v.v = max(0.0, v.v + acc * SIM_DT)
            v.s += v.v * SIM_DT
            v.lat += -v.lat / 3.0 * SIM_DT + 0.25 * math.sqrt(2 / 3.0 * SIM_DT) * rng.normal()
            if k % record_every == 0:
                p, h = v.path.at(v.s)
                n = np.array([-math.sin(h), math.cos(h)])
                q = p + v.lat * n
                v.rec.append([t, q[0], q[1], h, v.v, red, ttc, min(gap, 50.0), lv, v.s])
        keep = []
        for v in veh:
            (done if v.s > v.path.L - 5 else keep).append(v)
        veh = keep
    return done, offset


def windows(vehicles, rng, stride=2, hist_noise=0.08):
    """Cut (history, future, conditioning) windows from finished vehicles.
    Returns dict of arrays:
      hist (N, T_HIST, 2) noisy canonical positions, fut (N, T_FUT, 2) clean,
      cond (N, 4) = [is_red, ttc, gap, lead_v] at the current step,
      meta (N, 5) = [runner, behaviour id, approach, vehicle id, current step index]."""
    H, Fu, C, M = [], [], [], []
    for v in vehicles:
        r = np.array(v.rec)
        if len(r) < T_HIST + T_FUT:
            continue
        noisy = r[:, 1:3] + rng.normal(0, hist_noise, (len(r), 2))
        for i in range(T_HIST - 1, len(r) - T_FUT, stride):
            if r[i, 2] > 30 or r[i, 1] < -30 or r[i, 1] > 30:     # keep the approach and the box, not far exits
                continue
            H.append(noisy[i - T_HIST + 1:i + 1])
            Fu.append(r[i + 1:i + 1 + T_FUT, 1:3])
            C.append(r[i, 5:9])
            M.append([v.runner, BEH.index(v.beh), v.a, v.id, i])
    return dict(hist=np.array(H, np.float32), fut=np.array(Fu, np.float32), cond=np.array(C, np.float32),
                meta=np.array(M, np.int64))


def features(hist, cond):
    """Model input h (N, 24): current noisy position (2), the 9 earlier history points relative to it (18),
    is_red, ttc / 10, gap / 50, lead_v / 15.  Shared by every model (and by the GMM's conditioning block)."""
    x0 = hist[:, -1]
    rel = (hist[:, :-1] - x0[:, None]).reshape(len(hist), -1)
    c = np.stack([cond[:, 0], np.minimum(cond[:, 1], 14) / 10, cond[:, 2] / 50, cond[:, 3] / 15], 1)
    return np.concatenate([x0, rel, c], 1).astype(np.float32)


def stop_constraint(hist, cond, margin=0.0):
    """The traffic rule as an STL spec, phi_stop = G_[0, T_green] ( y_t <= STOP_Y ), stated on the FUTURE
    displacements f_t = p_t - p_0 (relative to the noisy current position).  Active only if the light is red NOW
    and the vehicle is still at least 1 m before the line.
    Returns (active (N,), u (N, T_FUT)) with u = bound on f_y per step (+inf where the window has ended)."""
    y0 = hist[:, -1, 1]
    active = (cond[:, 0] > 0.5) & (y0 < STOP_Y - 1.0)
    steps = np.arange(1, T_FUT + 1) * DT
    inwin = steps[None, :] <= cond[:, 1:2]                     # red still on at that step
    u = np.where(inwin, (STOP_Y - margin - y0)[:, None], np.inf).astype(np.float32)
    u[~active] = np.inf
    return active, u
