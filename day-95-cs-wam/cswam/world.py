"""Synthetic longitudinal driving world for a toy CS-WAM (vectorised over N parallel environments, numpy).

Ego frame of reference: x forward along the lane (m), y lateral (m, ego lane centre = 0, adjacent lane = +3.5).

Agents per environment
    car 0  LEAD in the ego lane, follows a piecewise-constant random acceleration schedule
    car 1  ADJACENT-lane car; with some probability it CUTS IN (moves laterally to y = 0) at a random time

Regimes (the "distribution shift" the conformal layer has to survive)
    ID   lead accelerations in [-3, +1.5] m/s^2, cut-ins 20-40 m ahead at 0.6-1.0 m/s lateral, sensor noise x1
    OOD  ID + lead HARD-BRAKE events (-6 ... -8.5 m/s^2), aggressive cut-ins 6-15 m ahead at 1.5-2.5 m/s that brake
         right after merging, sensor noise x2.5 and a per-episode radar range-rate bias

Everything here is my own construction (the paper uses Occ3D-nuScenes / OccStress-nuScenes and MetaDrive).
"""
from __future__ import annotations

import numpy as np

DT = 0.1                 # s
H_OBS = 10               # observed history steps (1.0 s)
H_PRED = 20              # predicted horizon steps (2.0 s)
CAR_L = 4.5              # m, car length (gap = bumper to bumper)
IN_LANE = 2.0            # |y| below this = occupies the ego corridor
GAP_MAX = 80.0           # m, "free" corridor value
OBS_DIM = 9


def idm(v, gap, dv, v0=27.0, T=1.2, s0=2.0, a=1.5, b=2.0):
    """Intelligent Driver Model acceleration. dv = v_ego - v_lead (positive = closing)."""
    s_star = s0 + np.maximum(0.0, v * T + v * dv / (2 * np.sqrt(a * b)))
    return a * (1 - (v / v0) ** 4 - (s_star / np.maximum(gap, 0.1)) ** 2)


class World:
    """N parallel episodes of T steps. Call reset(), then step(a_ego) T times."""

    def __init__(self, N: int, T: int, ood: bool | np.ndarray, rng: np.random.Generator, script: dict | None = None):
        self.N, self.T, self.rng = N, T, rng
        self.ood = np.broadcast_to(np.asarray(ood, bool), (N,)).copy()
        self.script = script
        self.reset()

    # ------------------------------------------------------------------ scenario sampling
    def reset(self):
        N, T, r, o = self.N, self.T, self.rng, self.ood
        self.t = 0
        self.ex = np.zeros(N)
        self.ev = r.uniform(12, 26, N)
        self.ea = np.zeros(N)
        # cars: (N, 2) arrays
        self.cx = np.stack([r.uniform(18, 55, N), r.uniform(-10, 45, N)], 1)
        self.cv = np.stack([self.ev + r.uniform(-4, 2, N), self.ev + r.uniform(-3, 3, N)], 1).clip(2, None)
        self.cy = np.stack([np.zeros(N), np.full(N, 3.5)], 1)
        self.cvy = np.zeros((N, 2))
        # lead acceleration schedule (N, T): piecewise constant segments of 1-4 s
        acc = np.zeros((N, T))
        for i in range(N):
            t = 0
            while t < T:
                d = int(r.uniform(10, 40))
                acc[i, t:t + d] = r.uniform(-3.0, 1.5) if r.random() < 0.7 else 0.0
                t += d
            if o[i] and r.random() < 0.75:                                  # OOD hard-brake event
                tb, db = int(r.uniform(25, T - 40)), int(r.uniform(15, 30))
                acc[i, tb:tb + db] = -r.uniform(6.0, 8.5)
        self.lead_acc = acc
        # cut-in schedule for car 1
        p_cut = np.where(o, 0.7, 0.5)
        self.cut = r.random(N) < p_cut
        self.cut_gap = np.where(o, r.uniform(6, 15, N), r.uniform(20, 40, N))         # trigger: gap to ego
        self.cut_vy = np.where(o, r.uniform(1.5, 2.5, N), r.uniform(0.6, 1.0, N))
        self.cut_brake = np.where(o, r.uniform(2.0, 5.0, N), 0.0)
        self.cut_state = np.zeros(N, int)                                  # 0 waiting, 1 merging, 2 merged
        self.cut_timer = np.zeros(N)
        # sensors
        self.noise = np.where(o, 2.5, 1.0)
        self.dv_bias = np.where(o, r.normal(0, 1.0, N), 0.0)
        if self.script:
            self._apply_script()
        self.hist = [self.observe() for _ in range(H_OBS)]
        self.collided = np.zeros(N, bool)

    def _apply_script(self):
        s = self.script
        for k, v in s.items():
            if k == "lead_acc":
                self.lead_acc[:] = v
            else:
                getattr(self, k)[:] = v

    # ------------------------------------------------------------------ geometry
    def in_lane_gap(self, cx=None, cy=None, ex=None):
        """True bumper-to-bumper gap to the nearest car inside the ego corridor (GAP_MAX if none)."""
        cx = self.cx if cx is None else cx
        cy = self.cy if cy is None else cy
        ex = self.ex if ex is None else ex
        g = cx - ex[:, None] - CAR_L
        inl = (np.abs(cy) < IN_LANE) & (g > -CAR_L)
        g = np.where(inl, g, GAP_MAX)
        return g.min(1).clip(None, GAP_MAX)

    def nearest_v(self):
        g = self.cx - self.ex[:, None] - CAR_L
        inl = (np.abs(self.cy) < IN_LANE) & (g > -CAR_L)
        g = np.where(inl, g, np.inf)
        j = g.argmin(1)
        v = self.cv[np.arange(self.N), j]
        return np.where(np.isfinite(g.min(1)), v, self.ev + 5)

    def observe(self):
        """Noisy sensor vector (N, 9), normalised."""
        r, n = self.rng, self.noise
        dx = self.cx - self.ex[:, None] - CAR_L
        dv = self.cv - self.ev[:, None]
        ox = dx + r.normal(0, 0.3, dx.shape) * n[:, None]
        ov = dv + r.normal(0, 0.3, dv.shape) * n[:, None] + self.dv_bias[:, None]
        oy = self.cy + r.normal(0, 0.1, self.cy.shape) * n[:, None]
        ovy = self.cvy + r.normal(0, 0.1, self.cy.shape) * n[:, None]
        ox = ox.clip(-CAR_L, GAP_MAX)
        inl = np.abs(oy) < IN_LANE
        og = np.where(inl & (ox > -CAR_L), ox, GAP_MAX).min(1)
        return np.stack([self.ev / 30, self.ea / 5, ox[:, 0] / 50, ov[:, 0] / 10, ox[:, 1] / 50, ov[:, 1] / 10,
                         oy[:, 1] / 3.5, ovy[:, 1] / 2, og / 50], 1).astype(np.float32)

    def obs_hist(self):
        return np.stack(self.hist[-H_OBS:], 1)                              # (N, H_OBS, 9)

    # ------------------------------------------------------------------ dynamics
    def step(self, a_ego):
        N, t = self.N, self.t
        a_ego = np.asarray(a_ego, float)
        # ego
        v_new = (self.ev + a_ego * DT).clip(0, None)
        self.ex = self.ex + 0.5 * (self.ev + v_new) * DT
        self.ea = np.where(self.ev > 0, a_ego, 0.0)
        self.ev = v_new
        # lead
        la = self.lead_acc[:, min(t, self.T - 1)]
        # cut-in car
        ca = np.zeros(N)
        g1 = self.cx[:, 1] - self.ex - CAR_L
        start = self.cut & (self.cut_state == 0) & (g1 < self.cut_gap) & (g1 > 0)
        self.cut_state[start] = 1
        merging = self.cut_state == 1
        self.cvy[:, 1] = np.where(merging, -self.cut_vy, 0.0)
        done = merging & (self.cy[:, 1] + self.cvy[:, 1] * DT <= 0)
        self.cy[:, 1] = np.where(done, 0.0, self.cy[:, 1] + self.cvy[:, 1] * DT)
        self.cut_state[done] = 2
        self.cvy[done, 1] = 0.0
        braking = (self.cut_state >= 1) & (self.cut_timer < 1.5)
        self.cut_timer += np.where(self.cut_state >= 1, DT, 0.0)
        ca = np.where(braking & (self.cy[:, 1] < 2.5), -self.cut_brake, 0.0)
        acc = np.stack([la, ca], 1)
        nv = (self.cv + acc * DT).clip(0, None)
        self.cx = self.cx + 0.5 * (self.cv + nv) * DT
        self.cv = nv
        self.t += 1
        self.collided |= self.in_lane_gap() <= 0
        self.hist.append(self.observe())
        if len(self.hist) > 4 * H_OBS:
            self.hist = self.hist[-H_OBS:]


# ====================================================================================== dataset generation
def rollout_dataset(N, T, ood, seed, stride=3):
    """Simulate N episodes with a noisy IDM ego; cut (history, future actions, future true gaps) windows.

    Returns dict of arrays: obs (M, H_OBS, 9), act (M, H_PRED) [m/s^2], gap (M, H_PRED) [m], meta (M, 3) =
    (episode, t, regime)."""
    rng = np.random.default_rng(seed)
    w = World(N, T, ood, rng)
    ou = np.zeros(N)
    Tm = rng.uniform(0.9, 1.8, N)
    O, A, G, C = [], [], [], []
    for t in range(T):
        O.append(w.obs_hist())
        g = w.in_lane_gap()
        a = idm(w.ev, g, w.ev - w.nearest_v(), T=Tm)
        ou = ou + (-ou / 1.0) * DT + 0.9 * np.sqrt(DT) * rng.normal(size=N)
        a = (a + ou).clip(-6.0, 2.0)
        A.append(a)
        w.step(a)
        G.append(w.in_lane_gap())
        C.append(w.collided.copy())
    O, A, G, C = np.stack(O, 1), np.stack(A, 1), np.stack(G, 1), np.stack(C, 1)    # O (N,T,H,9) A,G,C (N,T)
    obs, act, gap, meta = [], [], [], []
    for t in range(0, T - H_PRED, stride):
        ok = ~C[:, t + H_PRED - 1]
        obs.append(O[ok, t]); act.append(A[ok, t:t + H_PRED]); gap.append(G[ok, t:t + H_PRED])
        meta.append(np.stack([np.nonzero(ok)[0], np.full(ok.sum(), t), w.ood[ok]], 1))
    return dict(obs=np.concatenate(obs).astype(np.float32), act=np.concatenate(act).astype(np.float32),
                gap=np.concatenate(gap).astype(np.float32), meta=np.concatenate(meta).astype(np.int32))
