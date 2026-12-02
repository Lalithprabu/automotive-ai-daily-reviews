"""Synthetic Li-ion cell simulator + extended Kalman filter (numpy, vectorised over profiles).

Everything here is MY construction for a toy rebuild of arXiv 2611.41213 (abstract only). Nothing is taken
from the paper's datasets.

Truth model per cell (1 Hz, discharge current I > 0):
    electrical  second-order ECM with one-state hysteresis
        dz/dt  = -I / (3600 Q)
        dV1/dt = -V1 / (R1 C1) + I / C1,   dV2/dt = -V2 / (R2 C2) + I / C2
        h_k+1  = exp(-|g I dt / (3600 Q)|) h_k - (1 - exp(...)) sign(I)
        V      = OCV(z) + M h - R0 I - V1 - V2
        R0, R1, R2 follow an Arrhenius law in the core temperature.
    thermal     two-node lumped model (core Tc, surface Ts)
        Cc dTc/dt = q + (Ts - Tc) / Rc
        Cs dTs/dt = (Tc - Ts) / Rc - (Ts - Ta) / Ru
        q = I (OCV + M h - V) - I (Tc + 273.15) dU/dT(z)     (Bernardi: irreversible + reversible heat)
Cell-to-cell variation: capacity, R0/R1/R2, Rc/Ru (cooling), heat capacities, entropic coefficient.
Test cells are drawn AGED (resistance up, capacity down): a mild distribution shift for online adaptation.

Measured: I (0.01 A noise), V (2 mV), Ts (0.01 degC), Ta (known).
EKF: runs on the measured I, V, Ts with the chemistry's NOMINAL parameters and a wrong initial SOC;
it outputs the physics state estimates (z_hat, V1_hat, V2_hat, h_hat) and an estimated heat q_hat.
"""
from __future__ import annotations

import numpy as np

DT = 1.0
T_REF = 298.15
EA = 3500.0               # Arrhenius constant (K) for the ECM resistances

CHEM = {
    # LCO-like: smaller cooling, higher resistance -> larger temperature swings
    "lco": dict(Q=2.6, R0=0.060, R1=0.022, C1=1500.0, R2=0.030, C2=25000.0, M=0.012, g=150.0,
                Cc=38.0, Cs=6.0, Rc=2.2, Ru=11.0, ds=0.12,
                ocv=(3.40, 0.80, -0.55, 0.55, 0.25, 14.0, 0.12, 25.0)),
    # NMC-like: lower resistance, better cooling
    "nmc": dict(Q=3.0, R0=0.032, R1=0.014, C1=2200.0, R2=0.018, C2=40000.0, M=0.010, g=120.0,
                Cc=42.0, Cs=6.5, Rc=1.8, Ru=7.0, ds=0.08,
                ocv=(3.30, 1.10, -1.00, 0.80, 0.30, 12.0, 0.10, 30.0)),
}


def ocv(z, p):
    a0, a1, a2, a3, b, c, d, e = p["ocv"]
    z = np.clip(z, 0.0, 1.0)
    return a0 + a1 * z + a2 * z ** 2 + a3 * z ** 3 - b * np.exp(-c * z) + d * np.exp(-e * (1.0 - z))


def docv(z, p, eps=1e-4):
    return (ocv(z + eps, p) - ocv(z - eps, p)) / (2 * eps)


def dudt(z, ds):
    """Entropic coefficient dU/dT (V/K), cell-specific scale ds (mV/K amplitude)."""
    return 1e-3 * ds * (np.sin(2 * np.pi * (z - 0.1)) - 0.6 * np.exp(-8 * z) + 0.3)


def arr(T_c):
    return np.exp(EA * (1.0 / (T_c + 273.15) - 1.0 / T_REF))


def sample_cells(chem, n, rng, aged=False):
    """Per-cell parameter dict of arrays (n,)."""
    p = CHEM[chem]
    u = lambda lo, hi: rng.uniform(lo, hi, n)
    age_r = u(1.10, 1.45) if aged else np.ones(n)
    age_q = u(0.88, 0.97) if aged else np.ones(n)
    return dict(
        Q=p["Q"] * u(0.95, 1.05) * age_q, R0=p["R0"] * u(0.85, 1.15) * age_r, R1=p["R1"] * u(0.85, 1.15) * age_r,
        R2=p["R2"] * u(0.85, 1.15) * age_r, C1=p["C1"] * u(0.9, 1.1), C2=p["C2"] * u(0.9, 1.1),
        M=p["M"] * u(0.8, 1.2), g=p["g"] * u(0.8, 1.2), Cc=p["Cc"] * u(0.9, 1.1), Cs=p["Cs"] * u(0.85, 1.15),
        Rc=p["Rc"] * u(0.85, 1.15), Ru=p["Ru"] * u(0.8, 1.2), ds=p["ds"] * u(0.6, 1.4))


def current_profiles(n, T, Q, z0, rng):
    """Random load profiles (A): urban/highway drive cycles with pulses and regen, CC charge, CC discharge, rests.
    Segments of 150-600 s, chosen from the coulomb-counted SOC so cells stay within ~[0.08, 0.97]."""
    I = np.zeros((n, T))
    z = z0.copy()
    seg_end = np.zeros(n, int)
    kind = np.zeros(n, int)
    level = np.zeros(n)
    ou = np.zeros(n)
    for k in range(T):
        new = k >= seg_end
        if new.any():
            idx = np.where(new)[0]
            r = rng.random(len(idx))
            kd = np.where(r < 0.45, 0, np.where(r < 0.62, 1, np.where(r < 0.82, 2, 3)))   # 0 drive 1 rest 2 chg 3 dis
            kd = np.where((z[idx] < 0.2) & (kd != 2), 2, kd)
            kd = np.where((z[idx] > 0.92) & (kd == 2), 0, kd)
            kind[idx] = kd
            seg_end[idx] = k + rng.integers(150, 600, len(idx))
            level[idx] = np.select([kd == 0, kd == 1, kd == 2, kd == 3],
                                   [rng.uniform(0.4, 1.3, len(idx)), 0.0, -rng.uniform(0.5, 1.5, len(idx)),
                                    rng.uniform(0.5, 2.0, len(idx))])
        ou += -ou / 20.0 + rng.normal(0, 0.18, n)
        pulse = (rng.random(n) < 0.012) * rng.uniform(0.8, 1.8, n)
        drive = np.clip(level + 0.7 * ou + pulse * 1.5, -1.2, 3.0)
        c_rate = np.select([kind == 0, kind == 1, kind == 2, kind == 3], [drive, 0.0 * drive, level, level])
        c_rate = np.where((z < 0.06) & (c_rate > 0), 0.0, c_rate)          # BMS cut-offs
        c_rate = np.where((z > 0.985) & (c_rate < 0), 0.0, c_rate)
        I[:, k] = c_rate * Q
        z -= I[:, k] * DT / (3600 * Q)
    return I


def simulate(chem, cells, n_prof, T, rng):
    """Simulate n_prof profiles per cell. Returns dict of arrays (P, T) with P = n_cells * n_prof."""
    nc = len(cells["Q"])
    P = nc * n_prof
    cid = np.repeat(np.arange(nc), n_prof)
    c = {k: v[cid] for k, v in cells.items()}
    p = CHEM[chem]
    z = rng.uniform(0.35, 0.95, P)
    Ta0 = rng.uniform(5.0, 45.0, P)
    phase = rng.uniform(0, 2 * np.pi, P)
    I = current_profiles(P, T, c["Q"], z, rng)
    Ta = Ta0[:, None] + 1.0 * np.sin(2 * np.pi * np.arange(T)[None] / 2400.0 + phase[:, None])
    v1 = np.zeros(P)
    v2 = np.zeros(P)
    h = rng.uniform(-1, 1, P)
    Tc = Ta[:, 0] + rng.uniform(-0.5, 1.5, P)
    Ts = Tc - rng.uniform(0.0, 0.4, P)
    out = {k: np.zeros((P, T)) for k in ("z", "v1", "v2", "h", "V", "Tc", "Ts", "q")}
    for k in range(T):
        i = I[:, k]
        a = arr(Tc)
        R0, R1, R2 = c["R0"] * a, c["R1"] * a, c["R2"] * a
        U = ocv(z, p)
        V = U + c["M"] * h - R0 * i - v1 - v2
        q = i * (U + c["M"] * h - V) - i * (Tc + 273.15) * dudt(z, c["ds"])
        for key, val in (("z", z), ("v1", v1), ("v2", v2), ("h", h), ("V", V), ("Tc", Tc), ("Ts", Ts), ("q", q)):
            out[key][:, k] = val
        # integrate one step (exact for RC branches, Euler for thermal; dt=1 s << thermal time constants)
        e1, e2 = np.exp(-DT / (R1 * c["C1"])), np.exp(-DT / (R2 * c["C2"]))
        v1 = e1 * v1 + R1 * (1 - e1) * i
        v2 = e2 * v2 + R2 * (1 - e2) * i
        eh = np.exp(-np.abs(c["g"] * i * DT / (3600 * c["Q"])))
        h = eh * h - (1 - eh) * np.sign(i)
        z = z - i * DT / (3600 * c["Q"])
        dTc = (q + (Ts - Tc) / c["Rc"]) / c["Cc"]
        dTs = ((Tc - Ts) / c["Rc"] - (Ts - Ta[:, k]) / c["Ru"]) / c["Cs"]
        Tc, Ts = Tc + DT * dTc, Ts + DT * dTs
    meas = dict(I=I + rng.normal(0, 0.01, I.shape), V=out["V"] + rng.normal(0, 0.002, I.shape),
                Ts=out["Ts"] + rng.normal(0, 0.01, I.shape), Ta=Ta)
    return dict(true=out, meas=meas, cell=cid, I_true=I)


def ekf(chem, meas, z0_err=0.10, rng=None):
    """Batch EKF on x = [z, V1, V2, h] with the chemistry's NOMINAL parameters (no cell-specific knowledge).
    Resistances are corrected to the measured surface temperature (the core is not measured).
    Returns z_hat, v1_hat, v2_hat, h_hat, q_hat, each (P, T)."""
    p = CHEM[chem]
    I, Vm, Ts = meas["I"], meas["V"], meas["Ts"]
    P, T = I.shape
    rng = rng or np.random.default_rng(0)
    U0 = Vm[:, 0] + p["R0"] * arr(Ts[:, 0]) * I[:, 0]                 # crude IR correction
    zgrid = np.linspace(0, 1, 2001)
    zinit = np.interp(U0, ocv(zgrid, p), zgrid) + rng.uniform(-z0_err, z0_err, P)    # rough OCV look-up, wrong
    x = np.stack([np.clip(zinit, 0.02, 0.98), np.zeros(P), np.zeros(P), np.zeros(P)], 1)   # (P, 4)
    Pc = np.tile(np.diag([0.1, 1e-4, 1e-4, 0.5]), (P, 1, 1))
    Qn = np.diag([1e-8, 1e-7, 1e-7, 1e-5])
    Rn = 0.003 ** 2
    res = {k: np.zeros((P, T)) for k in ("z", "v1", "v2", "h", "q")}
    for k in range(T):
        i = I[:, k]
        a = arr(Ts[:, k])
        R0, R1, R2 = p["R0"] * a, p["R1"] * a, p["R2"] * a
        # measurement update
        z, v1, v2, h = x.T
        Vp = ocv(z, p) + p["M"] * h - R0 * i - v1 - v2
        H = np.stack([docv(z, p), -np.ones(P), -np.ones(P), np.full(P, p["M"])], 1)        # (P, 4)
        S = np.einsum("pi,pij,pj->p", H, Pc, H) + Rn
        K = np.einsum("pij,pj->pi", Pc, H) / S[:, None]
        x = x + K * (Vm[:, k] - Vp)[:, None]
        Pc = Pc - np.einsum("pi,pj,pjk->pik", K, H, Pc)
        x[:, 0] = np.clip(x[:, 0], 0.0, 1.0)
        x[:, 3] = np.clip(x[:, 3], -1.0, 1.0)
        z, v1, v2, h = x.T
        U = ocv(z, p)
        res["z"][:, k], res["v1"][:, k], res["v2"][:, k], res["h"][:, k] = z, v1, v2, h
        # estimated heat from the filtered states (overpotential * current + reversible term)
        res["q"][:, k] = i * (R0 * i + v1 + v2) - i * (Ts[:, k] + 273.15) * dudt(z, p["ds"])
        # time update
        e1, e2 = np.exp(-DT / (R1 * p["C1"])), np.exp(-DT / (R2 * p["C2"]))
        eh = np.exp(-np.abs(p["g"] * i * DT / (3600 * p["Q"])))
        x = np.stack([z - i * DT / (3600 * p["Q"]), e1 * v1 + R1 * (1 - e1) * i, e2 * v2 + R2 * (1 - e2) * i,
                      eh * h - (1 - eh) * np.sign(i)], 1)
        F = np.zeros((P, 4, 4))
        F[:, 0, 0] = 1.0
        F[:, 1, 1] = e1
        F[:, 2, 2] = e2
        F[:, 3, 3] = eh
        Pc = np.einsum("pij,pjk,plk->pil", F, Pc, F) + Qn
    return res


def physics_forecast(chem, Ts0, Ta_f, I_f, z0, v10, v20, h0, dTs0=None):
    """Baseline: roll the NOMINAL ECM + two-node thermal model forward over the horizon with the known future
    current and ambient, starting from the EKF states. The core is unobserved; it is initialised from the surface
    balance  Tc = Ts + Rc (Cs dTs/dt + (Ts - Ta) / Ru)  with the measured recent slope dTs0 (degC/s).
    All arrays (N,) / (N, H)."""
    p = CHEM[chem]
    z, v1, v2, h, Ts = z0.copy(), v10.copy(), v20.copy(), h0.copy(), Ts0.copy()
    dTs0 = np.zeros_like(Ts) if dTs0 is None else dTs0
    Tc = Ts + p["Rc"] * (p["Cs"] * dTs0 + (Ts - Ta_f[:, 0]) / p["Ru"])
    N, Hh = I_f.shape
    out = np.zeros((N, Hh))
    for k in range(Hh):
        i = I_f[:, k]
        a = arr(Tc)
        R0, R1, R2 = p["R0"] * a, p["R1"] * a, p["R2"] * a
        q = i * (R0 * i + v1 + v2) - i * (Tc + 273.15) * dudt(z, p["ds"])
        e1, e2 = np.exp(-DT / (R1 * p["C1"])), np.exp(-DT / (R2 * p["C2"]))
        v1 = e1 * v1 + R1 * (1 - e1) * i
        v2 = e2 * v2 + R2 * (1 - e2) * i
        z = z - i * DT / (3600 * p["Q"])
        dTc = (q + (Ts - Tc) / p["Rc"]) / p["Cc"]
        dTs = ((Tc - Ts) / p["Rc"] - (Ts - Ta_f[:, k]) / p["Ru"]) / p["Cs"]
        Tc, Ts = Tc + DT * dTc, Ts + DT * dTs
        out[:, k] = Ts
    return out
