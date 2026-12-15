"""Synthetic LFP/graphite fast-charge cell fleet for a toy BEM-SOH rebuild (my construction, not the paper's data).

The paper (Bellali et al., arXiv 2612.17076) evaluates on the MIT-Stanford fast-charging dataset (A123 LFP/graphite
cells, 1.1 Ah, many fast-charge protocols). That dataset is not bundled here, so this module simulates a fleet that
keeps the properties the method is built around:

  * HETEROGENEOUS data: each cell has its own charge protocol (C-rate), ambient temperature and manufacturing
    variation; every measurement has its own start SOC, current and sensor-noise level.
  * LOCAL patterns: the state of health (SOH) is written into small features of a partial charge curve (the positions
    of two graphite staging steps along the charged Ah axis) plus the ohmic jump (resistance).
  * LONG-RANGE structure: the two steps sit ~0.3-0.4 Ah apart, i.e. 70-100 of the 128 samples, so a model must relate
    distant parts of the sequence to read the capacity.
  * HETEROSCEDASTIC noise: voltage noise varies 0.5-6 mV per measurement, and a low start SOC can push the second
    step past the end of the window -> some measurements are genuinely harder (aleatoric uncertainty).

Aging (per cell, cycle n):
    SOH(n) = 1 - a*sqrt(n) - b*n - k*relu(n - n_k)^2           SEI/LLI growth, LAM, plating knee
    a ~ temperature, b ~ charge C-rate, knee starts when LAM reaches a cell-specific threshold.
    R(n)   = R0 * (1 + rho * 2.5 * (1 - SOH))  * Arrhenius(T_amb)
    LLI shifts the graphite steps along SOC, LAM changes their spacing (so step spacing alone is not SOH).

Observation (one sample): CC charge segment of 0.50 Ah from a random start SOC, 128 samples of
    [voltage V, current A, cell temperature degC, charged Ah]   ->   target SOH (%).
"""
from __future__ import annotations

import numpy as np

QNOM = 1.1                  # Ah (A123 APR18650M1A class)
L = 128                     # samples per measurement window
DAH = 0.50                  # Ah charged inside the window
CH = 4                      # channels: V, I, T, Ah
EVERY = 6                   # one measurement every EVERY cycles
SOH_EOL = 0.80


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def ocv(soc, s1, s2):
    """LFP/graphite-like open-circuit voltage (V): flat plateau with two graphite staging steps at SOC s1, s2."""
    soc = np.clip(soc, 0.0, 1.05)
    return (3.18 + 0.07 * soc + 0.045 * sig((soc - s1) / 0.018) + 0.060 * sig((soc - s2) / 0.022)
            - 0.25 * np.exp(-soc / 0.03) + 0.35 * np.exp((soc - 1.0) / 0.025))


# --------------------------------------------------------------------------------------------- cell parameters
def sample_cells(rng: np.random.Generator, n: int, kind: str = "id") -> dict:
    """kind 'id': protocols 1.5-6C, ambient 25-35 degC.  kind 'shift': 6.5-8C protocols, ambient 8-15 degC (never in
    training): used only as a secondary check of the uncertainty estimates."""
    if kind == "id":
        crate = rng.uniform(1.5, 6.0, n)
        tamb = rng.uniform(25.0, 35.0, n)
    elif kind == "shift":
        crate = rng.uniform(6.5, 8.0, n)
        tamb = rng.uniform(8.0, 15.0, n)
    else:
        raise ValueError(kind)
    kT = np.exp(0.035 * (tamb - 30.0))
    a = 2.3e-3 * kT * rng.lognormal(0, 0.15, n)                       # SEI / LLI (sqrt term)
    b = 3.6e-5 * (crate / 3.5) ** 1.1 * rng.lognormal(0, 0.25, n)    # LAM (linear term)
    theta = rng.uniform(0.012, 0.03, n)                              # LAM level that triggers the knee
    k = 2.0e-7 * (crate / 3.5) ** 1.3 * rng.lognormal(0, 0.3, n)
    if kind == "shift":                                              # cold fast charge: plating sooner
        k = k * 2.0
    return dict(crate=crate, tamb=tamb, a=a, b=b, nk=theta / b, k=k,
                r0=rng.uniform(0.014, 0.018, n), rho=rng.uniform(0.6, 1.4, n),
                s1=rng.normal(0.20, 0.004, n), s2=rng.normal(0.58, 0.005, n),
                lli_gain=rng.uniform(0.4, 0.8, n), lam_gain=rng.uniform(-0.3, -0.1, n),
                q0=QNOM * rng.normal(1.0, 0.01, n), kind=kind)


def soh_curve(p: dict, i: int, nmax: int = 4000, rng: np.random.Generator | None = None):
    n = np.arange(nmax, dtype=float)
    sei = p["a"][i] * np.sqrt(n)
    lam = p["b"][i] * n
    knee = p["k"][i] * np.maximum(n - p["nk"][i], 0.0) ** 2
    soh = 1.0 - sei - lam - knee
    if rng is not None:                                              # slow AR(1) wander (rest effects etc.)
        e = rng.normal(0, 0.0006, nmax)
        w = np.zeros(nmax)
        for t in range(1, nmax):
            w[t] = 0.97 * w[t - 1] + e[t]
        soh = soh + w * 0.3
    eol = int(np.argmax(soh <= SOH_EOL)) if (soh <= SOH_EOL).any() else nmax - 1
    return soh, sei + knee, lam, eol


def measure(p: dict, i: int, soh: float, lli: float, lam: float, rng: np.random.Generator):
    """One partial CC charge window -> x (L, 4) raw [V, I, T, Ah], plus metadata."""
    q = p["q0"][i] * soh                                              # current capacity (Ah)
    s1 = p["s1"][i] + p["lli_gain"][i] * lli                          # LLI slides the graphite steps
    s2 = p["s2"][i] + p["lli_gain"][i] * lli + p["lam_gain"][i] * lam   # LAM changes their spacing
    soc0 = rng.uniform(0.03, 0.22)
    c_meas = rng.uniform(0.5, 2.0)                                    # C-rate of this charge segment
    I = c_meas * QNOM
    tamb = p["tamb"][i]
    R = p["r0"][i] * (1.0 + p["rho"][i] * 2.5 * (1.0 - soh)) * np.exp(0.025 * (25.0 - tamb))
    ah = np.linspace(0.0, DAH, L)
    t = ah / I * 3600.0                                               # seconds
    soc = soc0 + ah / q
    v = ocv(soc, s1, s2) + I * R + 0.4 * I * R * (1.0 - np.exp(-t / 40.0))
    sig_v = float(np.exp(rng.uniform(np.log(0.5e-3), np.log(6e-3))))
    v = v + rng.normal(0, sig_v, L)
    heat = I * I * R * 18.0                                           # K at steady state
    temp = tamb + heat * (1.0 - np.exp(-t / 400.0)) + rng.normal(0, 0.08, L)
    i_meas = I * (1.0 + rng.normal(0, 0.004, L))
    ah_meas = np.concatenate([[0.0], np.cumsum(0.5 * (i_meas[1:] + i_meas[:-1]) * np.diff(t)) / 3600.0])
    x = np.stack([v, i_meas, temp, ah_meas], -1).astype(np.float32)
    return x, dict(soc0=soc0, c_meas=c_meas, sig_v=sig_v, R=R)


def normalise(x: np.ndarray) -> np.ndarray:
    """Raw (..., L, 4) -> network input (fixed constants, no data statistics)."""
    out = np.empty_like(x)
    out[..., 0] = (x[..., 0] - 3.30) / 0.10
    out[..., 1] = x[..., 1] / QNOM - 1.25
    out[..., 2] = (x[..., 2] - 25.0) / 10.0
    out[..., 3] = x[..., 3] / DAH * 2.0 - 1.0
    return out


def build_fleet(seed: int, n_cells: int, kind: str = "id", every: int = EVERY):
    """-> dict with x (M, L, 4) raw, y (M,) SOH %, cell (M,), cycle (M,), sig_v (M,), soc0 (M,), params."""
    rng = np.random.default_rng(seed)
    p = sample_cells(rng, n_cells, kind)
    xs, ys, cs, ns, sv, s0, eols = [], [], [], [], [], [], []
    for i in range(n_cells):
        soh, lli, lam, eol = soh_curve(p, i, rng=rng)
        eols.append(eol)
        for n in range(1, eol + 1, every):
            x, m = measure(p, i, soh[n], lli[n], lam[n], rng)
            xs.append(x); ys.append(100.0 * soh[n]); cs.append(i); ns.append(n)
            sv.append(m["sig_v"]); s0.append(m["soc0"])
    return dict(x=np.stack(xs), y=np.array(ys, np.float32), cell=np.array(cs), cycle=np.array(ns),
                sig_v=np.array(sv, np.float32), soc0=np.array(s0, np.float32), eol=np.array(eols), params=p)
