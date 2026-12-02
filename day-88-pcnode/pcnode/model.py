"""PyTorch core: speed-density relations and a differentiable follow-the-leader Neural ODE trained only on
entry/exit timestamps. Re-implementation from the ABSTRACT of arXiv 2611.30577 (Dennis Bogatov Wilkman,
Karl Henrik Johansson, Matthieu Barreau, "Physics-Constrained Neural ODEs for Learning Traffic Dynamics and
Trajectories from Road Entry/Exit Times"). All layer sizes, the exact normalisation and the training recipe are mine.

Shapes (B episodes, N followers, T time steps of DT seconds):
    entry, exit   (B, N)   camera timestamps (s)
    probe         (B, T)   leader position on the DT grid (m), interpolated from 1 Hz GPS
    x             (B, N, T) reconstructed follower positions (m)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

RHO_SCALE = 0.15          # veh/m, typical density used to normalise network inputs
GAP_MIN = 1.0             # m, local density rho = 1 / max(gap, GAP_MIN), so rho <= 1 veh/m numerically


def inv_softplus(y):
    return float(torch.log(torch.expm1(torch.tensor(float(y)))))


class MonotoneMLP(nn.Module):
    """h: [0, 1] -> R, non-decreasing. All weights pass through softplus (>= 0) and activations are monotone
    (tanh), so dh/dz >= 0 everywhere. Width-w, two hidden layers: a universal approximator of monotone functions
    on a compact interval as w grows."""

    def __init__(self, w=16):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(w, 1) * 0.5 + 1.0)
        self.b1 = nn.Parameter(torch.linspace(-2.0, 2.0, w))
        self.W2 = nn.Parameter(torch.randn(w, w) * 0.1)
        self.b2 = nn.Parameter(torch.zeros(w))
        self.W3 = nn.Parameter(torch.randn(1, w) * 0.1)

    def forward(self, z):                                    # z (...,) in [0, 1]
        h = torch.tanh(F.linear(z.unsqueeze(-1) * 4.0, F.softplus(self.W1), self.b1))   # (..., w)
        h = torch.tanh(F.linear(h, F.softplus(self.W2), self.b2))
        return F.linear(h, F.softplus(self.W3)).squeeze(-1)  # (...,)


class ConstrainedSpeedDensity(nn.Module):
    """Admissible-by-construction V(rho):
        V(rho) = vmax                                                for rho <= rho_c      (free flow)
        V(rho) = vmax * (1 - (h(z) - h(0)) / (h(1) - h(0)))          z = (rho - rho_c) / (rho_max - rho_c)
        V(rho) = 0                                                   for rho >= rho_max    (jam)
    The normalisation pins the endpoints, V(0) = vmax and V(rho_max) = 0, and monotone h makes V non-increasing,
    so 0 <= V <= vmax for every density, seen in training or not. vmax, rho_max (via the jam spacing) and the
    regime change rho_c are learned. learn_regime=False fixes rho_c = 0 (ablation: no free-flow plateau)."""

    def __init__(self, w=16, learn_regime=True, vmax0=12.0, sjam0=10.0, frac_c0=0.3):
        super().__init__()
        self.h = MonotoneMLP(w)
        self.a_vmax = nn.Parameter(torch.tensor(inv_softplus(vmax0)))
        self.a_sjam = nn.Parameter(torch.tensor(inv_softplus(sjam0 - 3.0)))    # s_jam = 3 m + softplus(.)
        self.learn_regime = learn_regime
        self.a_c = nn.Parameter(torch.tensor(float(torch.logit(torch.tensor(frac_c0)))), requires_grad=learn_regime)

    def params(self):
        vmax = F.softplus(self.a_vmax)
        rho_max = 1.0 / (3.0 + F.softplus(self.a_sjam))
        rho_c = rho_max * torch.sigmoid(self.a_c) if self.learn_regime else rho_max * 0.0
        return vmax, rho_max, rho_c

    def forward(self, rho):
        vmax, rho_max, rho_c = self.params()
        z = ((rho - rho_c) / (rho_max - rho_c)).clamp(0.0, 1.0)
        zz = torch.stack([torch.zeros_like(rho_max), torch.ones_like(rho_max)])
        h0, h1 = self.h(zz)
        return vmax * (1.0 - (self.h(z) - h0) / (h1 - h0 + 1e-6))


class UnconstrainedSpeedDensity(nn.Module):
    """Baseline: a plain MLP rho -> V. Nothing stops negative speeds, non-zero jam speed or non-monotonicity."""

    def __init__(self, w=32, v0=10.0, warm_start=True):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 1))
        nn.init.constant_(self.net[-1].bias, v0)
        if warm_start:
            self.warm_start()

    def warm_start(self, steps=300):
        """Cold-started, this MLP collapses to a CONSTANT speed in the Neural ODE (a flat local minimum: when
        cars pass through each other, density carries no gradient). To give the baseline a fair chance it is first
        fitted to the same generic prior the Greenshields baseline starts from, max(0, 12 (1 - rho / 0.15)), on
        rho in [0, 0.2]. Extrapolation beyond that is left free."""
        g = torch.Generator().manual_seed(0)
        opt = torch.optim.Adam(self.parameters(), lr=1e-2)
        for _ in range(steps):
            rho = torch.rand(256, generator=g) * 0.2
            loss = ((self(rho) - (12.0 * (1 - rho / 0.15)).clamp(min=0.0)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def forward(self, rho):
        return self.net((rho / RHO_SCALE).unsqueeze(-1)).squeeze(-1)


class Greenshields(nn.Module):
    """Baseline: classical parametric V = vmax (1 - rho / rho_max), clipped at 0. Admissible but rigid."""

    def __init__(self, vmax0=12.0, sjam0=10.0):
        super().__init__()
        self.a_vmax = nn.Parameter(torch.tensor(inv_softplus(vmax0)))
        self.a_sjam = nn.Parameter(torch.tensor(inv_softplus(sjam0 - 3.0)))

    def params(self):
        return F.softplus(self.a_vmax), 1.0 / (3.0 + F.softplus(self.a_sjam)), torch.tensor(0.0)

    def forward(self, rho):
        vmax, rho_max, _ = self.params()
        return vmax * (1.0 - rho / rho_max).clamp(min=0.0)


class OracleSpeedDensity(nn.Module):
    """Reference only: the TRUE relation of world 'first' (vmax 15 m/s, jam spacing 7 m, headway 1.5 s).
    Not learnable; it shows the error floor left by GPS/timestamp noise, Euler steps and model mismatch."""

    def forward(self, rho):
        s = 1.0 / rho.clamp(min=1e-9)
        return torch.minimum(torch.full_like(s, 15.0), (s - 7.0) / 1.5).clamp(min=0.0)


def build(kind, **kw):
    return dict(pcnode=lambda: ConstrainedSpeedDensity(**kw),
                pcnode_noregime=lambda: ConstrainedSpeedDensity(learn_regime=False, **kw),
                mlp=lambda: UnconstrainedSpeedDensity(),
                greenshields=lambda: Greenshields())[kind]()


def rollout(V, entry, probe, dt, L=125.0, eps=0.75, record=True):
    """First-order follow-the-leader Neural ODE, explicit Euler on the DT grid.

        dx_i/dt = V(rho_i),   rho_i = 1 / (x_{i-1} - x_i)   (local density approximation; x_0 = probe)
        x_i = 0 until its entry timestamp e_i (sub-step accurate activation).

    Returns
        x          (B, N, T) positions at the END of each step (if record)
        exit_soft  (B, N)    differentiable exit time = dt * sum_k sigmoid((L - x_mid_k) / eps)
                             (time spent before the exit camera)
        v_all      (B, N, T) speeds used in each step (if record)
    """
    B, N = entry.shape
    T = probe.shape[1]
    x = torch.zeros(B, N, dtype=probe.dtype)
    xs, vs = [], []
    exit_soft = torch.zeros(B, N, dtype=probe.dtype)
    for k in range(T):
        t = k * dt
        lead = torch.cat([probe[:, k:k + 1], x[:, :-1]], 1)            # (B, N) leader of each follower
        rho = 1.0 / (lead - x).clamp(min=GAP_MIN)                       # (B, N) veh/m
        v = V(rho)                                                      # (B, N) m/s
        frac = ((t + dt - entry) / dt).clamp(0.0, 1.0)                  # share of this step after entry
        x_new = x + dt * frac * v
        exit_soft = exit_soft + dt * torch.sigmoid((L - 0.5 * (x + x_new)) / eps)
        x = x_new
        if record:
            xs.append(x)
            vs.append(v * (frac > 0))
    if record:
        return torch.stack(xs, -1), exit_soft, torch.stack(vs, -1)
    return None, exit_soft, None


@torch.no_grad()
def admissibility(V, vmax_ref=None, rho_jam_true=1 / 7.0, car_len=4.5, n=400):
    """Checks on a density grid covering every physically possible density [0, 1/car_len]."""
    rho = torch.linspace(0.0, 1.0 / car_len, n)
    v = V(rho)
    dv = v[1:] - v[:-1]
    jam = V(torch.tensor([rho_jam_true, 1.0 / car_len]))
    return dict(v_at_0=float(v[0]), v_min=float(v.min()), v_max=float(v.max()),
                v_at_true_jam=float(jam[0]), v_bumper_to_bumper=float(jam[1]),
                frac_increasing=float((dv > 1e-3).float().mean()),
                negative=bool(v.min() < -1e-3), moving_at_jam=bool(jam[1].abs() > 0.1),
                non_monotone=bool((dv > 1e-3).any()),
                admissible=bool(v.min() >= -1e-3 and jam[1].abs() <= 0.1 and not (dv > 1e-3).any()))
