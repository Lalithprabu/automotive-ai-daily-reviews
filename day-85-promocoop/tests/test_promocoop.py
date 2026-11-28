import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pc.model import (CFMNet, ConditionalGMM, DeepMTP, F_DIM, H_DIM, ModeQP, ProMoCoOp, fit_gmm,  # noqa: E402
                      second_diff, stl_robustness, velocity)
from pc.sim import STOP_Y, T_FUT, T_HIST, Path as RoadPath, features, light, simulate, stop_constraint, windows  # noqa


def test_paths_are_continuous_and_end_in_the_right_lane():
    for lane, beh, end in ((0, "left", (None, 1.75)), (1, "right", (None, -5.25)), (0, "straight", (1.75, None))):
        p = RoadPath(lane, beh)
        step = np.linalg.norm(np.diff(p.p, axis=0), axis=1)
        assert step.max() < 0.2
        if end[1] is not None:
            assert abs(p.p[-1, 1] - end[1]) < 0.05
        else:
            assert abs(p.p[-1, 0] - end[0]) < 0.05


def test_light_phases_are_exclusive():
    for t in np.linspace(0, 48, 97):
        ns, ew = light(0, t, 0.0)[0], light(1, t, 0.0)[0]
        assert ns or ew                       # never green for both


def test_stoppers_stop_and_runners_run():
    veh, _ = simulate(3, duration=400)
    w = windows(veh, np.random.default_rng(0))
    act, u = stop_constraint(w["hist"], w["cond"])
    rob = stl_robustness(torch.from_numpy(w["fut"] - w["hist"][:, -1:]), torch.from_numpy(u)).numpy()
    viol = act & (rob < 0)
    runners = w["meta"][:, 0] == 1
    assert viol[act & ~runners].mean() < 0.02            # law-abiding cars almost never cross on red
    if (act & runners).sum() > 20:
        # many runner windows are > 3 s from the line, so only part of them cross inside the horizon
        assert viol[act & runners].mean() > 10 * viol[act & ~runners].mean()


def test_features_shape():
    h = features(np.zeros((5, T_HIST, 2), np.float32), np.zeros((5, 4), np.float32))
    assert h.shape == (5, H_DIM)


def test_conditional_gmm_matches_numpy_formula():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(800, H_DIM)).astype(np.float32)
    f = (h[:, :1, None] * np.ones((1, T_FUT, 2)) + 0.1 * rng.normal(size=(800, T_FUT, 2))).astype(np.float32)
    gmm, g = fit_gmm(h, f, 1)
    probs, means = gmm(torch.from_numpy(h[:4]))
    assert torch.allclose(probs, torch.ones_like(probs))
    # a single Gaussian conditional mean = linear regression of f on h
    X = np.c_[h, np.ones(len(h))]
    beta = np.linalg.lstsq(X, f.reshape(len(f), -1), rcond=None)[0]
    ref = (X[:4] @ beta).reshape(4, T_FUT, 2)
    assert np.abs(means[:, 0].numpy() - ref).max() < 0.05


def _qp_ref(W, lam, m, v0, u):
    """Bound-constrained QP solved with scipy L-BFGS-B as a reference."""
    from scipy.optimize import minimize
    D = second_diff().double().numpy()
    b = np.zeros(F_DIM)
    b[:2] = v0 * 0.2
    lam = lam / 0.2 ** 4
    Wn = W.double().numpy()

    def fun(x):
        r, a = x - m, D @ x - b
        return 0.5 * r @ Wn @ r + 0.5 * lam * a @ a, Wn @ r + lam * D.T @ a
    bounds = [(None, None) if (k % 2 == 0 or not np.isfinite(u[k // 2])) else (None, u[k // 2]) for k in range(F_DIM)]
    return minimize(fun, m.copy(), jac=True, bounds=bounds, method="L-BFGS-B",
                    options=dict(maxiter=5000, ftol=1e-14, gtol=1e-10)).x


def test_admm_qp_matches_scipy():
    torch.manual_seed(0)
    A = torch.randn(F_DIM, F_DIM)
    W = (A @ A.T / F_DIM + 0.5 * torch.eye(F_DIM))[None] * 4.0
    qp = ModeQP(W, lam=0.01, iters=2000)
    m = torch.cumsum(torch.tensor([[0.0, 2.0]]).repeat(T_FUT, 1), 0)[None, None]       # driving north 10 m/s
    v0 = torch.tensor([[0.0, 10.0]])
    u = torch.full((1, T_FUT), float("inf"))
    u[0, :10] = 6.0                                                                      # must stay below 6 m
    f = qp(m, v0, u)[0, 0]
    ref = _qp_ref(W[0], 0.01, m[0, 0].reshape(-1).numpy().astype(np.float64), v0[0].numpy(), u[0].numpy())
    assert np.abs(f.reshape(-1).numpy() - ref).max() < 0.05
    assert float(f[:10, 1].max()) <= 6.0 + 1e-5
    f0 = qp(m, v0, None)[0, 0]
    ref0 = _qp_ref(W[0], 0.01, m[0, 0].reshape(-1).numpy().astype(np.float64), v0[0].numpy(), np.full(T_FUT, np.inf))
    assert np.abs(f0.reshape(-1).numpy() - ref0).max() < 1e-3


def test_stl_robustness_sign():
    f = torch.zeros(2, T_FUT, 2)
    f[1, 5, 1] = 3.0
    u = torch.full((2, T_FUT), float("inf"))
    u[:, :8] = 1.0
    r = stl_robustness(f, u)
    assert r[0] == pytest.approx(1.0) and r[1] == pytest.approx(-2.0)


def test_velocity_estimate():
    t = torch.arange(T_HIST, dtype=torch.float32) * 0.2
    hist = torch.stack([3 * t, -2 * t], -1)[None]
    assert torch.allclose(velocity(hist), torch.tensor([[3.0, -2.0]]), atol=1e-4)


def test_networks_shapes():
    hs = torch.randn(3, H_DIM)
    tr, lg = DeepMTP()(hs)
    assert tr.shape == (3, 6, F_DIM) and lg.shape == (3, 6)
    s = CFMNet().sample(hs, 4, steps=2)
    assert s.shape == (3, 4, F_DIM)


def test_promocoop_gate_always_respects_the_rule():
    rng = np.random.default_rng(1)
    h = rng.normal(size=(600, H_DIM)).astype(np.float32)
    f = rng.normal(size=(600, T_FUT, 2)).astype(np.float32) + np.linspace(0, 8, T_FUT)[None, :, None]
    gmm, _ = fit_gmm(h, f, 3)
    pm = ProMoCoOp(gmm, lam=0.003, top=3)
    u = torch.full((5, T_FUT), float("inf"))
    u[:, :12] = 2.0
    tr, p, _, enf = pm(torch.from_numpy(h[:5]), torch.zeros(5, T_HIST, 2), u, gate="always")
    assert enf.all() and float(tr[:, :, :12, 1].max()) <= 2.0 + 1e-5
    assert torch.allclose(p.sum(-1), torch.ones(5))
