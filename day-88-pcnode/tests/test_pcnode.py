import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pcnode.model import (ConstrainedSpeedDensity, MonotoneMLP, OracleSpeedDensity, UnconstrainedSpeedDensity,
                          admissibility, rollout)
from pcnode.sim import CAR_LEN, DT, L_SEG, crossing_time, make_split, v_true


def test_truth_has_no_overlaps_and_clears_section():
    for world in ("first", "second"):
        s = make_split(7, 4, world)
        gaps = s["x"][:, :-1] - s["x"][:, 1:]
        assert gaps.min() > CAR_LEN - 1e-3
        assert np.all(s["exit_true"] > s["entry_true"])


def test_crossing_time_linear_interpolation():
    t = np.array([0.0, 1.0, 2.0])
    x = np.array([0.0, 10.0, 20.0])
    assert abs(crossing_time(t, x, 15.0) - 1.5) < 1e-9
    assert np.isnan(crossing_time(t, x, 25.0))


def test_monotone_mlp_is_monotone():
    torch.manual_seed(0)
    h = MonotoneMLP(16)
    z = torch.linspace(0, 1, 500)
    assert torch.all(h(z)[1:] - h(z)[:-1] >= -1e-6)


def test_constrained_relation_is_admissible_for_any_init():
    for seed in range(5):
        torch.manual_seed(seed)
        V = ConstrainedSpeedDensity(vmax0=float(np.random.default_rng(seed).uniform(5, 25)))
        vmax, rho_max, rho_c = V.params()
        rho = torch.linspace(0, 1.0, 2000)
        v = V(rho)
        assert torch.all(v >= 0) and torch.all(v <= vmax + 1e-5)
        assert torch.all(v[1:] - v[:-1] <= 1e-5)
        assert abs(float(V(torch.zeros(1))) - float(vmax)) < 1e-4
        assert abs(float(V(rho_max.reshape(1)))) < 1e-4
        assert admissibility(V)["admissible"]


def test_unconstrained_violation_is_detected():
    V = UnconstrainedSpeedDensity(warm_start=False)
    with torch.no_grad():
        V.net[-1].bias.fill_(-1.0)
        V.net[-1].weight.zero_()
    assert not admissibility(V)["admissible"]


def test_oracle_relation_reconstructs_first_order_world():
    s = make_split(11, 3, "first")
    e = torch.from_numpy(s["entry"]).float()
    p = torch.from_numpy(s["probe"]).float()
    x, ex, _ = rollout(OracleSpeedDensity(), e, p, DT, L_SEG)
    xt = s["x"][:, 1:, :]
    inside = (xt >= 0) & (xt <= L_SEG)
    err = np.where(inside, np.abs(x.numpy() - xt), 0).max(-1)
    assert err.mean() < 3.5                      # only GPS / timestamp noise and Euler error remain
    assert np.abs(ex.numpy() - s["exit_true"]).mean() < 0.5


def test_cars_wait_until_entry_and_soft_exit_matches_hard_exit():
    s = make_split(12, 2, "first")
    e = torch.from_numpy(s["entry"]).float()
    p = torch.from_numpy(s["probe"]).float()
    x, ex, _ = rollout(OracleSpeedDensity(), e, p, DT, L_SEG)
    k_before = (np.floor(s["entry"] / DT) - 1).astype(int)
    for b in range(2):
        for i in range(0, 24, 5):
            if k_before[b, i] >= 0:
                assert float(x[b, i, k_before[b, i]]) == 0.0
    from evaluate import crossing
    hard = np.array([[crossing(x[b, i].numpy(), L_SEG) for i in range(24)] for b in range(2)])
    assert np.abs(hard - ex.numpy()).max() < 0.2


def test_gradients_reach_every_constrained_parameter():
    s = make_split(13, 2, "first")
    V = ConstrainedSpeedDensity()
    _, ex, _ = rollout(V, torch.from_numpy(s["entry"]).float(), torch.from_numpy(s["probe"]).float(), DT, L_SEG,
                       record=False)
    ((ex - torch.from_numpy(s["exit"]).float()) ** 2).mean().backward()
    for n, prm in V.named_parameters():
        assert prm.grad is not None and torch.isfinite(prm.grad).all() and prm.grad.abs().sum() > 0, n


def test_oracle_matches_numpy_truth():
    rho = np.linspace(0.001, 0.25, 50)
    v = OracleSpeedDensity()(torch.from_numpy(rho).float()).numpy()
    assert np.allclose(v, v_true(rho), atol=1e-4)
