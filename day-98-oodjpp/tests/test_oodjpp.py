import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from oodjpp.models import (CONTINGENCY_ACC, AnchorAE, ContrastScorer, GatedPlanner, JointPredictor, K, cv_repr,
                           ego_x, predictor_loss, residual_repr, target_repr)
from oodjpp.world import F, FEAT, GRID_ACC, H, SETS, T, features, outcomes, rollout_ego, run_episodes, sample_params, targets


def small(kind, n=8, seed=0):
    return sample_params(np.random.default_rng(seed), n, kind)


def test_expert_is_collision_free_on_all_sets():
    for kind in SETS:
        o = outcomes(run_episodes(small(kind, 40)))
        assert o["coll"].mean() == 0.0, kind


def test_adversary_cuts_in_more_often_and_faster():
    p_id, p_adv = small("id", 200, 1), small("adv", 200, 1)
    assert p_adv["T_lc"].max() <= 1.6 < p_id["T_lc"].min()
    assert outcomes(run_episodes(p_adv))["cut"].mean() > 0.2


def test_feature_and_target_shapes():
    p = small("id", 5)
    rec = run_episodes(p)
    assert features(rec, p, 20).shape == (5, FEAT)
    assert targets(rec, 20).shape == (5, 4, F)
    assert rec["xe"].shape == (5, T + 1)


def test_ego_x_matches_numpy_rollout():
    acc = np.random.default_rng(0).uniform(-3, 2, (4, F))
    ve = np.array([10.0, 20.0, 25.0, 1.0])
    xs, _ = rollout_ego(np.zeros(4), ve, acc)
    xt = ego_x(torch.tensor(acc, dtype=torch.float32), torch.tensor(ve, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(xt, xs, atol=0.15)                   # identical unless the car stops mid-plan


def test_cv_residual_is_zero_for_constant_velocity():
    ctx = torch.tensor([[0.0, 20.0, 40.0, 18.0, 10.0, 22.0, 3.5]])
    J = cv_repr(ctx)
    assert torch.allclose(residual_repr(J, ctx), torch.zeros_like(J), atol=1e-6)


def test_predictor_output_shapes_and_accel_range():
    m = JointPredictor()
    x, c = torch.randn(7, FEAT), torch.tensor([[0, 25, 40, 24, 10, 25, 3.5]]).repeat(7, 1).float()
    acc, J, lg = m.candidates(x, c)
    assert acc.shape == (7, K, F) and J.shape == (7, K, 4, F) and lg.shape == (7, K)
    assert acc.min() >= -8.0 and acc.max() <= 3.0


def test_loss_backward():
    m = JointPredictor()
    x, c = torch.randn(16, FEAT), torch.tensor([[0, 25, 40, 24, 10, 25, 3.5]]).repeat(16, 1).float()
    y = torch.zeros(16, 4, F)
    loss, _ = predictor_loss(m, x, c, y)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_contrastive_loss_drops_on_separable_pairs():
    torch.manual_seed(0)
    con = ContrastScorer()
    x = torch.randn(64, FEAT)
    R = x[:, :4 * F].view(64, 4, F)                                    # candidate is a function of the scene
    opt = torch.optim.Adam(con.parameters(), 1e-3)
    l0 = con.loss(x, R).item()
    for _ in range(60):
        loss = con.loss(x, R)
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5 * l0


def test_gate_falls_back_to_contingency():
    m = JointPredictor()
    x, c = torch.randn(3, FEAT), torch.tensor([[0, 25, 40, 24, 10, 25, 3.5]]).repeat(3, 1).float()
    pl = GatedPlanner(m, ContrastScorer(), AnchorAE(), tau_c=2.0, tau_r=1e9, mode="both")  # cos <= 1 < 2: reject all
    plan, info = pl(x, c)
    assert info["contingency"].all() and torch.all(plan == CONTINGENCY_ACC)
    pl = GatedPlanner(m, ContrastScorer(), AnchorAE(), mode="none")
    plan, info = pl(x, c)
    assert not info["contingency"].any()
    acc, _, lg = m.candidates(x, c)
    assert torch.allclose(plan, acc[torch.arange(3), lg.argmax(1)])


def test_expert_grid_shape():
    assert GRID_ACC.shape == (121, F)
