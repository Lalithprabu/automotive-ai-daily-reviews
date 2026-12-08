import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookorwait.models import (TruncDiffLite, VLALite, calibrate_threshold, dispersion, gate, medoid, split_half,
                               tokens_to_traj, traj_to_tokens)
from lookorwait.world import (N_AG, Episode, expert_plan, left_lane_free, make_scene, perceive_all, visible_mask)


def test_token_roundtrip():
    P = torch.tensor([[[-3.5, 4.0], [-2.0, 9.25], [0.0, 13.5], [0.25, 20.0], [0.0, 30.0], [-1.0, 44.75]]])
    assert torch.allclose(tokens_to_traj(traj_to_tokens(P)), P, atol=0.126)


def test_dispersion_zero_for_identical_and_scales():
    S = torch.randn(1, 1, 6, 2).expand(3, 8, 6, 2).clone()
    assert torch.allclose(dispersion(S), torch.zeros(3), atol=1e-6)
    S2 = torch.randn(2, 8, 6, 2)
    assert torch.allclose(dispersion(3 * S2), 3 * dispersion(S2), atol=1e-5)


def test_split_half_uses_disjoint_halves():
    S = torch.zeros(1, 16, 6, 2)
    S[:, :8] = torch.randn(8, 6, 2) * 5                 # half A noisy, half B identical
    d, plan = split_half(S)
    assert d.item() > 1.0 and torch.allclose(plan, torch.zeros(1, 6, 2))


def test_medoid_is_a_sample():
    S = torch.randn(4, 8, 6, 2)
    M = medoid(S)
    assert all(any(torch.equal(M[b], S[b, i]) for i in range(8)) for b in range(4))


def test_threshold_rate():
    d = torch.rand(10000)
    tau = calibrate_threshold(d, 0.3)
    assert abs(gate(d, tau).float().mean().item() - 0.3) < 0.01


def test_sensors_and_lane_check():
    A = np.array([[0, 0.0, 80.0, 0, 0, 4.6, 1.9],        # far ahead: tele only
                  [0, 30.0, 20.0, 0, 0, 4.6, 1.9],        # 56 deg right: right camera only
                  [0, -3.5, -10.0, 0, 15.0, 4.6, 1.9]])   # left lane behind, faster
    assert list(visible_mask(A, ["front"])) == [False, False, False]
    assert list(visible_mask(A, ["tele"])) == [True, False, False]
    assert list(visible_mask(A, ["right"])) == [False, True, False]
    assert list(visible_mask(A, ["left"])) == [False, False, True]
    assert not left_lane_free(A, 10.0)


def test_expert_yields_and_tokens_shape():
    rng = np.random.default_rng(0)
    sc = make_scene(rng)
    sc.update(A=np.array([[0, 30.0, 18.0, -10.0, 0, 4.6, 1.9]]), v0=10.0, has_int=1.0, d_int=20.0, cmd=0.0,
              has_cw=0.0, yc=0.0)
    P, m = expert_plan(sc, return_meta=True)
    assert "yield" in m["reasons"] and P[-1, 1] < 20.0 - 6.0
    tok, msk, ego = perceive_all(sc, rng)
    assert tok.shape == (8, N_AG, 7) and msk[0].sum() == 0 and msk[4].sum() == 1   # only the right camera sees it


def test_models_forward_and_sample():
    torch.manual_seed(0)
    B = 3
    tok, msk, ego = torch.randn(B, N_AG, 7), torch.rand(B, N_AG) > 0.5, torch.randn(B, 9)
    P = torch.stack([torch.zeros(B, 6), torch.arange(1, 7).float().expand(B, 6) * 5], -1)
    for net in (VLALite(), TruncDiffLite(P[:1].repeat(5, 1, 1) + torch.randn(5, 6, 2))):
        loss = net.loss(tok, msk, ego, P)
        loss.backward()
        S, u = net.sample(tok, msk, ego, k=4)
        assert torch.isfinite(loss) and S.shape == (B, 4, 6, 2)


def test_episode_runs():
    ep = Episode()
    for k in range(20):
        sc, P, m = ep.step(k * 0.1)
    assert P.shape == (6, 2) and ep.ego_y > 15
