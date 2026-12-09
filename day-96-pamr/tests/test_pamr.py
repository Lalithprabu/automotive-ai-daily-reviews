"""Unit tests for the toy PAMR core (run: pytest -q tests)."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pamr.models import PAMR, BasePredictor, MarginalPredictor, PrecedenceNet, TimeWarp, entry_steps, orders
from pamr.world import BOX, DT, H_OBS, H_PRED, L_IN_BOX, entry_times, in_box, make_windows, order_of, path_xy, simulate


def straight(agent, v, d0, T=H_PRED):
    """Constant-speed straight trajectory of agent (0 north, 1 east) starting d0 m before the zone."""
    s = v * DT * np.arange(1, T + 1)
    cur = path_xy(agent, np.array(0.0), np.array(d0), np.array(0))
    return torch.tensor(cur, dtype=torch.float32), torch.tensor(path_xy(agent, s, np.array(d0), np.array(0)),
                                                                dtype=torch.float32)


def test_paths_are_continuous_and_exit_correctly():
    for a in range(2):
        for m in range(3):
            s = np.linspace(0, 80, 2001)
            p = path_xy(a, s, np.array(30.0), np.array(m))
            step = np.linalg.norm(np.diff(p, axis=0), axis=-1)
            assert np.allclose(step, s[1] - s[0], atol=1e-3)                    # unit-speed parametrisation
            inside = in_box(p)
            assert abs((s[inside].max() - s[inside].min()) - L_IN_BOX[m]) < 0.1


def test_simulator_orders_match_roles_and_no_crash():
    ep = simulate(400, np.random.default_rng(1))
    e = entry_times(ep["P"])
    assert np.isfinite(e).all()
    assert ((e[:, 0] <= e[:, 1]) == ep["a_first"]).all()
    sep = np.linalg.norm(ep["P"][:, 0] - ep["P"][:, 1], axis=-1).min()
    assert sep > 3.0


def test_windows_are_pre_entry():
    ep = simulate(50, np.random.default_rng(2))
    w = make_windows(ep)
    cur = w["C"]
    assert not in_box(cur).any()
    assert w["X"].shape[1:] == (2, H_OBS + 1, 4) and w["Y"].shape[1:] == (2, H_PRED, 2)


def test_torch_and_numpy_orders_agree():
    ep = simulate(100, np.random.default_rng(3))
    fut = ep["P"][:, :, 30:70]
    assert (orders(torch.from_numpy(fut)).numpy() == order_of(fut)).all()


def test_time_warp_is_monotonic_and_keeps_geometry():
    tw = TimeWarp()
    cur, traj = straight(0, 10.0, 20.0)
    p = tw.profile(cur[None], traj[None], torch.tensor([[0.0, 1.0]]), torch.tensor([10.0]))
    for mode, rel in (("hold", torch.tensor([2.5])), ("advance", None)):
        pos, tau, peak = tw.warp(p, torch.tensor([10.0]), mode, rel)
        assert (tau[0, 1:] >= tau[0, :-1] - 1e-6).all()
        assert torch.allclose(pos[0, :, 0], torch.full((pos.shape[1],), cur[0]), atol=1e-4)  # stays on x = 1.75


def test_hold_stops_short_of_the_zone_until_release():
    tw = TimeWarp()
    cur, traj = straight(0, 10.0, 25.0)
    p = tw.profile(cur[None], traj[None], torch.tensor([[0.0, 1.0]]), torch.tensor([10.0]))
    pos, _, peak = tw.warp(p, torch.tensor([10.0]), "hold", torch.tensor([3.0]))
    e = entry_steps(pos[0])
    assert e.item() * DT > 3.0                                                 # enters only after release
    assert peak.item() <= 4.5                                                  # decel cap 4 m/s^2 (+ smoothing slack)


def test_advance_removes_a_stall():
    tw = TimeWarp()
    cur, traj = straight(1, 8.0, 15.0)
    traj = torch.cat([traj[:10], traj[9:10].expand(30, 2)])                    # stops after 1 s and waits
    p = tw.profile(cur[None], traj[None], torch.tensor([[1.0, 0.0]]), torch.tensor([8.0]))
    assert torch.isinf(entry_steps(traj)).item()
    pos, _, _ = tw.warp(p, torch.tensor([8.0]), "advance")
    assert entry_steps(pos[0, :H_PRED]).item() < H_PRED


def test_pamr_fills_a_missing_order_and_keeps_shapes():
    torch.manual_seed(0)
    cA, tA = straight(0, 10.0, 15.0)
    cB, tB = straight(1, 10.0, 25.0)                                           # A clearly first in every mode
    modes = torch.stack([tA, tB])[None, None].repeat(1, 6, 1, 1, 1)
    modes = modes + 0.01 * torch.randn_like(modes)
    cur = torch.stack([cA, cB])[None]
    logits = torch.zeros(1, 6)
    prec = torch.log(torch.tensor([[0.5, 0.5, 1e-3]]))                         # context says B-first is plausible
    heading = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    speed = torch.tensor([[10.0, 10.0]])
    assert (orders(modes) == 0).all()
    S, LP, top1, warped, brake = PAMR(1.0, 1.0, 0.2)(cur, modes, logits, prec, heading, speed)
    assert S.shape == modes.shape and warped.sum() == 1
    assert (orders(S) == 1).sum() == 1
    k = int(warped[0].nonzero())
    e = entry_steps(S[0, k])                                                   # the re-timed mode: A now yields
    assert e[1] < e[0]
    assert torch.allclose(S[0, k, 1], modes[0, k, 1], atol=0.3)  # B already went freely: ~unchanged (jitter -> r slightly > 1)


def test_models_forward_shapes():
    x = torch.randn(3, 2, H_OBS + 1, 4)
    m, l = BasePredictor(6)(x)
    assert m.shape == (3, 6, 2, H_PRED, 2) and l.shape == (3, 6)
    m, l = MarginalPredictor(6)(x)
    assert m.shape == (3, 6, 2, H_PRED, 2) and l.shape == (3, 6)
    assert PrecedenceNet()(x).shape == (3, 3)
