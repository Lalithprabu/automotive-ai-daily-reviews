import numpy as np
import torch

from cswam.models import ACI, StaticCP, WorldActionModel, cbf_qp, conformal_quantile, ego_disp, kkt_shield, scores
from cswam.world import DT, H_OBS, H_PRED, World, rollout_dataset


def test_wam_shapes_and_action_conditioning():
    torch.manual_seed(0)
    net = WorldActionModel()
    obs = torch.randn(4, H_OBS, 9)
    g1 = net(obs, torch.zeros(4, H_PRED))
    g2 = net(obs, torch.full((4, H_PRED), -5.0))
    assert g1.shape == (4, H_PRED)
    assert not torch.allclose(g1, g2)                       # the prediction depends on the planned actions


def test_scores_one_sided():
    g = np.full((2, 3), 10.0)
    gh = np.array([[9.0, 9.0, 9.0], [10.0, 12.0, 10.0]])
    s = scores(gh, g, np.ones(3))
    assert s[0] == -1.0 and s[1] == 2.0


def test_static_cp_coverage_exchangeable():
    rng = np.random.default_rng(0)
    cal, test = rng.normal(size=2000), rng.normal(size=20000)
    q = StaticCP(cal, 0.1).quantile()
    assert abs((test <= q).mean() - 0.9) < 0.02
    assert conformal_quantile([1, 2, 3], 0.01) == float("inf")


def test_aci_recovers_coverage_under_shift():
    rng = np.random.default_rng(1)
    cal = rng.normal(size=2000)
    s = rng.normal(loc=1.5, scale=2.0, size=6000)          # shifted stream
    st, aci = StaticCP(cal, 0.1), ACI(cal, 0.1, gamma=0.02)
    cov_s, cov_a, qs = [], [], []
    for i, x in enumerate(s):
        q = aci.quantile()
        qs.append(q)
        cov_a.append(x <= q)
        cov_s.append(x <= st.quantile())
        if i >= 20:
            aci.update(s[i - 20], qs[i - 20])
    assert np.mean(cov_s) < 0.7
    assert abs(np.mean(cov_a[1000:]) - 0.9) < 0.03


def test_ego_disp_stops():
    assert np.isclose(ego_disp(np.array(10.0), np.array(-5.0), np.array(5.0)), 10.0)     # stops after 2 s, 10 m
    assert np.isclose(ego_disp(np.array(10.0), np.array(0.0), np.array(1.0)), 10.0)


def test_kkt_shield_feasible_and_minimal():
    rng = np.random.default_rng(2)
    N = 500
    v = rng.uniform(0, 30, N)
    a_nom = rng.uniform(-3, 1.5, N)
    tau = DT * np.arange(1, H_PRED + 1)[None]
    room = rng.uniform(0.5, 60, (N, 1)) + rng.uniform(0, 30, (N, 1)) * tau        # obstacle moving away or still
    a, _ = kkt_shield(a_nom, v, room)
    disp = ego_disp(v[:, None], a[:, None], tau)
    ok = a > -9.0 + 1e-9                                                            # not saturated at a_min
    assert np.all(disp[ok] <= room[ok] + 1e-6)
    # minimal: wherever a_nom itself is feasible it is returned unchanged
    feas = np.all(ego_disp(v[:, None], a_nom[:, None], tau) <= room, 1)
    assert np.allclose(a[feas], a_nom[feas])
    # and a tiny step above the solution violates some constraint (the bound is tight)
    tight = ~feas & ok
    d2 = ego_disp(v[tight, None], a[tight, None] + 1e-3, tau)
    assert np.all(np.any(d2 > room[tight] - 1e-6, 1))


def test_cbf_qp_returns_nominal_when_safe():
    assert abs(cbf_qp(1.0, 10.0, 80.0, 15.0) - 1.0) < 1e-4
    assert cbf_qp(1.0, 20.0, 5.0, 0.0) < 0.0


def test_world_and_dataset():
    w = World(8, 100, True, np.random.default_rng(0))
    for _ in range(100):
        w.step(np.zeros(8))
    assert w.obs_hist().shape == (8, H_OBS, 9)
    d = rollout_dataset(16, 80, False, seed=0)
    assert d["obs"].shape[1:] == (H_OBS, 9) and d["gap"].shape[1] == H_PRED
    assert np.all(d["gap"] <= 80.0)
