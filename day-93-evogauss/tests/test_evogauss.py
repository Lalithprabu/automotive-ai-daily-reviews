import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evogauss.models import (ConvGRUWorld, EvoGaussLite, chamfer, lc_pairs, local_consistency, occ_from_log1m,  # noqa: E402
                             render)
from evogauss.sim import G, NC, NMAX, T_FUT, make_sample, make_scene, splat  # noqa: E402


def _sample(seed=0, sensor="fusion"):
    rng = np.random.default_rng(seed)
    return make_sample(make_scene(rng), 0.0, np.random.default_rng(seed + 1), sensor)


def _batch(s):
    b = {k: torch.from_numpy(np.ascontiguousarray(v[None])) for k, v in s.items()}
    b["raster"] = b["raster"].float() / 255
    return b


def test_sample_shapes():
    s = _sample()
    assert s["raster"].shape == (3, NC, G, G)
    assert s["occ"].shape == (len(T_FUT) + 1, NC, G, G)
    assert s["gpos"].shape == (NMAX, 2) and s["gfut"].shape == (len(T_FUT), NMAX, 2)
    assert s["gmask"].sum() > 20


def test_torch_renderer_matches_numpy():
    s = _sample(3)
    m = s["gmask"]
    ref = splat(s["gpos"][m], s["gcls"][m], s["gopa"][m])
    b = _batch(s)
    got = occ_from_log1m(render(b["gpos"], b["gopa"], b["gcls"], b["gmask"].float())).view(NC, G, G).numpy()
    assert np.abs(got - ref).max() < 2e-3          # truncated 5 x 5 window vs full-grid numpy splat


def test_local_consistency_invariant_to_rigid_motion():
    torch.manual_seed(0)
    mu0 = torch.randn(2, 30, 2) * 2
    cls = torch.zeros(2, 30, dtype=torch.long)
    al = torch.full((2, 30), 0.9)
    mask = torch.ones(2, 30, dtype=torch.bool)
    A, d0 = lc_pairs(mu0, cls, al, mask)
    th = 0.7
    R = torch.tensor([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=torch.float32)
    rigid = torch.stack([mu0 @ R.T + torch.tensor([5.0, -3.0]) * (k + 1) for k in range(6)], 1)
    assert local_consistency(rigid, A, d0) < 1e-4          # float32 cdist round-off
    warped = rigid.clone()
    warped[..., 0] *= 1.3
    assert local_consistency(warped, A, d0) > 0.05


def test_lc_pairs_respect_class_and_radius():
    mu0 = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [0.5, 0.5]]])
    cls = torch.tensor([[0, 0, 0, 1]])
    A, _ = lc_pairs(mu0, cls, torch.full((1, 4), 0.9), torch.ones(1, 4, dtype=torch.bool))
    assert A[0, 0, 1] and not A[0, 0, 2] and not A[0, 0, 3] and not A[0, 0, 0]


def test_chamfer_zero_when_gaussians_on_cells():
    occ = torch.zeros(1, NC, G * G)
    occ[0, 0, 10 * G + 20] = 1
    x, y = -24 + 20.5, 24 - 10.5
    mu = torch.tensor([[[x, y]]])
    val = chamfer(mu, torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool), occ)
    assert float(val) < 1e-2


def test_models_forward_shapes_and_grad():
    s = _sample(5)
    b = _batch(s)
    m = EvoGaussLite()
    mu, al, ego = m(b["raster"], b["gpos"], b["gcls"], b["gopa"], b["gmask"], b["ego_hist"])
    assert mu.shape == (1, len(T_FUT), NMAX, 2) and al.shape == (1, len(T_FUT), NMAX) and ego.shape == (1, len(T_FUT), 2)
    occ = occ_from_log1m(render(mu[:, -1], al[:, -1], b["gcls"], b["gmask"].float()))
    occ.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
    d = ConvGRUWorld()
    lg, eg = d(b["raster"], b["ego_hist"])
    assert lg.shape == (1, len(T_FUT), NC, G, G) and eg.shape == (1, len(T_FUT), 2)


def test_padding_gaussians_do_not_move_or_render():
    s = _sample(7)
    b = _batch(s)
    m = EvoGaussLite()
    with torch.no_grad():
        for p in m.delta.parameters():
            p.add_(0.1)
        mu, al, _ = m(b["raster"], b["gpos"], b["gcls"], b["gopa"], b["gmask"], b["ego_hist"])
    pad = ~b["gmask"][0]
    if pad.any():
        assert torch.allclose(mu[0, -1][pad], b["gpos"][0][pad])


def test_camera_only_init_is_less_complete():
    n = {"fusion": [], "camera": []}
    for seed in range(6):
        for sensor in n:
            s = _sample(seed, sensor)
            n[sensor].append((s["gmask"] & (s["gcls"] == 0)).sum())
    assert np.mean(n["camera"]) < np.mean(n["fusion"])           # camera-only perception misses more vehicles
