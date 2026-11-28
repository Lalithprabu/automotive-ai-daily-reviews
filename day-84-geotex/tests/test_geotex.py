import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gt.model import (D_LAT, ChannelAE, Forecaster, GeoTexAE, HeightUnfold, iou_counts, iou_from_counts,  # noqa: E402
                      shift_latent, target_referenced_residuals)
from gt.scene import N_CLS, T_FUT, T_OBS, X, Y, Z, rollout  # noqa: E402


def test_scene_shapes_and_classes():
    occ, dx, ex = rollout(np.random.default_rng(0), 12)
    assert occ.shape == (12, Z, X, Y) and dx.shape == (12,) and ex.shape == (12,)
    assert occ.max() < N_CLS and dx[0] == 0 and (dx[1:] > 0).all()
    assert (occ[:, 0] > 0).all()                       # the ground layer is always occupied


def test_scene_has_hollow_columns():
    """Trees and gantries give columns with occupied voxels ABOVE empty ones (the height pattern GeoTex targets)."""
    occ, _, _ = rollout(np.random.default_rng(1), 30)
    hollow = 0
    for t in range(0, 30, 5):
        g = occ[t] > 0
        for z in range(2, Z):
            hollow += int((g[z] & ~g[z - 1] & g[0]).sum())
    assert hollow > 0


def test_agents_flag_keeps_rng_stream():
    a = rollout(np.random.default_rng(7), 9)
    b = rollout(np.random.default_rng(7), 9, agents=True)
    assert (a[0] == b[0]).all() and len(b[3]) == 9


def test_autoencoders_shapes():
    occ = torch.randint(0, N_CLS, (2, Z, X, Y))
    for M in (ChannelAE, GeoTexAE):
        m = M()
        z = m.encode(occ)
        assert z.shape == (2, D_LAT, X // 2, Y // 2)
        assert m.decode(z).shape == (2, N_CLS, Z, X, Y)


def test_height_unfold_is_content_dependent():
    u = HeightUnfold(16, 6)
    c1, c2 = torch.randn(1, 16, 4, 4), torch.randn(1, 16, 4, 4)
    f1, f2 = u(c1), u(c2)
    assert f1.shape == (1, 6, Z, 4, 4)
    a = u.alloc(c1).view(1, Z, u.k, 4, 4).softmax(2)
    assert torch.allclose(a.sum(2), torch.ones(1, Z, 4, 4))
    assert not torch.allclose(f1, f2)


def test_shift_latent_integer_shift_matches_roll():
    lat = torch.randn(1, 3, 16, 16)
    out = shift_latent(lat, torch.tensor([4.0]))       # 4 grid cells = 2 latent cells
    assert torch.allclose(out[:, :, :-2], lat[:, :, 2:], atol=1e-5)
    assert torch.allclose(out[:, :, -2:], torch.zeros(1, 3, 2, 16), atol=1e-6)


def test_target_referenced_residuals_cancel_static_scene():
    base = torch.randn(1, D_LAT, 40, 16)
    # three states of a static world seen from an ego moving 2 grid cells (1 latent cell) per step
    hist = torch.stack([base[:, :, 0:16], base[:, :, 1:17], base[:, :, 2:18]], 1)
    r = target_referenced_residuals(hist, torch.tensor([[0.0, 2.0, 2.0]]))
    assert r.shape == (1, 2 * D_LAT, 16, 16)
    assert r[:, :, :-2].abs().max() < 1e-5             # only the newly revealed far edge is non-zero


def test_forecaster_zero_init_is_ego_compensated_persistence():
    obs = torch.randn(2, T_OBS, D_LAT, 16, 16)
    dx = torch.full((2, T_OBS + T_FUT), 2.0)
    for mem, res in ((False, False), (True, True)):
        out = Forecaster(c=32, memory=mem, residual=res)(obs, dx)
        assert out.shape == (2, T_FUT, D_LAT, 16, 16)
        assert torch.allclose(out[:, 0], shift_latent(obs[:, -1], dx[:, T_OBS]), atol=1e-5)


def test_memory_is_built_once_from_observations():
    f = Forecaster(c=32, memory=True, residual=True)
    calls = []
    orig = f.mem.make
    f.mem.make = lambda *a: calls.append(1) or orig(*a)
    f(torch.randn(1, T_OBS, D_LAT, 16, 16), torch.ones(1, T_OBS + T_FUT))
    assert len(calls) == 1


def test_iou_counts():
    gt = torch.zeros(1, Z, X, Y, dtype=torch.long)
    gt[0, 0] = 1
    pred = gt.clone()
    pred[0, 1, :4, :4] = 6                             # 16 false-positive car voxels
    cnt = iou_counts(pred, gt)
    geo, miou, cls = iou_from_counts(cnt)
    assert cnt[0, 1] == 16 and cls[0] == 1.0 and cls[5] == 0.0
    assert abs(geo - X * Y / (X * Y + 16)) < 1e-9
