"""pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from octr.model import (OCTR2A, BEVProjector, GRUForecaster, constant_velocity, ipm_fusion,  # noqa: E402
                        soft_overlap_loss)
from octr.sim import (CLASSES, T_FUT, T_OBS, TOK, box_corners, detect, light, make_cameras, make_path,  # noqa: E402
                      match, simulate, to_frames, windows, make_split)


def test_camera_projection_roundtrip():
    """project() then ipm() of a ground point returns the same point (both cameras)."""
    for cam in make_cameras():
        P = np.array([[3.0, -4.0, 0.0], [-10.0, 6.0, 0.0], [0.0, 0.0, 0.0]])
        uv, z = cam.project(P)
        assert (z > 0).all()
        assert np.allclose(cam.ipm(uv), P[:, :2], atol=1e-6)


def test_ipm_bias_is_toward_camera():
    """For a car, the bottom-centre of its 2-D box back-projects to a ground point nearer the camera than the
    car's centre, and the two opposite-corner cameras err in opposite directions."""
    cams = make_cameras()
    X = np.array([[0.0, 0.0, 0.3, 1.0]], np.float32)
    errs = []
    for cam in cams:
        d = detect(cam, X, np.array([0]), np.random.default_rng(0), px_sigma=0, rel_sigma=0, p_miss=0, p_flip=0)
        b = d[0][0]
        g = cam.ipm(np.array([(b[0] + b[2]) / 2, b[3]]))
        assert np.linalg.norm(g - cam.pos[:2]) < np.linalg.norm(cam.pos[:2])
        errs.append(g)
    assert np.dot(errs[0], errs[1]) < 0


def test_paths_are_continuous_and_rotated():
    for arm in range(4):
        for turn in ("straight", "left", "right"):
            p = make_path(arm, turn)
            assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() < 0.15
    assert np.allclose(make_path(1, "straight")[0], make_path(0, "straight")[0] @ np.array([[0, -1], [1, 0]]).T)


def test_signal_phases_are_exclusive():
    for t in np.linspace(0, 100, 401):
        assert light(0, t) or light(1, t)


def test_matching_recovers_identity_without_noise():
    cams = make_cameras()
    X = np.array([[5, 3, 0, 1], [-6, 4, 1.5, 1], [2, -9, 0.2, 1]], np.float32)
    cls = np.array([0, 0, 3])
    r = np.random.default_rng(0)
    kw = dict(px_sigma=0, rel_sigma=0, p_miss=0, p_flip=0)
    pairs = match(cams, detect(cams[0], X, cls, r, **kw), detect(cams[1], X, cls, r, **kw))
    assert sorted(pairs) == [(0, 0), (1, 1), (2, 2)]


def test_overlap_loss_properties():
    z = torch.zeros(1, 2)
    vals = [float(soft_overlap_loss(torch.tensor([[d, 0.0]]), z)) for d in (0.0, 0.5, 2.0, 10.0, 100.0)]
    assert vals[0] == 0.0 and all(a < b for a, b in zip(vals[:-1], vals[1:])) and vals[-1] <= 1.0
    # bounded gradient for outliers (unlike L2)
    p = torch.tensor([[30.0, 0.0]], requires_grad=True)
    soft_overlap_loss(p, z).backward()
    assert p.grad.abs().max() < 1e-3


def test_projector_masks_missing_view():
    """With view B absent, changing view B's token must not change the output."""
    torch.manual_seed(0)
    net = BEVProjector().eval()
    tok = torch.randn(4, 2, TOK)
    tok[..., 8] = 1.0
    tok[:, 1, 8] = 0.0
    a = net(tok, torch.zeros(4, dtype=torch.long))
    tok2 = tok.clone()
    tok2[:, 1, :8] += 5.0
    assert torch.allclose(a, net(tok2, torch.zeros(4, dtype=torch.long)), atol=1e-5)


def test_shapes_and_cv():
    tok = torch.randn(3, T_OBS, 2, TOK)
    tok[..., 8] = 1.0
    tr, fu = OCTR2A(BEVProjector(), GRUForecaster())(tok, torch.zeros(3, T_OBS, dtype=torch.long))
    assert tr.shape == (3, T_OBS, 2) and fu.shape == (3, T_FUT, 2)
    h = torch.arange(T_OBS, dtype=torch.float32)[None, :, None].repeat(1, 1, 2)
    assert torch.allclose(constant_velocity(h)[0, :, 0], torch.arange(T_OBS, T_OBS + T_FUT, dtype=torch.float32))
    assert ipm_fusion(tok[:, 0]).shape == (3, 2)


def test_simulation_and_windows():
    D = make_split(5, 40.0)
    assert D["tok"].shape[-1] == TOK and D["obs"].any()
    assert not (D["obs"] & (D["X"][..., 3] == 0)).any()          # only in-scene agents are observed
    W = windows(D)
    i, t0 = W[0]
    assert D["obs"][i, t0:t0 + T_OBS].all() and (D["X"][i, t0:t0 + T_OBS + T_FUT, 3] > 0).all()


def test_box_corners_dims():
    C = box_corners(np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0]))[0]
    assert np.isclose(C[:, 0].max() - C[:, 0].min(), 4.5) and np.isclose(C[:, 2].max(), 1.5)
    assert len(CLASSES) == 4
