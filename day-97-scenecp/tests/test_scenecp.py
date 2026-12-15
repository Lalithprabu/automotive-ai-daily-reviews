import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scenecp.models import (BoxRefiner, axis_excess, box_targets, corners, decode, expand, hierarchical_cp, losses,
                            object_cp, scales, scene_cp, scores)
from scenecp.world import N_PTS, make_scene


def rand_boxes(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.cat([torch.rand(n, 2, generator=g) * 40, 1 + 4 * torch.rand(n, 2, generator=g),
                      (torch.rand(n, 1, generator=g) - 0.5) * 6], 1)


def test_excess_zero_for_identical_boxes():
    b = rand_boxes(50)
    assert torch.allclose(axis_excess(b, b), torch.zeros(50, 2), atol=1e-4)


def test_expanding_by_excess_contains_truth():
    pred = rand_boxes(200, 1)
    gt = pred + torch.randn(200, 5) * torch.tensor([0.3, 0.3, 0.2, 0.1, 0.05])
    gt[:, 2:4] = gt[:, 2:4].clamp_min(0.5)
    e = axis_excess(pred, gt).numpy()
    grown = torch.from_numpy(expand(pred.numpy(), np.ones((200, 2)), 0.0))
    grown[:, 2] = pred[:, 2] + 2 * torch.from_numpy(e[:, 0]).clamp_min(0) + 1e-4
    grown[:, 3] = pred[:, 3] + 2 * torch.from_numpy(e[:, 1]).clamp_min(0) + 1e-4
    assert (axis_excess(grown.float(), gt) <= 1e-3).all()


def test_decode_inverts_targets_for_position_and_size():
    prop = rand_boxes(30, 2)
    gt = prop + torch.randn(30, 5) * 0.3
    gt[:, 2:4] = gt[:, 2:4].abs() + 0.5
    t = box_targets(prop, gt)
    t[:, 4] = 0.0                                                     # yaw goes through tanh; skip it here
    out = decode(prop, t)
    assert torch.allclose(out[:, :4], gt[:, :4], atol=1e-4)


def _scene_scores(rng, J):
    n = rng.integers(3, 15, J)
    scene = np.repeat(np.arange(J), n)
    eff = rng.normal(0, 1, J)[scene]                                  # shared scene effect -> clustered misses
    return eff + rng.normal(0, 1, len(scene)), scene


def test_scene_cp_guarantee_holds_empirically():
    rng = np.random.default_rng(0)
    ok = []
    for _ in range(200):
        s, sc = _scene_scores(rng, 300)
        q = scene_cp(s, sc, 0.9, 0.1)
        s2, sc2 = _scene_scores(rng, 300)
        frac = np.bincount(sc2, s2 <= q) / np.bincount(sc2)
        ok.append((frac >= 0.9).mean())
    assert np.mean(ok) >= 0.89


def test_object_cp_covers_objects_but_not_scenes_under_clustering():
    rng = np.random.default_rng(1)
    s, sc = _scene_scores(rng, 2000)
    q = object_cp(s[: len(s) // 2], 0.9)
    s2, sc2 = s[len(s) // 2:], sc[len(s) // 2:]
    assert abs((s2 <= q).mean() - 0.9) < 0.02
    _, inv = np.unique(sc2, return_inverse=True)
    frac = np.bincount(inv, s2 <= q) / np.bincount(inv)
    assert (frac >= 0.9).mean() < 0.8


def test_hierarchical_equals_object_cp_for_equal_scene_sizes():
    rng = np.random.default_rng(2)
    scene = np.repeat(np.arange(400), 8)
    s = rng.normal(size=len(scene))
    assert abs(hierarchical_cp(s, scene, 0.9) - object_cp(s, 0.9)) < 0.05


def test_model_shapes_and_positive_scales():
    m = BoxRefiner(32, 1)
    pts, mask, glob = torch.randn(7, N_PTS, 2), torch.rand(7, N_PTS) > 0.5, torch.randn(7, 10)
    res, sig = m(pts, mask, glob)
    assert res.shape == (7, 5) and sig.shape == (7, 2) and (sig > 0).all()


def test_scale_loss_does_not_touch_box_regressor():
    m = BoxRefiner(32, 1)
    b = dict(pts=torch.randn(16, N_PTS, 2), mask=torch.ones(16, N_PTS, dtype=torch.bool), glob=torch.randn(16, 10),
             prop=rand_boxes(16, 3), gt=rand_boxes(16, 4))
    _, l_sig = losses(m, b)
    l_sig.backward()
    assert m.box.weight.grad is None or m.box.weight.grad.abs().sum() == 0
    assert m.scale[0].weight.grad.abs().sum() > 0


def test_per_axis_scores_and_scales_agree():
    e = np.array([[0.2, 0.1], [-0.1, 0.3]])
    sig = np.array([[0.4, 0.1], [0.2, 0.3]])
    s = scores(e, sig, "axis")
    k = scales(sig, "axis")
    assert np.all((e <= s[:, None] * k + 1e-9))                     # margin q = s_i * sigma covers exactly


def test_world_detected_objects_have_points():
    sc = make_scene(np.random.default_rng(5), n_obj=12)
    assert len(sc["cls"]) > 0 and (sc["mask"].sum(1) >= 3).all()
