import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ob.model import (GeometryAdapter, HistoryEstimator, ObsBridgeNet, curriculum_mix, curriculum_p,  # noqa: E402
                      min_ade_fde)
from ob.scene import N_FEAT, N_MAX, T_FUT, T_OBS, from_ego, make_sample, to_ego  # noqa: E402


def batch(B=3):
    s = [make_sample(np.random.default_rng(i)) for i in range(B)]
    return {k: torch.from_numpy(np.stack([x[k] for x in s])) for k in s[0]}


def test_sample_shapes_and_invisible_zeros():
    d = make_sample(np.random.default_rng(0))
    assert d["feats"].shape == (N_MAX, T_OBS, N_FEAT) and d["fut"].shape == (N_MAX, T_FUT, 2)
    inv = ~d["vis"]
    assert np.all(d["feats"][inv] == 0)
    assert np.all(d["feats"][d["vis"], 6] == 1)


def test_frames_roundtrip():
    p = np.random.default_rng(1).normal(size=(5, 2))
    e, y = np.array([3.0, -1.0]), 0.7
    assert np.allclose(from_ego(to_ego(p, e, y), e, y), p)


def test_detections_live_in_the_t0_frame():
    # visible detections (t0 frame, after odometry) must sit near the clean history: median error well under 1 m
    errs = []
    for i in range(20):
        d = make_sample(np.random.default_rng(100 + i))
        errs.append(np.linalg.norm(d["feats"][..., :2] - d["hist"], axis=-1)[d["vis"]])
    assert np.median(np.concatenate(errs)) < 0.5


def test_curriculum_schedule_and_mix():
    assert curriculum_p(0, 100) == 0.0 and curriculum_p(100, 100) == 1.0
    assert 0 < curriculum_p(35, 100) < 1
    c, e = torch.zeros(4, 10, T_OBS, 2), torch.ones(4, 10, T_OBS, 2)
    assert torch.all(curriculum_mix(c, e, 0.0) == 0) and torch.all(curriculum_mix(c, e, 1.0) == 1)
    m = curriculum_mix(c, e, 0.5)
    assert torch.all((m[..., 0, 0][..., None, None] == m))                       # agent-wise: whole history swaps


def test_adapter_is_identity_at_init():
    a = GeometryAdapter(64)
    m = torch.randn(2, 10, 64)
    assert torch.allclose(a(m, torch.randn(2, 10, T_OBS, N_FEAT), torch.randn(2, 10, 2)), m)


def test_estimator_shape():
    b = batch()
    assert HistoryEstimator()(b["feats"]).shape == (3, N_MAX, T_OBS, 2)


def test_padding_does_not_leak():
    torch.manual_seed(0)
    m = ObsBridgeNet().eval()
    b = batch(1)
    msk = b["mask"].clone(); msk[0, :] = False; msk[0, :2] = True
    c1, _ = m.context(b["hist"], b["feats"], msk)
    h2 = b["hist"].clone(); h2[0, 2:] += 50.0                                   # move padded agents far away
    c2, _ = m.context(h2, b["feats"], msk)
    assert torch.allclose(c1[0, :2], c2[0, :2], atol=1e-5)


def test_sample_shape_and_anchor():
    m = ObsBridgeNet().eval()
    b = batch(2)
    p = m.sample(b["hist"], b["feats"], b["mask"], k=5, steps=3)
    assert p.shape == (2, N_MAX, 5, T_FUT, 2) and torch.isfinite(p).all()


def test_min_ade_fde_picks_best():
    fut = torch.zeros(1, 1, T_FUT, 2)
    pred = torch.stack([torch.ones(T_FUT, 2) * 3, torch.ones(T_FUT, 2) * 0.1])[None, None]
    a, f = min_ade_fde(pred, fut, torch.ones(1, 1, dtype=torch.bool))
    assert abs(a.item() - 0.1 * np.sqrt(2)) < 1e-5 and abs(f.item() - 0.1 * np.sqrt(2)) < 1e-5


def test_loss_backprop():
    m = ObsBridgeNet()
    b = batch(2)
    l = m.loss(b["hist"], b["feats"], b["fut"], b["mask"])
    l.backward()
    assert torch.isfinite(l) and m.flow.net[0].weight.grad is not None
