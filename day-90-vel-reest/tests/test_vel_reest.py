import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracknoise.features import build_batch, sample_index  # noqa: E402
from tracknoise.model import MTRLite, motion_metrics  # noqa: E402
from tracknoise.noise import corrupt, theory  # noqa: E402
from tracknoise.sim import T_HIST, make_split  # noqa: E402

D = make_split(12, seed=123)
PAST = D["trajs"][:, :, :T_HIST]
ONLY_POS = dict(HEAD_STD=0.0, VEL_STD=0.0, SIZE_STD=0.0, DROP_PROB=0.0, TRUNC_PROB=0.0, IDSWAP_PROB=0.0)


def test_level_zero_is_identity_and_ego_clean():
    x = corrupt(PAST, D["types"], dict(LEVEL=0.0), np.random.default_rng(0))
    assert np.allclose(x, PAST)
    y = corrupt(PAST, D["types"], dict(LEVEL=2.0), np.random.default_rng(0))
    assert np.allclose(y[:, 0], PAST[:, 0])                     # ego / SDC never corrupted
    assert not np.allclose(y[:, 1:, :, :2], PAST[:, 1:, :, :2])


def test_switches_isolate_position_and_velocity():
    off = corrupt(PAST, D["types"], dict(ONLY_POS, LEVEL=1.0, VEL_FROM_POS=False), np.random.default_rng(0))
    vel = corrupt(PAST, D["types"], dict(ONLY_POS, LEVEL=1.0, POS_FOR_VEL_ONLY=True), np.random.default_rng(0))
    assert np.allclose(off[..., 7:9], PAST[..., 7:9])           # offset only: velocities clean
    assert np.allclose(vel[..., 0:2], PAST[..., 0:2])           # velocity only: positions clean
    assert not np.allclose(vel[:, 1:, 2:, 7:9], PAST[:, 1:, 2:, 7:9])


def test_same_seed_same_draws_across_levels():
    a = corrupt(PAST, D["types"], dict(ONLY_POS, LEVEL=0.5), np.random.default_rng(5))
    b = corrupt(PAST, D["types"], dict(ONLY_POS, LEVEL=1.0), np.random.default_rng(5))
    da, db = a[:, 1:, :, :2] - PAST[:, 1:, :, :2], b[:, 1:, :, :2] - PAST[:, 1:, :, :2]
    assert np.allclose(2 * da, db, atol=1e-4)                   # jitter scales linearly with lambda


def test_closed_form_velocity_error():
    big = make_split(40, seed=7)
    p = big["trajs"][:, :, :T_HIST]
    x = corrupt(p, big["types"], dict(ONLY_POS, LEVEL=1.0, POS_RANGE_COEF=0.0, FORCE_FULL_REEST=True),
                np.random.default_rng(3))
    veh = big["types"] == 0
    veh[:, 0] = False
    sd = (x[..., 7:9] - p[..., 7:9])[veh][:, 2:].std()
    assert abs(sd - theory()["vel"]) / theory()["vel"] < 0.08


def test_kalman_and_least_squares_reduce_velocity_error():
    errs = {}
    for est in ("fd", "ls", "kf"):
        x = corrupt(PAST, D["types"], dict(ONLY_POS, LEVEL=1.0, FORCE_FULL_REEST=True, VEL_ESTIMATOR=est),
                    np.random.default_rng(1))
        errs[est] = np.abs(x[:, 1:, 3:, 7:9] - PAST[:, 1:, 3:, 7:9]).mean()
    assert errs["kf"] < errs["fd"] and errs["ls"] < errs["fd"]


def test_features_and_pathways():
    s, a = sample_index(D["target"])
    vel = corrupt(PAST, D["types"], dict(ONLY_POS, LEVEL=1.0, POS_FOR_VEL_ONLY=True), np.random.default_rng(0))
    b_full = build_batch(D["trajs"], vel, D["types"], D["poly"], D["pmask"], s, a)
    b_vel = build_batch(D["trajs"], vel, D["types"], D["poly"], D["pmask"], s, a, acc_from_clean=True)
    b_acc = build_batch(D["trajs"], vel, D["types"], D["poly"], D["pmask"], s, a, vel_feat_clean=True)
    b_cln = build_batch(D["trajs"], PAST, D["types"], D["poly"], D["pmask"], s, a)
    assert b_full["agent"].shape == (len(s), 14, T_HIST, 25)
    assert torch.allclose(b_vel["agent"][..., 23:25], b_cln["agent"][..., 23:25], atol=1e-4)   # acc clean
    assert torch.allclose(b_acc["agent"][..., 21:23], b_cln["agent"][..., 21:23], atol=1e-4)   # vel clean
    assert torch.allclose(b_full["gt"], b_cln["gt"], atol=1e-4)  # positions clean -> same frame
    # target sits at the origin of its own frame
    assert torch.allclose(b_cln["agent"][torch.arange(len(s)), b_cln["target"], -1, :2], torch.zeros(len(s), 2),
                          atol=1e-4)


def test_model_shapes_and_loss():
    s, a = sample_index(D["target"])
    b = build_batch(D["trajs"], PAST, D["types"], D["poly"], D["pmask"], s, a)
    m = MTRLite(K=6, anchors=np.random.randn(2, 6, 2) * 10)
    traj, logit = m(b)
    assert traj.shape == (len(s), 6, 80, 2) and logit.shape == (len(s), 6)
    loss, _ = m.loss(traj, logit, b)
    loss.backward()
    assert torch.isfinite(loss)


def test_metrics_perfect_and_bad():
    s, a = sample_index(D["target"])
    b = build_batch(D["trajs"], PAST, D["types"], D["poly"], D["pmask"], s, a)
    gt, gh, sp, ty = (b[k].numpy() for k in ("gt", "gt_heading", "gt_speed0", "target_type"))
    perfect = np.repeat(gt[:, None], 6, 1)
    perfect[:, 1:] += 50.0
    sc = np.tile(np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1]), (len(s), 1))
    m = motion_metrics(perfect, sc, gt, gh, sp, ty)
    assert m["minADE"] < 1e-5 and m["MissRate"] == 0 and m["mAP"] > 0.99
    bad = motion_metrics(perfect + 100.0, sc, gt, gh, sp, ty)
    assert bad["mAP"] == 0 and bad["MissRate"] == 1
