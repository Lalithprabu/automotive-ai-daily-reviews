import numpy as np
import torch

from batpriors.models import K, NB, BATPriors, build_model, footprint_points, kmeans_anchors, loss_fn
from batpriors.scenes import (EGO_L, EGO_W, H_PX, LANE_W, T, W_PX, expert, generate, label_traj, make_traj,
                              rasterize, sample_scene, scene_at, score)


def _batch(n=8, seed=7):
    D = generate(n, seed)
    r = torch.from_numpy(D["raster"].astype(np.float32) / 255)
    e = torch.from_numpy(D["ego"])
    return D, r, e


def test_labels_of_nominal_behaviours():
    for b in range(9):
        lat, lon = divmod(b, 3)
        a = {0: 1.4, 1: 0.0, 2: -2.0}[lon]
        tr = make_traj(10.0, a, {0: 1.0, 1: 0.0, 2: -1.0}[lat], 3.4)
        assert label_traj(tr, 10.0) == b


def test_score_flags_collision_and_offroad():
    sc = dict(v0=10.0, agents=np.zeros((10, 5), np.float32), n_agents=1, road=(-1.75, 5.25),
              closure=np.zeros(4, np.float32), has_closure=False, best_progress=30.0)
    sc["agents"][0] = [20.0, 0.0, 0.0, 4.6, 1.9]                          # stopped car 20 m ahead
    cruise = make_traj(10.0, 0.0, 0.0, 3.2)
    brake = make_traj(10.0, -3.5, 0.0, 3.2)
    right = make_traj(10.0, 0.0, -1.0, 3.2)                               # no lane on the right
    s = score(np.stack([cruise, brake, right]), sc)
    assert s["nc"][0] == 0 and s["nc"][1] == 1
    assert s["dac"][2] == 0 and s["dac"][1] == 1


def test_expert_demo_is_feasible_and_labelled():
    rng = np.random.default_rng(0)
    n = 0
    while n < 20:
        sc = sample_scene(rng)
        ex = expert(sc, rng)
        if ex is None:
            continue
        n += 1
        assert ex["feasible"][ex["label"]]
        s = score(ex["demo"][None], sc)
        assert s["nc"][0] == 1 and s["dac"][0] == 1


def test_raster_shape_and_ego_lane_drivable():
    sc = sample_scene(np.random.default_rng(3))
    R = rasterize(sc)
    assert R.shape == (4, H_PX, W_PX) and R.dtype == np.uint8
    assert R[0, H_PX // 2, 20] == 255                                     # just behind the ego, on its lane


def test_footprint_points_geometry():
    tr = torch.tensor([[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0], [25.0, 0.0], [30.0, 0.0]]])
    p = footprint_points(tr)                                              # (1, T, 6, 2)
    assert p.shape == (1, T, 6, 2)
    assert torch.allclose(p[0, 0, 1], torch.tensor([5.0 + EGO_L / 2, 0.0]))
    assert torch.allclose(p[0, 0, 2], torch.tensor([5.0 + EGO_L / 2, EGO_W / 2]))
    assert footprint_points(tr, geometry=False).shape == (1, T, 1, 2)


def test_batpriors_shapes():
    D, r, e = _batch()
    m = BATPriors()
    o = m(r, e)
    assert o["beh_logit"].shape == (8, NB)
    assert o["prior"].shape == (8, NB, K, T, 2) and o["refined"].shape == (8, NB, K, T, 2)
    assert o["cands"].shape == (8, NB * K, T, 2) and o["select"].shape == (8, T, 2)
    assert torch.allclose(o["cand_logp"].exp().sum(-1), torch.ones(8), atol=1e-4)


def test_all_variants_backprop():
    D, r, e = _batch()
    anchors = kmeans_anchors(D["demo"], k=NB * K, iters=2) if len(D["demo"]) >= NB * K else np.repeat(D["demo"], 5, 0)[:NB * K]
    ai = torch.zeros(8, dtype=torch.long)
    for v in ("regress", "wta", "anchors", "bat_noref", "bat_centre", "bat_last", "bat_full"):
        m = build_model(v, anchors)
        loss = loss_fn(v, m(r, e), torch.from_numpy(D["demo"]), torch.from_numpy(D["label"]).long(), ai)
        loss.backward()
        assert torch.isfinite(loss)


def test_refiner_sees_the_map():
    """Changing the BEV map changes the refined plan but not the behaviour priors' kinematic base."""
    D, r, e = _batch(2)
    torch.manual_seed(0)
    m = BATPriors().eval()
    with torch.no_grad():
        a = m(r, e)["refined"]
        r2 = r.clone()
        r2[:, 2] = 1.0                                                    # agents everywhere
        b = m(r2, e)["refined"]
    assert (a - b).abs().max() > 1e-4


def test_only_demonstrated_behaviour_is_regressed():
    D, r, e = _batch(4)
    m = BATPriors(refine=False)
    out = m(r, e)
    out["prior"].retain_grad()
    loss_fn("bat_noref", out, torch.from_numpy(D["demo"]), torch.from_numpy(D["label"]).long()).backward()
    g = out["prior"].grad.abs().sum((2, 3, 4))                            # (B, 9)
    for i, lab in enumerate(D["label"]):
        others = [b for b in range(NB) if b != lab]
        assert g[i, others].sum() == 0 and g[i, lab] > 0


def test_scene_roundtrip():
    D = generate(3, 11)
    sc = scene_at(D, 0)
    s = score(D["demo"][:1], sc)
    assert s["pdms"][0] > 0.5
