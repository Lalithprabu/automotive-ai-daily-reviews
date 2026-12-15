import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pado.metrics import PanopticMeter  # noqa: E402
from pado.models import (VARIANTS, Lift, PanopticOcc, compute_loss, lift_tables, panoptic, soft_box,  # noqa: E402
                         soft_boxes)
from pado.scenes import (CENT, IMG_H, IMG_W, NX, NY, NZ, RAYS, build_split, make_scene, project,  # noqa: E402
                         render)

torch.set_num_threads(1)
D = build_split(4, 7)


def batch():
    return dict(imgs=torch.as_tensor(D["imgs"]).permute(0, 1, 4, 2, 3).float() / 255 - 0.5,
                sem=torch.as_tensor(D["sem"]), inst=torch.as_tensor(D["inst"]),
                boxes=torch.as_tensor(D["boxes"]), n_obj=torch.as_tensor(D["n_obj"]))


def test_scene_consistency():
    rng = np.random.default_rng(0)
    for _ in range(5):
        s = make_scene(rng)
        assert s["sem"].shape == (NX, NY, NZ)
        assert (s["sem"][:, :, 0] > 0).all()                              # ground layer everywhere
        ids = np.unique(s["inst"][s["inst"] > 0])
        assert len(ids) == s["n_obj"]                                     # every object has voxels
        for k in ids:                                                      # one class per instance
            assert len(np.unique(s["sem"][s["inst"] == k])) == 1


def test_projection_matches_rays():
    # a point along a pixel's ray must project back onto that pixel
    for c in range(4):
        for (v, u) in [(5, 10), (20, 48), (35, 90)]:
            p = np.array([0, 0, 2.0]) + 7.0 * RAYS[c, v, u]
            uv, dist, ok = project(p[None])
            assert ok[c, 0]
            assert abs(uv[c, 0, 0] - u) < 1e-3 and abs(uv[c, 0, 1] - v) < 1e-3
            assert abs(dist[c, 0] - 7.0) < 1e-4


def test_lift_tables_cover_visible_voxels():
    cam, valid, grid, lo, w = lift_tables()
    s = make_scene(np.random.default_rng(3))
    _, _, vis = render(s)
    assert valid.numpy().reshape(NX, NY, NZ)[vis].mean() > 0.9          # visible voxels are lifted (seams excepted)
    assert (grid[valid].abs() <= 1.05).all()


def test_forward_shapes_all_variants():
    b = batch()
    for v in VARIANTS:
        m = PanopticOcc(v)
        out = m(b["imgs"])
        assert out["occ"].shape == (4, 7, NX, NY, NZ)
        if v != "occ_center":
            assert out["box"].shape == (4, 20, 8) and out["cls"].shape == (4, 20, 3)
        L = compute_loss(m, out, b)
        assert all(torch.isfinite(x) for x in L.values())


def test_alignment_loss_reaches_box_and_occupancy():
    torch.manual_seed(0)
    m = PanopticOcc("pado")
    b = batch()
    out = m(b["imgs"])
    L = compute_loss(m, out, b)
    assert "align" in L
    g_box = torch.autograd.grad(L["align"], out["box"], retain_graph=True)[0]
    g_occ = torch.autograd.grad(L["align"], out["occ"], retain_graph=True)[0]
    assert g_box.abs().sum() > 0 and g_occ.abs().sum() > 0


def test_tokens_start_as_identity():
    torch.manual_seed(0)
    m = PanopticOcc("pado")
    feat = torch.randn(8, 32, 20, 48)
    D_, O = torch.randn(2, 20, 64), torch.randn(2, 256, 64)
    f2, T = m.tok(D_, torch.zeros_like(D_), O, torch.zeros_like(O), feat)
    assert torch.allclose(f2, feat) and T.shape == (2, 8, 64)


def test_soft_box_vectorised_matches_single():
    box = torch.tensor([[1.0, 2.0, 1.25, math.log(4.5), math.log(1.9), math.log(1.5), 0.3, 0.95]])
    box[:, 6:] = torch.nn.functional.normalize(box[:, 6:], dim=-1)
    pts = torch.randn(50, 3) * 3
    assert torch.allclose(soft_boxes(box, pts)[0], soft_box(box[0], pts), atol=1e-6)


def test_panoptic_outputs():
    m = PanopticOcc("pado").eval()
    b = batch()
    res = panoptic(m, m(b["imgs"]))
    assert len(res) == 4 and res[0]["sem"].shape == (NX, NY, NZ)
    for r in res:                                                         # instances only on thing voxels
        assert np.isin(r["sem"][r["inst"] > 0], (5, 6)).all()


def test_metric_perfect_prediction():
    m = PanopticMeter()
    for j in range(4):
        n = int(D["n_obj"][j])
        seen = set(np.unique(D["inst"][j][D["vis"][j]]).tolist())
        dets = [(float(D["boxes"][j, k, 0]), float(D["boxes"][j, k, 1]), int(D["boxes"][j, k, 7]), 0.9)
                for k in range(n) if k + 1 in seen]
        m.add(D["sem"][j], D["inst"][j], D["sem"][j], D["inst"][j], D["vis"][j], dets, D["boxes"][j], n,
              [tuple(D["boxes"][j, k]) for k in range(n)])
    s = m.summary()
    assert abs(s["PQ"] - 1) < 1e-9 and abs(s["mIoU"] - 1) < 1e-9 and s["merges_per100"] == 0
    assert s["mAP"] > 0.99 and s["agreement"] > 0.99


def test_metric_detects_merge():
    sem = D["sem"][0].copy()
    inst = D["inst"][0].copy()
    cars = [k for k in range(int(D["n_obj"][0])) if D["boxes"][0, k, 7] == 5]
    if len(cars) < 2:
        return
    merged = inst.copy()
    merged[merged == cars[1] + 1] = cars[0] + 1
    m = PanopticMeter()
    vis = np.ones_like(D["vis"][0])
    m.add(sem, merged, sem, inst, vis, [], D["boxes"][0], int(D["n_obj"][0]))
    s = m.summary()
    assert s["merges_per100"] > 0 and s["PQ_car"] < 1
