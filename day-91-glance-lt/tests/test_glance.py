import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pedcross.models import CUES, GlanceLite, LoRALinear, TrEPLite, VLMLite, add_lora, fuse  # noqa: E402
from pedcross.protocol import THETAS, evaluate, stratified_halves  # noqa: E402
from pedcross.sim import OBS, attributes, bbox, idx_of, render_crop, simulate_track  # noqa: E402


def test_crosser_steps_off_at_event():
    rng = np.random.default_rng(0)
    for _ in range(30):
        tr = simulate_track(rng, crosser=True)
        i0 = idx_of(0.0)
        assert tr["x_side"][i0 - 1] >= -1e-6 and tr["x_side"][i0 + 2] < 0.0
        tr = simulate_track(rng, crosser=False)
        assert (tr["x_side"] > 0).all()


def test_motion_only_late_for_crossers():
    """At 3-4 s a crosser is not yet walking towards the road (the paper's premise)."""
    rng = np.random.default_rng(1)
    out = [attributes(simulate_track(rng, True), idx_of(3.5))["moving_out"] for _ in range(200)]
    assert np.mean(out) < 0.05


def test_render_shapes_and_box():
    rng = np.random.default_rng(2)
    tr = simulate_track(rng, True)
    img = render_crop(tr, idx_of(2.0), rng)
    assert img.shape == (48, 48, 3) and img.dtype == np.uint8
    b = bbox(tr, idx_of(2.0))
    assert b[2] > b[0] and b[3] > b[1]


def test_lora_starts_at_base_and_freezes():
    base = torch.nn.Linear(8, 8)
    x = torch.randn(3, 8)
    ref = base(x)
    lora = LoRALinear(base, r=2)
    assert torch.allclose(lora(x), ref)
    assert not base.weight.requires_grad and lora.A.requires_grad


def test_glance_shapes_and_trainable():
    vlm = VLMLite()
    g = GlanceLite(vlm, CUES, r=4)
    img = torch.randint(0, 255, (2, OBS, 3, 48, 48)).float()
    sp = torch.tensor([[5.0, 4.0], [3.0, 3.0]])
    logit, attn = g(img, sp, return_attn=True)
    assert logit.shape == (2,) and attn[0].shape == (2, 4, len(CUES) + 1, OBS * 36)
    trainable = {n for n, p in g.named_parameters() if p.requires_grad}
    assert all(("A" in n.split(".")[-1] or "B" in n.split(".")[-1] or n.startswith("yes")) for n in trainable)
    g0 = GlanceLite(VLMLite(), (), r=4)                 # no-cue prompt: answer query only
    assert g0(img, sp).shape == (2,)


def test_trep_shapes():
    m = TrEPLite(c_in=11)
    assert m(torch.randn(4, OBS, 11)).shape == (4,)


def test_protocol_perfect_and_fusion():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.4).astype(int)
    r = evaluate(y, y * 0.8 + 0.1)
    assert r["AUC"][0] == 1.0 and r["F1"][0] == 1.0
    # useless first stream, perfect second stream: beta = 0 (ties -> smallest beta, as in the paper)
    r = evaluate(y, rng.random(400), y * 0.8 + 0.1)
    assert r["beta"][0] == 0.0 and r["F1"][0] == 1.0
    assert np.isclose(fuse(np.ones(3), np.zeros(3), 0.3), 0.3).all()
    a = stratified_halves(y, 3)
    assert abs(y[a].mean() - y[~a].mean()) < 0.02 and THETAS[0] == 0.05


def test_add_lora_counts():
    m = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 2))
    n = add_lora(m, r=2)
    assert n == 2 * 4 + 6 * 2 + 2 * 6 + 2 * 2
