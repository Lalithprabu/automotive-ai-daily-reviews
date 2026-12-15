import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bemsoh.cells import CH, L, build_fleet, measure, normalise, sample_cells, soh_curve  # noqa: E402
from bemsoh.models import (Y_SCALE, BEMSOH, BiMambaBlock, IsotonicCalibrator, SelectiveSSM, build_model, cdf,  # noqa: E402
                           loss_fn, nig_nll, predictive, raw_interval)


def test_scan_matches_recurrence():
    la, du = -torch.rand(2, 32, 3, 4) * 6, torch.randn(2, 32, 3, 4)
    h, ref = torch.zeros(2, 3, 4), []
    for t in range(32):
        h = torch.exp(la[:, t]) * h + du[:, t]
        ref.append(h)
    assert torch.allclose(SelectiveSSM.scan(la, du), torch.stack(ref, 1), atol=1e-5)


def test_bemsoh_shapes_and_constraints():
    m = BEMSOH()
    out = m(torch.randn(5, 128, 4), return_attn=True)
    assert out["gamma"].shape == (5,)
    assert (out["nu"] > 0).all() and (out["alpha"] > 1).all() and (out["beta"] > 0).all()
    assert out["attn"].shape == (5, 32)
    assert torch.allclose(out["attn"].sum(1), torch.ones(5), atol=1e-5)


def _dep_on_future(block):
    x = torch.randn(1, 16, 12, requires_grad=True)
    block(x)[0, 0].sum().backward()                       # output at the FIRST step
    return x.grad[0, 1:].abs().sum().item()               # gradient from later steps


def test_bidirectional_sees_future_unidirectional_does_not():
    torch.manual_seed(0)
    assert _dep_on_future(BiMambaBlock(12, bidirectional=True)) > 1e-6
    assert _dep_on_future(BiMambaBlock(12, bidirectional=False)) < 1e-9


def test_nig_nll_is_student_t():
    g, nu, a, b = (torch.tensor([0.3]), torch.tensor([2.0]), torch.tensor([3.0]), torch.tensor([0.5]))
    y = torch.tensor([1.1])
    scale = np.sqrt(0.5 * 3.0 / (2.0 * 3.0))
    ref = -stats.t.logpdf((1.1 - 0.3) / scale, 6.0) + np.log(scale)
    assert abs(nig_nll(y, g, nu, a, b).item() - ref) < 1e-4


def test_evidential_variances():
    out = dict(gamma=torch.zeros(3), nu=torch.tensor([0.5, 1.0, 4.0]), alpha=torch.full((3,), 3.0), beta=torch.ones(3))
    p = predictive(out, "evidential")
    assert np.allclose(p["epi_std"] ** 2, p["alea_std"] ** 2 / out["nu"].numpy())
    assert np.allclose(p["alea_std"], Y_SCALE * np.sqrt(0.5))


def test_isotonic_narrows_overdispersed_intervals():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.normal(0, 1, n)
    pred = dict(loc=np.zeros(n), scale=np.full(n, 3.0), df=np.full(n, np.inf))       # 3x too wide
    cal = IsotonicCalibrator().fit(cdf(pred, y))
    lo, hi = raw_interval(pred)
    clo, chi = cal.interval(pred)
    yt = rng.normal(0, 1, n)
    assert ((yt >= lo) & (yt <= hi)).mean() > 0.99
    assert abs(((yt >= clo) & (yt <= chi)).mean() - 0.9) < 0.03
    assert (chi - clo).mean() < 0.5 * (hi - lo).mean()


def test_aging_curve_and_eol():
    p = sample_cells(np.random.default_rng(0), 5)
    for i in range(5):
        soh, _, _, eol = soh_curve(p, i)
        assert np.all(np.diff(soh) <= 1e-12) and soh[eol] <= 0.8 < soh[eol - 1]


def test_window_shape_and_normalisation():
    f = build_fleet(3, 2, every=200)
    assert f["x"].shape[1:] == (L, CH)
    xn = normalise(f["x"])
    assert np.isfinite(xn).all() and np.abs(xn).max() < 10


def test_graphite_step_moves_with_capacity():
    """The SOH signal is in the input: a graphite step comes earlier in charged Ah when capacity is lower."""
    p = sample_cells(np.random.default_rng(1), 1)

    def step_ah(soh):
        for seed in range(200):                      # same seeds for both SOH values -> same start SOC and noise
            x, m = measure(p, 0, soh, 0.0, 0.0, np.random.default_rng(seed))
            if m["soc0"] < 0.08:
                break
        dv = np.clip(np.diff(x[:, 0])[8:64], 0, None)    # rises of the voltage between samples 8 and 64
        return float((dv * x[9:65, 3]).sum() / dv.sum())  # centroid of the first graphite step, in charged Ah
    assert step_ah(0.82) < step_ah(0.98)


def test_all_variants_train_step():
    torch.manual_seed(0)
    x, y = torch.randn(16, 128, 4), torch.randn(16)
    for v in ["lstm", "cnn", "bem_point", "bem_gauss", "bem_uni_evid", "bem_evid"]:
        m = build_model(v)
        opt = torch.optim.Adam(m.parameters(), 3e-3)
        l0 = loss_fn(m(x), y, m.head_kind).item()
        for _ in range(15):
            loss = loss_fn(m(x), y, m.head_kind)
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert loss.item() < l0, v
