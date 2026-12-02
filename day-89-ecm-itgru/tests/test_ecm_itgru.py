import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batt.model import BLOCK, ECMiTGRU, LoRALinear, masked_mse  # noqa: E402
from batt.sim import CHEM, docv, ekf, physics_forecast, sample_cells, simulate  # noqa: E402

L, H = 300, 300


def test_shapes_all_variants():
    for v in ("full", "gru", "itr"):
        m = ECMiTGRU(10, 3, L, H, variant=v)
        y = m(torch.randn(4, 10, L), torch.randn(4, 3, H))
        assert y.shape == (4, H // BLOCK) and torch.isfinite(y).all()


def test_lora_starts_as_identity_and_only_adapters_train():
    torch.manual_seed(0)
    m = ECMiTGRU(10, 3, L, H).eval()
    xp, xf = torch.randn(3, 10, L), torch.randn(3, 3, H)
    y0 = m(xp, xf)
    params = m.enable_lora(True, reset=True)
    assert torch.allclose(y0, m(xp, xf), atol=1e-6)                     # B = 0 -> no change
    assert all(p.requires_grad for p in params)
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_train == sum(p.numel() for p in params) and n_train < 0.25 * sum(p.numel() for p in m.parameters())
    before = {k: v.clone() for k, v in m.state_dict().items() if not (k.endswith(".A") or k.endswith(".B"))}
    opt = torch.optim.Adam(params, lr=1e-2)
    for _ in range(3):
        loss = m(xp, xf).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    for k, v in m.state_dict().items():
        if k in before:
            assert torch.equal(v, before[k]), k                         # base weights frozen


def test_forecast_starts_continuous():
    m = ECMiTGRU(10, 3, L, H)
    y = m(torch.zeros(2, 10, L), torch.zeros(2, 3, H))
    assert (y[:, 0].abs() < 5 * m.y_scale).all()                       # cumsum: first point is one step


def test_masked_mse_ignores_unobserved():
    p, y = torch.zeros(2, 4), torch.tensor([[1.0, 1, 100, 100], [1, 1, 1, 1]])
    msk = torch.tensor([[1.0, 1, 0, 0], [1, 1, 1, 1]])
    assert abs(float(masked_mse(p, y, msk)) - 1.0) < 1e-6


def test_simulator_physics():
    rng = np.random.default_rng(0)
    c = sample_cells("nmc", 3, rng)
    d = simulate("nmc", c, 1, 900, rng)
    tr = d["true"]
    assert np.all(np.diff(tr["z"], axis=1)[d["I_true"][:, :-1] > 0.1] < 0)   # discharge lowers SOC
    assert (tr["q"].mean() > 0)                                              # net heat generation
    assert np.all(np.abs(tr["Ts"] - d["meas"]["Ta"]) < 25)


def test_ocv_monotone():
    z = np.linspace(0.01, 0.99, 200)
    for ch in CHEM:
        assert (docv(z, CHEM[ch]) > 0).all()


def test_ekf_tracks_soc():
    rng = np.random.default_rng(1)
    c = sample_cells("nmc", 4, rng)
    d = simulate("nmc", c, 1, 1800, rng)
    e = ekf("nmc", d["meas"], rng=rng)
    assert np.median(np.abs(e["z"][:, 600:] - d["true"]["z"][:, 600:])) < 0.05


def test_physics_forecast_rest_cools_toward_ambient():
    N, Hh = 2, 300
    out = physics_forecast("lco", np.array([40.0, 40.0]), np.full((N, Hh), 25.0), np.zeros((N, Hh)),
                           np.full(N, 0.5), np.zeros(N), np.zeros(N), np.zeros(N))
    assert np.all(np.diff(out, axis=1) <= 1e-9) and np.all(out[:, -1] > 25)


def test_lora_linear_rank():
    l = LoRALinear(16, 8, r=2)
    l.lora_on = True
    torch.nn.init.normal_(l.B)
    delta = l(torch.eye(16)) - l.base(torch.eye(16))
    assert torch.linalg.matrix_rank(delta) <= 2
