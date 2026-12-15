"""PyTorch core of a toy BEM-SOH: Bidirectional Evidential Mamba for battery state-of-health estimation with
uncertainty (Bellali, Keita, AitElCadi, Boudia, Niar, Ouarnoughi; arXiv 2612.17076, abstract only).

Paper (abstract): multi-scale convolutions + a bidirectional Mamba encoder + attention pooling + an evidential
regression head that outputs SOH with aleatoric and epistemic uncertainty; post-hoc isotonic calibration of the
prediction intervals. MIT-Stanford dataset: MAE 0.0917 %, R^2 0.9986, calibration narrows intervals by 77 % at
PICP 0.9109; 1.12 M parameters, millisecond batched inference.

Toy mapping (layer sizes, the pure-PyTorch selective scan, loss weights and the calibration recipe are mine):

    x (B, L=128, C=4)  partial charge window [V, I, T, Ah]
    MultiScaleStem     three parallel Conv1d (k = 3, 9, 27) -> concat -> GELU -> strided conv (L 128 -> 32)
    BiMambaBlock x 2   pre-LN; forward selective SSM on the sequence + backward selective SSM on the reversed
                       sequence, summed; residual
    AttentionPool      softmax(w^T h_t) weighted sum over time -> (B, d)
    EvidentialHead     -> Normal-Inverse-Gamma parameters (gamma, nu, alpha, beta)
                       prediction      E[mu]       = gamma
                       aleatoric var   E[sigma^2]  = beta / (alpha - 1)
                       epistemic var   Var[mu]     = beta / (nu (alpha - 1))
                       predictive      Student-t(df = 2 alpha, loc = gamma, scale^2 = beta (1 + nu) / (nu alpha))
    Loss               NIG negative log-likelihood + lambda * |y - gamma| * (2 nu + alpha)   (Amini et al., 2020)
    IsotonicCalibrator fitted on held-out calibration CELLS: maps the predictive CDF level p to the observed
                       frequency P(PIT <= p) (Kuleshov et al., 2018); intervals are read off the recalibrated CDF.

Baselines in the same file: LSTMRegressor (the "old way"), CNNRegressor, and GaussianHead (heteroscedastic NLL).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.isotonic import IsotonicRegression

Y_MID, Y_SCALE = 90.0, 5.0          # target normalisation: SOH % -> (SOH - 90) / 5


# ============================================================================================== encoder parts
class MultiScaleStem(nn.Module):
    """Local pattern extractor. Parallel kernels see a graphite step at three widths (3, 9, 27 samples)."""

    def __init__(self, c_in: int = 4, d: int = 36, kernels=(3, 9, 27)):
        super().__init__()
        assert d % len(kernels) == 0
        self.branches = nn.ModuleList([nn.Conv1d(c_in, d // len(kernels), k, padding=k // 2) for k in kernels])
        self.mix = nn.Conv1d(d, d, 4, stride=4)                        # downsample L -> L/4
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                              # x: (B, L, C)
        x = x.transpose(1, 2)                                          # (B, C, L)
        h = torch.cat([b(x) for b in self.branches], 1)                # (B, d, L)
        h = self.mix(F.gelu(h))                                        # (B, d, L/4)
        return self.norm(h.transpose(1, 2))                            # (B, L/4, d)


class SelectiveSSM(nn.Module):
    """Mamba-style selective state-space layer, pure PyTorch (sequential scan over L = 32 steps on a CPU).

    h_t = exp(Delta_t * A) * h_{t-1} + Delta_t * B_t * u_t ;  y_t = <C_t, h_t> + D * u_t ;  out = y * SiLU(z)
    Delta_t, B_t, C_t are functions of the input (the "selective" part): the layer decides per time step how much
    to remember. A is diagonal, negative (stable), S4D-real initialisation.
    """

    def __init__(self, d: int, expand: int = 2, n_state: int = 4, conv_k: int = 4):
        super().__init__()
        e = expand * d
        self.e, self.n = e, n_state
        self.in_proj = nn.Linear(d, 2 * e)
        self.conv = nn.Conv1d(e, e, conv_k, groups=e, padding=conv_k - 1)   # causal depthwise conv
        self.x_proj = nn.Linear(e, 2 * n_state + 1)                    # -> B_t (N), C_t (N), Delta_t (1, broadcast)
        self.dt_proj = nn.Linear(1, e)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, n_state + 1, dtype=torch.float32)).repeat(e, 1))  # (E, N)
        self.D = nn.Parameter(torch.ones(e))
        self.out_proj = nn.Linear(e, d)
        with torch.no_grad():                                          # Delta in ~[0.001, 0.1] at init
            dt = torch.exp(torch.rand(e) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):                                              # x: (B, L, d)
        b, l, _ = x.shape
        u, z = self.in_proj(x).chunk(2, -1)                            # (B, L, E) each
        u = F.silu(self.conv(u.transpose(1, 2))[..., :l].transpose(1, 2))  # causal conv, (B, L, E)
        bcd = self.x_proj(u)
        Bt, Ct, dt = bcd[..., :self.n], bcd[..., self.n:2 * self.n], bcd[..., -1:]   # (B,L,N), (B,L,N), (B,L,1)
        delta = F.softplus(self.dt_proj(dt))                           # (B, L, E)
        A = -torch.exp(self.A_log)                                     # (E, N), negative
        logdA = (delta.unsqueeze(-1) * A).clamp(min=-self.CLAMP)       # (B, L, E, N), log of the decay, <= 0
        dBu = (delta * u).unsqueeze(-1) * Bt.unsqueeze(2)              # (B, L, E, N)
        H = self.scan(logdA, dBu)                                      # (B, L, E, N) hidden states
        y = (H * Ct.unsqueeze(2)).sum(-1) + u * self.D                 # read-out <C_t, h_t>, (B, L, E)
        return self.out_proj(y * F.silu(z))                            # (B, L, d)

    CLAMP = 6.0                    # per-step log-decay floor (decay >= 0.0025)

    @staticmethod
    def scan(logdA, dBu):
        """Linear recurrence h_t = exp(logdA_t) * h_{t-1} + dBu_t, h_0 = 0, over L steps.

        unbind (not logdA[:, t]) so autograd stacks the per-step gradients once instead of allocating a full
        (B, L, E, N) zero tensor at every step. (A chunked cumsum scan was slower on this CPU at L = 32.)
        """
        h = dBu.new_zeros(dBu.shape[0], dBu.shape[2], dBu.shape[3])    # (B, E, N)
        hs = []
        for la_t, du_t in zip(logdA.unbind(1), dBu.unbind(1)):
            h = torch.exp(la_t) * h + du_t
            hs.append(h)
        return torch.stack(hs, 1)                                      # (B, L, E, N)


class BiMambaBlock(nn.Module):
    """Pre-LN residual block: forward SSM + backward SSM (on the time-reversed sequence)."""

    def __init__(self, d: int, bidirectional: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fwd = SelectiveSSM(d)
        self.bwd = SelectiveSSM(d) if bidirectional else None

    def forward(self, x):                                              # (B, L, d)
        h = self.norm(x)
        y = self.fwd(h)
        if self.bwd is not None:
            y = y + self.bwd(h.flip(1)).flip(1)                        # every step sees the past AND the future
        return x + y


class AttentionPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, h):                                              # (B, L, d)
        w = self.score(h).softmax(1)                                   # (B, L, 1) attention over time
        return (w * h).sum(1), w.squeeze(-1)                           # (B, d), (B, L)


# ================================================================================================= heads
class EvidentialHead(nn.Module):
    """-> NIG parameters gamma (B,), nu (B,), alpha (B,), beta (B,)."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 4))

    def forward(self, z):
        o = self.net(z)
        gamma = o[:, 0]
        nu = F.softplus(o[:, 1]) + 1e-4
        alpha = F.softplus(o[:, 2]) + 1.0 + 1e-4
        beta = F.softplus(o[:, 3]) + 1e-6
        return dict(gamma=gamma, nu=nu, alpha=alpha, beta=beta)


class GaussianHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, z):
        o = self.net(z)
        return dict(mu=o[:, 0], var=F.softplus(o[:, 1]) + 1e-6)


class PointHead(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, z):
        return dict(mu=self.net(z)[:, 0])


HEADS = dict(evidential=EvidentialHead, gaussian=GaussianHead, point=PointHead)


# ================================================================================================= models
class BEMSOH(nn.Module):
    """Multi-scale stem -> 2 (Bi)Mamba blocks -> attention pooling -> head."""

    def __init__(self, d: int = 36, n_blocks: int = 2, head: str = "evidential", bidirectional: bool = True):
        super().__init__()
        self.head_kind = head
        self.stem = MultiScaleStem(4, d)
        self.blocks = nn.ModuleList([BiMambaBlock(d, bidirectional) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d)
        self.pool = AttentionPool(d)
        self.head = HEADS[head](d)

    def forward(self, x, return_attn: bool = False):                   # x: (B, 128, 4) normalised
        h = self.stem(x)                                               # (B, 32, d)
        for blk in self.blocks:
            h = blk(h)                                                 # (B, 32, d)
        z, w = self.pool(self.norm(h))                                 # (B, d), (B, 32)
        out = self.head(z)
        if return_attn:
            out["attn"] = w
        return out


class LSTMRegressor(nn.Module):
    """Old way: 2-layer LSTM over the raw window, last hidden state -> SOH (MSE, no uncertainty)."""

    def __init__(self, hidden: int = 64, head: str = "point"):
        super().__init__()
        self.head_kind = head
        self.lstm = nn.LSTM(4, hidden, num_layers=2, batch_first=True)
        self.head = HEADS[head](hidden)

    def forward(self, x, return_attn: bool = False):
        h, _ = self.lstm(x)                                            # (B, L, H)
        return self.head(h[:, -1])


class CNNRegressor(nn.Module):
    """Multi-scale stem + 3 conv layers + global average pooling (no sequence model)."""

    def __init__(self, d: int = 36, head: str = "point"):
        super().__init__()
        self.head_kind = head
        self.stem = MultiScaleStem(4, d)
        self.convs = nn.Sequential(*[nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.GELU()) for _ in range(3)])
        self.head = HEADS[head](d)

    def forward(self, x, return_attn: bool = False):
        h = self.convs(self.stem(x).transpose(1, 2))                   # (B, d, 32)
        return self.head(h.mean(-1))


def build_model(variant: str) -> nn.Module:
    return {"lstm": lambda: LSTMRegressor(),
            "cnn": lambda: CNNRegressor(),
            "bem_point": lambda: BEMSOH(head="point"),
            "bem_gauss": lambda: BEMSOH(head="gaussian"),
            "bem_uni_evid": lambda: BEMSOH(head="evidential", bidirectional=False),
            "bem_evid": lambda: BEMSOH(head="evidential")}[variant]()


# ================================================================================================= losses
def nig_nll(y, gamma, nu, alpha, beta):
    """Negative log-likelihood of y under the NIG evidential model (Student-t marginal)."""
    omega = 2.0 * beta * (1.0 + nu)
    return (0.5 * torch.log(math.pi / nu) - alpha * torch.log(omega)
            + (alpha + 0.5) * torch.log(nu * (y - gamma) ** 2 + omega)
            + torch.lgamma(alpha) - torch.lgamma(alpha + 0.5))


def loss_fn(out: dict, y: torch.Tensor, kind: str, lam: float = 0.01):
    """y: normalised target (B,)."""
    if kind == "evidential":
        nll = nig_nll(y, out["gamma"], out["nu"], out["alpha"], out["beta"])
        reg = (y - out["gamma"]).abs() * (2.0 * out["nu"] + out["alpha"])   # penalise evidence on errors
        return (nll + lam * reg).mean()
    if kind == "gaussian":
        return (0.5 * torch.log(out["var"]) + 0.5 * (y - out["mu"]) ** 2 / out["var"]).mean()
    return F.mse_loss(out["mu"], y)


# ======================================================================================== predictive dists
def predictive(out: dict, kind: str) -> dict:
    """Network output -> numpy predictive summary in SOH % units:
    mean, a predictive distribution (scipy frozen-like params), aleatoric / epistemic std (evidential only)."""
    g = {k: v.detach().cpu().double().numpy() for k, v in out.items() if k != "attn"}
    if kind == "evidential":
        gamma, nu, alpha, beta = g["gamma"], g["nu"], g["alpha"], g["beta"]
        alea = beta / (alpha - 1.0)
        epi = beta / (nu * (alpha - 1.0))
        scale = np.sqrt(beta * (1.0 + nu) / (nu * alpha))
        return dict(mean=Y_MID + Y_SCALE * gamma, df=2.0 * alpha, loc=Y_MID + Y_SCALE * gamma, scale=Y_SCALE * scale,
                    alea_std=Y_SCALE * np.sqrt(alea), epi_std=Y_SCALE * np.sqrt(epi))
    if kind == "gaussian":
        return dict(mean=Y_MID + Y_SCALE * g["mu"], df=np.full_like(g["mu"], np.inf), loc=Y_MID + Y_SCALE * g["mu"],
                    scale=Y_SCALE * np.sqrt(g["var"]))
    return dict(mean=Y_MID + Y_SCALE * g["mu"])


def cdf(pred: dict, y: np.ndarray) -> np.ndarray:
    return stats.t.cdf((y - pred["loc"]) / pred["scale"], pred["df"])


def ppf(pred: dict, p) -> np.ndarray:
    return pred["loc"] + pred["scale"] * stats.t.ppf(p, pred["df"])


class IsotonicCalibrator:
    """Post-hoc recalibration of predictive CDFs (Kuleshov et al. 2018).

    fit:   PIT values p_i = F_i(y_i) on calibration samples; R(p) = isotonic fit of the empirical CDF of the PITs.
    use:   a central interval at nominal level q uses the RAW levels p_lo, p_hi with R(p_lo) = (1-q)/2 and
           R(p_hi) = (1+q)/2 (found on a fine grid), i.e. [F^-1(p_lo), F^-1(p_hi)].
    """

    def __init__(self):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.grid = np.concatenate([[1e-6], np.linspace(1e-4, 1 - 1e-4, 9999), [1 - 1e-6]])

    def fit(self, pit: np.ndarray):
        p = np.sort(pit)
        emp = np.arange(1, len(p) + 1) / len(p)
        self.iso.fit(p, emp)
        self.rg = self.iso.predict(self.grid)
        return self

    def raw_level(self, target: float) -> float:
        idx = np.searchsorted(self.rg, target)                         # rg is non-decreasing
        return float(self.grid[min(idx, len(self.grid) - 1)])

    def interval(self, pred: dict, q: float = 0.9):
        lo, hi = self.raw_level((1 - q) / 2), self.raw_level((1 + q) / 2)
        return ppf(pred, lo), ppf(pred, hi)


def raw_interval(pred: dict, q: float = 0.9):
    return ppf(pred, (1 - q) / 2), ppf(pred, (1 + q) / 2)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
