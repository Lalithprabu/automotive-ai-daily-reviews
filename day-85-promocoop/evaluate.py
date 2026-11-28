"""Evaluation.

    python evaluate.py --select     # pick GMM size K and QP smoothness lam on VALIDATION (minADE6 of ProMo, no STL)
    python evaluate.py              # all models on the held-out TEST intersection -> results/summary.json, RESULTS.md

Metrics (metres, 3 s horizon, 6 trajectories per model):
  minADE6 / minFDE6, top-1 ADE (the model's most likely trajectory), miss rate (minFDE6 > 2 m),
  RED subset = light red now and the car >= 1 m before the stop line (the STL rule applies),
  illegal top-1 = the top-1 trajectory crosses the line while the light is still red,
  illegal mass = probability mass a model puts on illegal trajectories,
  runners = RED-subset windows whose TRUE future crosses on red (mostly the 6% red-light runners).
95% CIs: paired bootstrap over VEHICLES (windows of one vehicle are resampled together).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pc.model import CFMNet, ConditionalGMM, DeepMTP, H_DIM, ProMoCoOp, stl_robustness, velocity
from pc.sim import T_FUT, stop_constraint
from train import CK, load, tag

ROOT = Path(__file__).resolve().parent
N_TEST = 8000


def load_gmm(K, seed, n=None):
    sd = torch.load(CK / f"{tag('gmm', seed, n, K)}.pt")
    sd.pop("K")
    g = ConditionalGMM.__new__(ConditionalGMM)
    torch.nn.Module.__init__(g)
    for k, v in sd.items():
        g.register_buffer(k, v)
    g.K = K
    return g


def load_net(kind, seed, n=None):
    ck = torch.load(CK / f"{tag(kind, seed, n)}.pt")
    net = CFMNet() if kind == "cfm" else DeepMTP()
    net.load_state_dict(ck["state"])
    return net.eval(), ck["mu"], ck["sd"]


class Batch:
    def __init__(self, d, main=None):
        self.d = d
        self.main = np.ones(len(d["h"]), bool) if main is None else main
        self.h = torch.from_numpy(d["h"])
        self.hist = torch.from_numpy(d["hist"] - d["hist"][:, -1:])
        self.f = torch.from_numpy(d["f"])
        act, u = stop_constraint(d["hist"], d["cond"])
        self.act, self.u = act, torch.from_numpy(u)
        rob = stl_robustness(self.f, self.u).numpy()
        self.gt_viol = act & (rob < 0)


# ----------------------------------------------------------------------------------------------- predictors
@torch.no_grad()
def pred_cv(B):
    v = velocity(B.hist)
    tr = v[:, None, None, :] * (torch.arange(1, T_FUT + 1) * 0.2)[None, None, :, None]
    return tr, torch.ones(len(v), 1), {}


@torch.no_grad()
def pred_mtp(B, seed, n=None):
    net, mu, sd = load_net("mtp", seed, n)
    out, lg = [], []
    for i in range(0, len(B.h), 2048):
        hs = (B.h[i:i + 2048] - mu[:H_DIM]) / sd[:H_DIM]
        t, l = net(hs)
        out.append((t * sd[H_DIM:] + mu[H_DIM:]).view(len(hs), 6, T_FUT, 2))
        lg.append(l.softmax(-1))
    tr, p = torch.cat(out), torch.cat(lg)
    p, idx = p.sort(-1, descending=True)
    return torch.gather(tr, 1, idx[:, :, None, None].expand(-1, -1, T_FUT, 2)), p, {}


@torch.no_grad()
def pred_cfm(B, seed, n=None, k=6):
    net, mu, sd = load_net("cfm", seed, n)
    gen = torch.Generator().manual_seed(seed + 99)
    out = []
    for i in range(0, len(B.h), 1024):
        hs = (B.h[i:i + 1024] - mu[:H_DIM]) / sd[:H_DIM]
        out.append((net.sample(hs, k, gen=gen) * sd[H_DIM:] + mu[H_DIM:]).view(len(hs), k, T_FUT, 2))
    return torch.cat(out), torch.full((len(B.h), k), 1.0 / k), {}


@torch.no_grad()
def pred_gmm_means(B, K, seed, n=None):
    g = load_gmm(K, seed, n)
    probs, means = g(B.h)
    p, idx = probs.topk(6, -1)
    return torch.gather(means, 1, idx[:, :, None, None].expand(-1, -1, T_FUT, 2)), p / p.sum(-1, keepdim=True), {}


@torch.no_grad()
def pred_promo(B, K, lam, seed, gate="none", n=None, tau=0.5):
    g = load_gmm(K, seed, n)
    cfm = load_net("cfm", seed, n)[0] if gate == "cfm" else None
    pm = ProMoCoOp(g, lam=lam, cfm=cfm, tau=tau)
    gen = torch.Generator().manual_seed(seed + 7)
    T, P, S, E = [], [], [], []
    for i in range(0, len(B.h), 1024):
        sl = slice(i, i + 1024)
        tr, p, ps, en = pm(B.h[sl], B.hist[sl], B.u[sl], gate=gate, gen=gen)
        T.append(tr), P.append(p), E.append(en)
        S.append(ps if ps is not None else torch.full((len(tr),), float("nan")))
    return torch.cat(T), torch.cat(P), dict(p_sat=torch.cat(S).numpy(), enforced=torch.cat(E).numpy())


# ----------------------------------------------------------------------------------------------- metrics
def per_window(B, tr, p):
    e = (tr - B.f[:, None]).norm(dim=-1)                       # (N, k, T)
    ade, fde = e.mean(-1), e[..., -1]
    rob = stl_robustness(tr, B.u[:, None, :])                  # (N, k)
    ill = (rob < 0).float()
    acc = tr[:, 0, 2:] - 2 * tr[:, 0, 1:-1] + tr[:, 0, :-2]
    return dict(minade=ade.min(1).values.numpy(), minfde=fde.min(1).values.numpy(), ade1=ade[:, 0].numpy(),
                miss=(fde.min(1).values > 2.0).float().numpy(), ill1=ill[:, 0].numpy(),
                illmass=(ill * p).sum(1).numpy(), acc1=(acc.norm(dim=-1) / 0.04).mean(-1).numpy())


def summarise(B, w):
    """Main metrics on the random test sample (B.main); runner metrics on EVERY test window whose true future
    crosses on red (the random sample alone holds only a few dozen)."""
    mn = B.main
    a, r = B.act & mn, B.gt_viol
    beh = B.d["meta"][:, 1]
    out = {k: float(np.mean(v[mn])) for k, v in w.items() if k not in ("ill1", "illmass")}
    out.update({f"red_{k}": float(np.mean(w[k][a])) for k in ("minade", "minfde", "ade1")})
    out.update({f"run_{k}": float(np.mean(w[k][r])) for k in ("minade", "minfde", "ade1")})
    out.update({f"turn_{k}": float(np.mean(w[k][(beh > 0) & mn])) for k in ("minade", "ade1")})
    out["red_ill1"] = float(np.mean(w["ill1"][a & ~r]))         # illegal top-1 where the car in fact stopped
    out["red_illmass"] = float(np.mean(w["illmass"][a & ~r]))
    out["run_ill1"] = float(np.mean(w["ill1"][r]))              # does the model predict the runner running?
    return out


def boot(B, wa, wb, key, mask=None, n=1000, seed=0):
    vid = B.d["meta"][:, 3] * 10 + B.d["meta"][:, 2]
    m = np.ones(len(vid), bool) if mask is None else mask
    u, inv = np.unique(vid[m], return_inverse=True)
    da = np.bincount(inv, wa[key][m]), np.bincount(inv, wb[key][m]), np.bincount(inv)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        s = rng.integers(0, len(u), len(u))
        diffs.append(da[1][s].sum() / da[2][s].sum() - da[0][s].sum() / da[2][s].sum())
    base = da[0].sum() / da[2].sum()
    return dict(a=float(base), b=float(da[1].sum() / da[2].sum()), diff=float(da[1].sum() / da[2].sum() - base),
                lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)))


def test_batch():
    """8,000 random test windows (main metrics) + every other test window whose true future crosses on red."""
    full = load("test")
    act, u = stop_constraint(full["hist"], full["cond"])
    rob = stl_robustness(torch.from_numpy(full["f"]), torch.from_numpy(u)).numpy()
    run = act & (rob < 0)
    idx = np.random.default_rng(11).choice(len(run), N_TEST, replace=False)
    extra = np.setdiff1d(np.nonzero(run)[0], idx)
    sel = np.concatenate([idx, extra])
    d = {k: v[sel] for k, v in full.items()}
    main = np.zeros(len(sel), bool)
    main[:N_TEST] = True
    return Batch(d, main)


def select():
    """Per data regime (all training windows / 1,000 windows): choose K and lam by validation minADE6."""
    B = Batch(load("val", 6000, seed=5))
    out = {}
    for reg, n, Ks in (("full", None, (6, 8, 12, 16, 24, 32, 48, 64, 96)), ("n1000", 1000, (8, 16))):
        res = {}
        for K in Ks:
            if not (CK / f"{tag('gmm', 0, n, K)}.pt").exists():
                continue
            for lam in (0.0, 0.001, 0.003, 0.01, 0.03):
                tr, p, _ = pred_promo(B, K, lam, 0, n=n)
                res[f"K{K}_lam{lam}"] = float(per_window(B, tr, p)["minade"].mean())
                print(reg, K, lam, round(res[f"K{K}_lam{lam}"], 4), flush=True)
        best = min(res, key=res.get)
        out[reg] = dict(grid=res, K=int(best.split("_")[0][1:]), lam=float(best.split("lam")[1]))
        print("selected", reg, best)
    json.dump(out, open(ROOT / "results/select.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.select:
        return select()
    sel = json.load(open(ROOT / "results/select.json"))
    K, lam = sel["full"]["K"], sel["full"]["lam"]
    seeds = [int(s) for s in a.seeds.split(",")]
    B = test_batch()
    W, S, extra = {}, {}, {}
    runs = [("cv", lambda s: pred_cv(B), [0])]
    for s_n, n in (("", None), ("_n1000", 1000)):
        K, lam = sel["full" if n is None else "n1000"]["K"], sel["full" if n is None else "n1000"]["lam"]
        runs += [(f"mtp{s_n}", lambda s, n=n: pred_mtp(B, s, n), seeds),
                 (f"cfm{s_n}", lambda s, n=n: pred_cfm(B, s, n), seeds),
                 (f"gmm{s_n}", lambda s, n=n, K=K: pred_gmm_means(B, K, s, n), seeds),
                 (f"promo{s_n}", lambda s, n=n, K=K, lam=lam: pred_promo(B, K, lam, s, "none", n), seeds),
                 (f"promo_always{s_n}", lambda s, n=n, K=K, lam=lam: pred_promo(B, K, lam, s, "always", n), seeds),
                 (f"promo_cfm{s_n}", lambda s, n=n, K=K, lam=lam: pred_promo(B, K, lam, s, "cfm", n), seeds)]
    for name, fn, ss in runs:
        per = []
        for s in ss:
            Kc = sel["n1000" if "n1000" in name else "full"]["K"]
            if name.startswith(("gmm", "promo")) and not (CK / f"{tag('gmm', s, 1000 if 'n1000' in name else None, Kc)}.pt").exists():
                continue
            tr, p, ex = fn(s)
            w = per_window(B, tr, p)
            per.append(w)
            S[f"{name}_s{s}"] = summarise(B, w)
            if ex.get("p_sat") is not None and not np.isnan(ex["p_sat"]).all():
                ps, en = ex["p_sat"], ex["enforced"]
                extra[f"{name}_s{s}"] = dict(
                    p_sat_runners=float(np.nanmean(ps[B.gt_viol])), p_sat_stoppers=float(np.nanmean(ps[B.act & ~B.gt_viol])),
                    enforced_runners=float(en[B.gt_viol].mean()), enforced_stoppers=float(en[B.act & ~B.gt_viol].mean()))
            print(name, s, {k: round(v, 3) for k, v in S[f"{name}_s{s}"].items() if k in ("minade", "minfde", "ade1",
                                                                                         "red_ill1", "run_ade1")}, flush=True)
        if per:
            W[name] = {k: np.mean([w[k] for w in per], 0) for k in per[0]}
            S[name] = summarise(B, W[name])
            S[name]["seeds"] = len(per)
    cmp = {}
    pairs = [("mtp", "promo_cfm"), ("cfm", "promo_cfm"), ("mtp", "promo"), ("gmm", "promo"), ("promo", "promo_always"),
             ("promo", "promo_cfm"), ("promo_always", "promo_cfm"), ("mtp_n1000", "promo_cfm_n1000")]
    for a_, b_ in pairs:
        if a_ in W and b_ in W:
            for key, mask in (("minade", B.main), ("minfde", B.main), ("ade1", B.main), ("ade1", B.gt_viol),
                              ("ill1", B.act & ~B.gt_viol & B.main)):
                tagk = key + ("_runners" if mask is B.gt_viol else "_redstop" if key == "ill1" else "")
                cmp[f"{b_} vs {a_}: {tagk}"] = boot(B, W[a_], W[b_], key, mask)
    m = B.main
    out = dict(select={k: dict(K=v["K"], lam=v["lam"]) for k, v in sel.items()}, n_test=int(m.sum()),
               n_red=int((B.act & m).sum()), n_runners=int(B.gt_viol.sum()),
               gt_illegal_rate_red=float(B.gt_viol[B.act & m].mean()), scores=S, compare=cmp, gate=extra)
    json.dump(out, open(ROOT / "results/summary.json", "w"), indent=1)
    np.savez_compressed(ROOT / "results/per_window.npz", **{f"{m}__{k}": v for m, w in W.items() for k, v in w.items()})
    write_md(out)


def write_md(o):
    S = o["scores"]
    L = [f"# Results (synthetic intersection; {o['n_test']} random held-out windows, 2 s history -> 3 s future)\n",
         f"GMM size K and QP smoothness lam chosen on validation per regime: {o['select']}. RED subset of the random "
         f"sample: {o['n_red']} windows, {100 * o['gt_illegal_rate_red']:.1f}% of which truly cross on red. Runner "
         f"metrics use all {o['n_runners']} test windows whose true future crosses on red.\n",
         "| Model | seeds | minADE6 | minFDE6 | top-1 ADE | miss>2m | RED minADE6 | RED top-1 ADE | runner top-1 ADE | "
         "illegal top-1 (stoppers) | illegal mass (stoppers) | runner predicted to run | top-1 accel m/s2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ("cv", "mtp", "cfm", "gmm", "promo", "promo_always", "promo_cfm", "mtp_n1000", "cfm_n1000", "gmm_n1000",
              "promo_n1000", "promo_always_n1000", "promo_cfm_n1000"):
        if m not in S:
            continue
        s = S[m]
        L.append(f"| {m} | {s.get('seeds', 1)} | {s['minade']:.3f} | {s['minfde']:.3f} | {s['ade1']:.3f} | "
                 f"{s['miss']:.3f} | {s['red_minade']:.3f} | {s['red_ade1']:.3f} | {s['run_ade1']:.3f} | "
                 f"{s['red_ill1']:.4f} | {s['red_illmass']:.4f} | {s['run_ill1']:.3f} | {s['acc1']:.2f} |")
    L += ["\n## Paired differences (B - A), 95% CI by vehicle bootstrap", "| Comparison | A | B | diff | CI |",
          "|---|---|---|---|---|"]
    for k, v in o["compare"].items():
        L.append(f"| {k} | {v['a']:.4f} | {v['b']:.4f} | {v['diff']:+.4f} | {v['lo']:+.4f} .. {v['hi']:+.4f} |")
    L += ["\n## STL gate (CFM satisfaction probability, tau = 0.5)", "| run | P(phi) runners | P(phi) stoppers | "
          "enforced on runners | enforced on stoppers |", "|---|---|---|---|---|"]
    for k, v in o["gate"].items():
        L.append(f"| {k} | {v['p_sat_runners']:.3f} | {v['p_sat_stoppers']:.3f} | {v['enforced_runners']:.3f} | "
                 f"{v['enforced_stoppers']:.3f} |")
    L += ["\n## Per seed", "| run | minADE6 | minFDE6 | top-1 ADE | illegal top-1 (stoppers) |", "|---|---|---|---|---|"]
    for k, s in S.items():
        if "_s" in k[-3:]:
            L.append(f"| {k} | {s['minade']:.4f} | {s['minfde']:.4f} | {s['ade1']:.4f} | {s['red_ill1']:.4f} |")
    (ROOT / "results/RESULTS.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
