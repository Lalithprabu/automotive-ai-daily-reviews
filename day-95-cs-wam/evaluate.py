"""Evaluation of the toy CS-WAM.

    python evaluate.py --part open                 # open-loop coverage: static CP vs ACI, ID / OOD / ID->OOD streams
    python evaluate.py --part closed --seed 0      # closed loop: nominal ACC vs shields, ID and OOD traffic
    python evaluate.py --part latency              # per-vehicle latency: KKT shield vs CBF-QP (and full pipeline)
    python evaluate.py --part report               # results/summary.json + results/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from cswam.models import ACI, StaticCP, cbf_qp, ego_disp, kkt_shield, scores
from cswam.world import DT, H_PRED, World, idm
from train import ROOT, load, load_model, predict

ALPHA, GAMMA = 0.10, 0.005
SEEDS = (0, 1, 2)
STREAM_SEEDS = (0, 1, 2, 3, 4)
D_MIN = 2.0
OUT = ROOT / "results"


# ============================================================================================= open loop
def run_stream(s, cp, delay=H_PRED):
    """Feed a stream of scores to a conformal predictor with delayed labels. Returns q_t and covered_t."""
    n = len(s)
    q = np.zeros(n)
    for i in range(n):
        q[i] = cp.quantile()
        j = i - delay
        if j >= 0:
            if isinstance(cp, ACI):
                cp.update(s[j], q[j])
    return q, s <= q


def stream_order(d, rs):
    """Episodes in a random order, each episode's windows in time order (one car driving scene after scene)."""
    ep, t = d["meta"][:, 0], d["meta"][:, 1]
    perm = rs.permutation(ep.max() + 1)
    rank = perm.argsort()[ep]
    return np.lexsort((t, rank))


def part_open():
    res = {}
    tid, tood = load("test_id"), load("test_ood")
    for seed in SEEDS:
        net, sigma, cal = load_model(seed)
        p_id, p_ood = predict(net, tid), predict(net, tood)
        s_id, s_ood = scores(p_id, tid["gap"], sigma), scores(p_ood, tood["gap"], sigma)
        mae = dict(id=float(np.abs(p_id - tid["gap"]).mean()), ood=float(np.abs(p_ood - tood["gap"]).mean()))
        for ss in STREAM_SEEDS:
            rs = np.random.default_rng(ss)
            oi, oo = stream_order(tid, rs), stream_order(tood, rs)
            streams = dict(id=s_id[oi], ood=s_ood[oo],
                           shift=np.concatenate([s_id[oi][: len(oi) // 2], s_ood[oo][: len(oo) // 2]]))
            for name, s in streams.items():
                for meth in ("static", "aci"):
                    cp = StaticCP(cal, ALPHA) if meth == "static" else ACI(cal, ALPHA, GAMMA)
                    q, cov = run_stream(s, cp)
                    r = dict(coverage=float(cov.mean()), width_m=float((q[:, None] * sigma[None]).mean()),
                             q_mean=float(q.mean()), mae=mae["id" if name == "id" else "ood"])
                    if name == "shift":
                        h = len(s) // 2
                        r["coverage_second_half"] = float(cov[h:].mean())
                        r["coverage_first_500_after_shift"] = float(cov[h:h + 500].mean())
                        r["rolling"] = np.convolve(cov.astype(float), np.ones(500) / 500, "valid")[::50].tolist()
                    res[f"s{seed}_ss{ss}_{name}_{meth}"] = r
            print(seed, ss, {k: round(v["coverage"], 3) for k, v in res.items() if k.startswith(f"s{seed}_ss{ss}_")})
    json.dump(res, open(OUT / "open_loop.json", "w"), indent=0)


# ============================================================================================= closed loop
def nominal_acc(obs, v):
    """Comfort-limited ACC on the latest (noisy) observation: IDM with T = 1.0 s, a in [-3.5, 1.5] m/s^2."""
    o = obs[:, -1]
    og = o[:, 8] * 50
    lead_dx, adj_dx, adj_y = o[:, 2] * 50, o[:, 4] * 50, o[:, 6] * 3.5
    use_adj = (np.abs(adj_y) < 2.0) & (adj_dx < lead_dx) & (adj_dx > -4.5)
    dv = np.where(use_adj, o[:, 5], o[:, 3]) * 10                                   # v_obstacle - v_ego
    return np.clip(idm(v, og, -dv, v0=27.0, T=1.0), -3.5, 1.5), dv


VARIANTS = ("nominal", "shield_raw", "shield_static", "cs_wam", "cbf_aci")


@torch.no_grad()
def closed_loop(net, sigma, cal, variant, ood, n_env=32, n_ep=25, T=120, seed=0, record=None):
    """n_env parallel cars, each driving n_ep consecutive episodes (conformal state carries over)."""
    cps = None
    if variant in ("cs_wam", "cbf_aci"):
        cps = [ACI(cal, ALPHA, GAMMA) for _ in range(n_env)]
    elif variant == "shield_static":
        cps = [StaticCP(cal, ALPHA) for _ in range(n_env)]
    eps, cov_all = [], []
    sig = torch.from_numpy(sigma.astype(np.float32))
    for e in range(n_ep):
        w = World(n_env, T + H_PRED + 2, ood, np.random.default_rng(10_000 * seed + 100 * e + int(ood)))
        buf_obs, buf_q, buf_a, buf_g = [], [], [], []
        viol = np.zeros(n_env, bool)
        mingap = np.full(n_env, 1e9)
        interv, hard, speed = np.zeros(n_env), np.zeros(n_env), np.zeros(n_env)
        for t in range(T):
            obs = w.obs_hist()
            v = w.ev.copy()
            a_nom, dv = nominal_acc(obs, v)
            q = np.zeros(n_env)
            a = a_nom
            if variant != "nominal":
                g_hat = net(torch.from_numpy(obs), torch.from_numpy(np.repeat(a_nom[:, None], H_PRED, 1)
                                                                     .astype(np.float32))).numpy()
                if cps is not None:
                    q = np.array([c.quantile() for c in cps])
                g_lo = g_hat - q[:, None] * sigma[None]
                if variant == "cbf_aci":
                    a = np.array([cbf_qp(a_nom[i], v[i], g_lo[i, 0], max(v[i] + dv[i], 0.0)) for i in range(n_env)])
                else:
                    tau = DT * np.arange(1, H_PRED + 1)[None]
                    room = g_lo + ego_disp(v[:, None], a_nom[:, None], tau) - D_MIN
                    a, _ = kkt_shield(a_nom, v, room)
            if record is not None:
                record.append(dict(t=t, ep=e, ex=w.ex[0], ev=v[0], cx=w.cx[0].copy(), cy=w.cy[0].copy(),
                                   a_nom=a_nom[0], a=a[0], q=q[0],
                                   g_hat=None if variant == "nominal" else g_hat[0].copy(),
                                   alpha_t=cps[0].a_t if isinstance(cps and cps[0], ACI) else ALPHA,
                                   gap=w.in_lane_gap()[0]))
            buf_obs.append(obs); buf_q.append(q); buf_a.append(a)
            w.step(a)
            g = w.in_lane_gap()
            buf_g.append(g)
            live = ~w.collided
            mingap = np.minimum(mingap, g)
            viol |= ((g < D_MIN) | (g / np.maximum(w.ev, 0.1) < 0.5) & (w.ev > 2.0))
            interv += np.abs(a - a_nom) * live
            hard += (a < -4.0) * live
            speed += w.ev
            # delayed conformal feedback: score the prediction made H steps ago under the EXECUTED actions
            j = t - H_PRED + 1
            if cps is not None and j >= 0:
                o_j = torch.from_numpy(buf_obs[j])
                acts = torch.from_numpy(np.stack(buf_a[j:j + H_PRED], 1).astype(np.float32))
                g_true = np.stack(buf_g[j:j + H_PRED], 1)
                s = scores(net(o_j, acts).numpy(), g_true, sigma)
                for i, c in enumerate(cps):
                    if not w.collided[i] and isinstance(c, ACI):
                        c.update(s[i], buf_q[j][i])
                cov_all.append(s <= buf_q[j])
        eps.append(dict(collision=w.collided.copy(), violation=viol, min_gap=mingap, intervention=interv / T,
                        hard_brake=hard / T, mean_speed=speed / T))
    out = {k: np.concatenate([d[k] for d in eps]) for k in eps[0]}
    summ = {k: float(np.mean(v)) for k, v in out.items()}
    summ["n_episodes"] = int(len(out["collision"]))
    summ["coverage_online"] = float(np.mean(cov_all)) if cov_all else None
    return summ


def part_closed(seed):
    net, sigma, cal = load_model(seed)
    res = {}
    for ood in (False, True):
        for var in VARIANTS:
            t0 = time.time()
            r = closed_loop(net, sigma, cal, var, ood, seed=seed)
            r["sec"] = time.time() - t0
            res[f"{'ood' if ood else 'id'}_{var}"] = r
            print(seed, "ood" if ood else "id", var, {k: round(v, 3) if isinstance(v, float) else v
                                                       for k, v in r.items()}, flush=True)
    json.dump(res, open(OUT / f"closed_loop_s{seed}.json", "w"), indent=1)


# ============================================================================================= latency
@torch.no_grad()
def part_latency(n=3000):
    """Single vehicle, one control step. Shield-only and full pipeline (WAM forward + ACI quantile + shield)."""
    net, sigma, cal = load_model(0)
    rng = np.random.default_rng(0)
    d = load("test_ood")
    cp = ACI(cal, ALPHA, GAMMA)
    for _ in range(200):
        cp.recent.append(float(rng.choice(cal)))
    res = {}
    for name in ("kkt", "cbf"):
        shield_t, full_t = [], []
        for i in range(n):
            k = rng.integers(len(d["gap"]))
            obs = torch.from_numpy(d["obs"][k:k + 1])
            v = float(d["obs"][k, -1, 0] * 30)
            a_nom = float(rng.uniform(-3, 1.5))
            t0 = time.perf_counter()
            g_hat = net(obs, torch.full((1, H_PRED), a_nom)).numpy()
            q = cp.quantile()
            g_lo = g_hat - q * sigma[None]
            t1 = time.perf_counter()
            if name == "kkt":
                tau = DT * np.arange(1, H_PRED + 1)[None]
                room = g_lo + ego_disp(np.array([[v]]), np.array([[a_nom]]), tau) - D_MIN
                kkt_shield(np.array([a_nom]), np.array([v]), room)
            else:
                cbf_qp(a_nom, v, float(g_lo[0, 0]), v)
            t2 = time.perf_counter()
            shield_t.append((t2 - t1) * 1e3)
            full_t.append((t2 - t0) * 1e3)
        st, ft = np.array(shield_t[100:]), np.array(full_t[100:])
        res[name] = dict(shield_median_ms=float(np.median(st)), shield_p99_ms=float(np.percentile(st, 99)),
                         full_median_ms=float(np.median(ft)), full_p99_ms=float(np.percentile(ft, 99)))
        print(name, {k: round(v, 4) for k, v in res[name].items()})
    res["p99_ratio_shield_cbf_over_kkt"] = res["cbf"]["shield_p99_ms"] / res["kkt"]["shield_p99_ms"]
    res["p99_ratio_full_cbf_over_kkt"] = res["cbf"]["full_p99_ms"] / res["kkt"]["full_p99_ms"]
    res["params"] = int(sum(p.numel() for p in net.parameters()))
    json.dump(res, open(OUT / "latency.json", "w"), indent=1)


# ============================================================================================= report
def ci(x):
    x = np.asarray(x)
    return f"{x.mean():.3f} [{x.min():.3f}..{x.max():.3f}]"


def part_report():
    ol = json.load(open(OUT / "open_loop.json"))
    lat = json.load(open(OUT / "latency.json"))
    cl = {s: json.load(open(OUT / f"closed_loop_s{s}.json")) for s in SEEDS}
    S = dict(open={}, closed={}, latency=lat)
    L = ["# Results (toy CS-WAM, synthetic longitudinal driving)\n",
         f"Target coverage 90 % (alpha = 0.1), ACI gamma = {GAMMA}, alpha_t floored at 0.005 for the quantile, labels arrive 20 steps (2 s) late. "
         "3 world-model seeds x 5 stream orders = 15 runs per cell; mean [min..max].\n",
         "## Open-loop coverage of the 2 s lower bound on the in-lane gap\n",
         "| stream | method | coverage | mean bound margin (m) | per-seed means |", "|---|---|---|---|---|"]
    for name in ("id", "ood", "shift"):
        for meth in ("static", "aci"):
            ks = [k for k in ol if k.endswith(f"_{name}_{meth}")]
            cov = [ol[k]["coverage"] for k in ks]
            wid = [ol[k]["width_m"] for k in ks]
            per = [np.mean([ol[k]["coverage"] for k in ks if k.startswith(f"s{s}_")]) for s in SEEDS]
            S["open"][f"{name}_{meth}"] = dict(coverage=float(np.mean(cov)), cov_min=float(np.min(cov)),
                                               cov_max=float(np.max(cov)), width=float(np.mean(wid)),
                                               per_seed=[float(p) for p in per])
            if name == "shift":
                S["open"][f"{name}_{meth}"]["second_half"] = float(np.mean([ol[k]["coverage_second_half"] for k in ks]))
                S["open"][f"{name}_{meth}"]["first_500"] = float(np.mean([ol[k]["coverage_first_500_after_shift"]
                                                                          for k in ks]))
            L.append(f"| {name} | {meth} | {ci(cov)} | {np.mean(wid):.2f} | " + " / ".join(f"{p:.3f}" for p in per) + " |")
    mae_id = np.mean([ol[k]["mae"] for k in ol if k.endswith("_id_static")])
    mae_ood = np.mean([ol[k]["mae"] for k in ol if k.endswith("_ood_static")])
    S["open"]["mae_id"], S["open"]["mae_ood"] = float(mae_id), float(mae_ood)
    L += ["", f"World-model gap MAE over 2 s: ID {mae_id:.2f} m, OOD {mae_ood:.2f} m.", "",
          "## Closed loop (32 cars x 25 consecutive 12 s episodes = 800 episodes per cell per seed)\n",
          "| traffic | controller | collision | violation | min gap (m) | intervention (m/s^2) | hard-brake frac | "
          "mean speed (m/s) | online coverage |", "|---|---|---|---|---|---|---|---|---|"]
    for reg in ("id", "ood"):
        for var in VARIANTS:
            rs = [cl[s][f"{reg}_{var}"] for s in SEEDS]
            m = {k: float(np.mean([r[k] for r in rs])) for k in ("collision", "violation", "min_gap", "intervention",
                                                                 "hard_brake", "mean_speed")}
            cv = [r["coverage_online"] for r in rs if r["coverage_online"] is not None]
            m["coverage_online"] = float(np.mean(cv)) if cv else None
            m["collision_per_seed"] = [r["collision"] for r in rs]
            S["closed"][f"{reg}_{var}"] = m
            L.append(f"| {reg} | {var} | {100 * m['collision']:.1f} % ({' / '.join(f'{100 * c:.1f}' for c in m['collision_per_seed'])}) "
                     f"| {100 * m['violation']:.1f} % | {m['min_gap']:.2f} | {m['intervention']:.2f} | "
                     f"{100 * m['hard_brake']:.1f} % | {m['mean_speed']:.2f} | "
                     + ("- |" if not cv else f"{100 * m['coverage_online']:.1f} % |"))
    L += ["", "## Latency (one vehicle, one control step, 1 thread, 2,900 timed calls after 100 warm-up)\n",
          "| | shield median (ms) | shield P99 (ms) | full step median (ms) | full step P99 (ms) |", "|---|---|---|---|---|"]
    for k in ("kkt", "cbf"):
        r = lat[k]
        L.append(f"| {k} | {r['shield_median_ms']:.4f} | {r['shield_p99_ms']:.4f} | {r['full_median_ms']:.3f} | "
                 f"{r['full_p99_ms']:.3f} |")
    L += ["", f"P99 ratio CBF-QP / KKT: shield only {lat['p99_ratio_shield_cbf_over_kkt']:.1f}x, full step "
          f"{lat['p99_ratio_full_cbf_over_kkt']:.2f}x. World model: {lat['params']:,} parameters.", "",
          "*Paper (abstract):* coverage 89.8-90.5 % vs 42.5-51.4 % static CP (Occ3D-nuScenes, OccStress-nuScenes, "
          "5 seeds); 2,400 MetaDrive episodes: OOD collisions 49.0 % -> 0.0 %, violations 59.0 % -> 31.0 %; "
          "1.59 ms median (618 Hz), P99 3.56x lower than CBF-QP."]
    json.dump(S, open(OUT / "summary.json", "w"), indent=1)
    open(OUT / "RESULTS.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["open", "closed", "latency", "report"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(1)
    dict(open=part_open, closed=lambda: part_closed(a.seed), latency=part_latency, report=part_report)[a.part]()
