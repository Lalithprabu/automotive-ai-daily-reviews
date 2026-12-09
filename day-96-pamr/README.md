# Day 96 - PAMR: precedence-aware mode repair for multimodal trajectory forecasting

A toy re-implementation of **"PAMR: Precedence-Aware Mode Repair for Multimodal Trajectory Forecasting"** (Amirreza M.
Shebly, Ehsan Garaaghaji, Doruk Oner; cs.CV), [arXiv 2612.09020](https://arxiv.org/abs/2612.09020), listed 8 Dec 2026.
Rebuilt from the **abstract only**: the paper's text, equations, datasets and numbers were not readable from here, and
code is promised "upon acceptance". The world is a **synthetic two-car unprotected intersection**. Everything trains on 2
CPUs in about 15 minutes. See [SOURCING.md](SOURCING.md).

![simulation](assets/pamr_simulation.gif)

![architecture](assets/architecture.png)

## What the paper claims (abstract)
* Multimodal (K-mode) trajectory forecasters are judged on **geometric error** (minADE / minFDE). In interactive driving
  the outcome that matters is often **who enters a shared conflict zone first**: a **precedence relation over
  agent-zone entry events**.
* Three diagnostics: **precedence coverage**, **order-collapse rate**, **bad-winner selection**. Learned K-mode
  predictors fail on all three, across four widely used datasets and several model families: the true order is often
  missing, modes collapse onto redundant orders, and the top mode can have the wrong order even when a right-order
  mode exists.
* **PAMR**, post-hoc on a frozen predictor: **PAMR-Warp** re-times base modes with a **monotonic time warp** to
  create precedence-targeted candidates; **PAMR-Select** estimates precedence from agent context and picks an
  order-consistent mode from the combined pool.
* Claimed: better coverage, lower collapse, fewer bad winners, **geometric accuracy preserved**. No numbers in the
  abstract.

## Folder structure
```
day-96-pamr/
├── README.md / SOURCING.md / LINKEDIN_POST.md / SIMULATION_SCRIPT.md / requirements.txt
├── pamr/
│   ├── world.py      # vectorised 2-car junction simulator (3 x 3 manoeuvres, gap acceptance, hidden driver term),
│   │                 # precedence labels, training windows
│   └── models.py     # PyTorch core: BasePredictor (joint WTA), MarginalPredictor, PrecedenceNet,
│                     # precedence ops, TimeWarp (monotonic re-timing), PAMR (warp + select)
├── train.py          # --run data | --run model --seed N --family joint|marginal
├── evaluate.py       # --part tune | test (per seed and family) | report
├── simulate.py       # OpenCV "AI in action": base vs PAMR modes, coloured by precedence, + live telemetry
├── make_diagram.py   # assets/architecture.png
├── run_all.sh        # full pipeline on 2 CPUs (~15 min)
├── tests/test_pamr.py         # 9 tests
├── results/          # summary.json, RESULTS.md, tune_*.json, test_*.json, clip.json, logs/, ckpt/
└── assets/           # pamr_simulation.gif / .mp4, still_start.png, still_miss.png, still_end.png, architecture.png
```

## Run
```bash
pip install -r requirements.txt
./run_all.sh                 # data (~6 s) -> 6 models (~2.5 min each, 2 queues) -> tune/test -> report -> clip -> diagram -> tests
python simulate.py --show    # watch it live in an OpenCV window
pytest -q tests
```

## The toy setup (my construction unless stated)
* **World (10 Hz, 12 s episodes):** car A northbound, car B eastbound, conflict zone = the 14 x 14 m junction box. Each
  car goes straight (50 %), left (25 %, radius 8.75 m, <= 6.5 m/s) or right (25 %, radius 5.25 m, <= 5 m/s): 9 path
  combinations x 2 orders. Cruise 8-13 m/s, start 28-60 m from the box. **Who goes first:** A first iff free-flow
  arrival gap + hidden driver term N(0, 0.7 s) > 0. The yielder starts braking only 12-30 m before the box (until then
  the history has no cue), stops 1.5 m short, and goes once the leader has cleared the box by 2 m. 30 % of cars also
  slow down cautiously near the box, so braking alone does not reveal a yield.
* **Windows:** 2 s history -> 4 s future, only while neither car has entered the box. Train / val / test: 4,000 / 800 /
  1,600 episodes = 42,864 / 8,625 / 16,904 windows. **Order label:** which car enters the box first within 4 s (A,
  B, or neither: 0.7 %). **Contested:** |free-flow gap| < 1 s (53 %). **Open:** precedence net max prob < 0.9
  (21 % of test windows: the order is genuinely unresolved).
* **Two frozen base families (the abstract says "multiple model families"):**
  * **JOINT** (423 k params): one MLP emits 6 joint two-car modes and mode logits, winner-take-all on joint ADE.
  * **MARGINAL** (432 k): 6 modes per car (each car's own WTA), joint modes = the 6 most likely pairs of the 6 x 6
    product. This is how single-agent benchmark models are usually combined into a scene.
* **Precedence net** (39 k): MLP on the same histories -> P(A first, B first, neither); 93.4 % top-1 accuracy on test.
* **PAMR-Warp:** per car, s_new(t) = s_base(τ(t)), τ(t+1) = τ(t) + r(t), r >= 0: monotonic, same path, new timing. The
  **yielder** gets r <= 1 with a speed cap that stops it 1.5 m short of the zone (<= 4 m/s²) until the leader has left
  the zone + 0.5 s, then ramps at 2 m/s². The **leader** gets 1 <= r <= 4 before the zone (stall removed, back to
  max(current speed, 6 m/s)), then relaxes to the base profile at <= 2 m/s². Past the 4 s horizon the path continues
  straight at constant speed. A candidate is kept only if its order really is the target and its peak braking
  (0.5 s moving average) is <= 8 m/s².
* **PAMR-Select:** if an order with P_prec >= p_min is missing from the 6 modes, the best warped candidate of that
  order (parent log-prob - w) replaces the least likely mode whose order is held by at least 2 modes. Top-1 = argmax log
  p_mode + λ log P_prec(order). (λ, w, p_min) are picked per seed on **validation** with a pre-declared rule: max top-1
  order accuracy with minADE <= +1 % and top-1 ADE <= +3 %. Marginal: (0.5, 2.0, 0.1) on all seeds. Joint: λ = 0.
* **Diagnostics (my definitions):** coverage = the true order is among the 6 modes; collapse = all 6 modes have the
  same order; bad winner = top-1 has the wrong order, as a share of the covered windows; plus top-1 order accuracy.

## Results (3 seeds per family, 16,904 test windows; full tables in [results/RESULTS.md](results/RESULTS.md))

**Open windows** (the order is still undecided, n = 3,532-3,583):

| | coverage | collapse | bad winner | top-1 order acc | minADE (m) | minFDE (m) | top-1 ADE (m) |
|---|---|---|---|---|---|---|---|
| marginal, base | 90.1 % | 11.1 % | 24.8 % | 67.8 % | 0.487 | 1.227 | 1.574 |
| marginal, select only | 90.1 % | 11.1 % | **16.3 %** | 75.4 % | 0.487 | 1.227 | 1.592 |
| marginal, warp only | 99.5 % | 3.4 % | 31.9 % | 67.8 % | 0.409 | 0.916 | 1.574 |
| **marginal, PAMR** | **99.5 %** | **3.4 %** | 24.2 % | **75.4 %** | **0.409** | **0.916** | 1.593 (+1.2 %) |
| joint, base | 99.9 % | 0.4 % | 27.1 % | 72.8 % | 0.318 | 0.535 | 1.729 |
| joint, PAMR | 99.9 % | 0.4 % | 27.1 % | 72.8 % | 0.318 | 0.535 | 1.729 |

**All test windows (marginal):** coverage 97.6 -> 99.5 %, top-1 order accuracy 92.8 -> 94.4 %, minADE 0.259 -> 0.242 m,
minFDE 0.627 -> 0.561 m, top-1 ADE 0.636 -> 0.640 m. Seed spread on PAMR's coverage and top-1 accuracy: 0.1-0.2 points.
**Contested scenes (marginal):** coverage 95.8 -> 99.3 %, top-1 order accuracy 87.5 -> 90.2 %.

* Re-timed modes kept: 11.3 % of test windows get at least 1; a re-timed mode is top-1 in < 0.01 %.
* Peak braking (0.5 s moving average): re-timed modes mean 4.9, P95 7.0 m/s². The marginal base modes on the same
  estimator: mean 2.9, P95 4.9.
* Latency of the post-hoc stage (1 CPU thread): 17.8 ms median / 29.9 ms P99 for one scene (a 60-step Python loop),
  0.46 ms per scene batched.

| Claim (abstract) | This toy |
|---|---|
| Learned K-mode predictors miss the true precedence | **Only for the marginal family:** 90.1 % coverage in open windows (97.6 % overall). The joint WTA model covered ~100 % |
| They collapse onto redundant orders | **Marginal: 11.1 % in open windows** (most collapse overall, 58 %, is in windows where the order is already decided, where collapse is correct). Joint: 0.4 % |
| They pick bad winners | **Yes, both:** 25-27 % of covered open windows |
| PAMR raises coverage, lowers collapse | **Reproduced on marginal:** 90.1 -> 99.5 %, 11.1 -> 3.4 % |
| PAMR reduces bad winners | **Partly:** Select alone 24.8 -> 16.3 %; full PAMR 24.2 %, because the windows it newly covers are hard to decide |
| Geometric accuracy preserved | **Yes, better:** minADE -16 %, minFDE -25 % in open windows; top-1 ADE +1.2 % |

### Reading it honestly
* **Whether PAMR helps depends on the base model.** A jointly trained WTA model sees both cars, and "who yields" is
  its largest source of displacement variance, so 6 joint modes covered both orders almost always. PAMR found nothing to
  fill (the warp fired in 0.01 % of windows), and on validation any λ > 0 lowered top-1 accuracy: the precedence net
  (93.4 %) was no better than the joint model's own mode probabilities (93.8 %). The paper's failure modes appeared
  only when modes were formed from **independent per-agent** forecasts. That is plausible for real benchmarks, where
  many models are single-agent, but the paper's datasets and families could not be checked here.
* **Coverage is not choice.** Warp fills the missing order, but the filled mode inherits a penalised probability, so it
  is almost never top-1. The decision depends on the precedence net. In the clip the net is wrong early (it says A
  first with ~0.9), so PAMR's top-1 is wrong in the same 11 of 34 frames as the base.
* **Re-timing is not free.** The re-timed yielder has to stop where the base mode drove on, so its braking is harder
  than the base modes' (mean 4.9 vs 2.9 m/s²). On the marginal model 8-10 % of candidates are rejected (3-4 % miss
  their target order, the 8 m/s² cap removes 5-6 % of the rest). A planner that consumes these modes gets plausible
  but abrupt alternatives.
* **Better minADE is partly an artefact of the toy.** The re-timed mode often lands close to the true "stop and wait"
  future, which the marginal forecaster cannot represent jointly. The improvement is real for this world, but it
  favours a method that injects exactly that behaviour.
* **Toy limits:** one zone and two cars; scripted gap-acceptance drivers; MLP forecasters with no map encoder; the
  order is defined as box entry. Diagnostics, warp rates, selection rule and thresholds are mine. Nothing here measures
  the paper's models or datasets.

## Core module (`pamr/models.py`), abridged

```python
class TimeWarp(nn.Module):
    """Re-times one agent's predicted path without changing its geometry (no learnable parameters)."""

    def warp(self, p, speed, mode, t_release=None):
        """Run the rate law for T_EXT steps. mode: 'hold' (needs t_release (M,) in seconds) or 'advance'.

        Returns positions (M, T_EXT, 2), tau (M, T_EXT) and the peak braking (M,) in m/s^2.
        """
        M = len(speed)
        tau = torch.zeros(M)                         # warped time in steps; tau(0) = 0
        s = torch.zeros(M)                           # progress along the predicted path (m)
        v_prev = speed.clone()
        S, TAU, VEL = [], [], []
        s_stop = p["s_in"] - STOP_MARGIN             # hold point 1.5 m short of the conflict zone
        v_ref = speed.clamp_min(6.0)
        for t in range(T_EXT):
            vb = self.v_base(p, tau)                 # base speed at the warped time (M,)
            if mode == "hold":
                held = (t * DT) < t_release
                v_hold = (2 * A_DEC * (s_stop - s).clamp_min(0)).sqrt()    # can still stop at <= 4 m/s^2
                v_cap = torch.where(held, v_hold, v_prev + A_ACC * DT)     # after release: ramp at 2 m/s^2
                v_des = torch.minimum(vb, v_cap)
                r = torch.where(vb > 1e-3, (v_des / vb.clamp_min(1e-3)).clamp(0, 1), torch.ones_like(vb))
            else:
                before = s < p["s_in"]
                v_go = torch.maximum(vb, torch.minimum(v_prev + A_ACC * DT, v_ref))   # undo a predicted stall
                v_relax = torch.maximum(vb, v_prev - 2.0 * DT)                       # then relax smoothly
                v_des = torch.where(before, v_go, v_relax)
                r = torch.where(vb > 1e-3, (v_des / vb.clamp_min(1e-3)).clamp(1, R_MAX),
                                torch.where(v_des > 0.05, torch.full_like(vb, R_MAX), torch.ones_like(vb)))
            tau = tau + r                            # r >= 0  =>  tau monotonic  =>  the car never reverses
            s_new = self.s_base(p, tau)              # same path, new timing
            v_new = (s_new - s) / DT
            s, v_prev = s_new, v_new
            S.append(s), TAU.append(tau), VEL.append(v_new)
        S = torch.stack(S, 1)
        return self.positions(p, S), torch.stack(TAU, 1), peak_braking(torch.stack(VEL, 1))


class PAMR(nn.Module):
    """Post-hoc precedence-aware mode repair on a frozen K-mode predictor."""

    @torch.no_grad()
    def forward(self, cur, modes, logits, prec_logits, heading, speed, use_warp=True, use_select=True):
        N, K = logits.shape
        logp = logits.log_softmax(1)                                   # (N, K) mode log-probs
        lpp = prec_logits.log_softmax(1)                               # (N, 3) log P(A first, B first, neither)
        o_base = orders(modes)                                         # (N, K) precedence of each base mode
        S, LP, O = modes.clone(), logp.clone(), o_base.clone()
        warped = torch.zeros(N, K, dtype=torch.bool)
        brake = torch.zeros(N, K)
        r = torch.arange(N)
        if use_warp:
            cand, valid, peak = self.candidates(cur, modes, heading, speed)   # (2, N, K, 2, T, 2)
            for target in (0, 1):
                v_ok = valid[target] & (o_base != target)
                c_lp = torch.where(v_ok, logp - self.w, torch.full_like(logp, -math.inf))
                best = c_lp.argmax(1)
                need = (lpp[:, target].exp() >= self.p_min) & ~(O == target).any(1) & v_ok.any(1)
                cnt = F.one_hot(O, 3).sum(1)                           # modes per order
                elig = cnt.gather(1, O) >= 2                           # never remove the sole carrier of an order
                slot = torch.where(elig, LP, torch.full_like(LP, math.inf)).argmin(1)
                do = need & elig.any(1)
                idx = r[do]
                S[idx, slot[do]] = cand[target, idx, best[do]]
                LP[idx, slot[do]] = c_lp[idx, best[do]]
                O[idx, slot[do]] = target
                warped[idx, slot[do]] = True
                brake[idx, slot[do]] = peak[target, idx, best[do]]
        score = LP + (self.lam * lpp.gather(1, O) if use_select else 0.0)
        return S, LP, score.argmax(1), warped, brake
```

The full module (profile building, arc-length interpolation, candidate generation, both forecaster families,
precedence ops) is [pamr/models.py](pamr/models.py). The simulation is [simulate.py](simulate.py).
