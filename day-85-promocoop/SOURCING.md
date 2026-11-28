# Sourcing & honesty disclosure (Day 85, ProMo-CoOp)

**Paper:** "Data-Driven Trajectory Prediction via Probabilistic Modes and Constrained Optimization", by Danyang Li,
Ana Theodora Balaci, Matthew Cleaveland and Roberto Tron (cs.RO). [arXiv 2611.28720](https://arxiv.org/abs/2611.28720),
listed 24 Nov 2026.

**Read via:** the arXivSignals mirror of the abstract (arxiv.org has been rate-limited on recent runs). I did not
read the full paper, its datasets, its baselines or any code. No code link appears in the abstract.

## Paper-sourced (abstract level only)
* ProMo-CoOp is a two-stage framework. Stage 1 clusters trajectories into behavioural modes with a Gaussian Mixture
  Model.
* At prediction time, a convex optimisation produces one candidate trajectory per mode.
* Optional Signal Temporal Logic (STL) constraints can be added, using predicate satisfaction probabilities
  estimated with Conditional Flow Matching (CFM).
* The authors report that it outperforms state-of-the-art baselines. **The abstract gives no numbers and names no
  dataset, so no paper number is quoted anywhere in this repo.**

## My construction (not paper-sourced)
* The whole synthetic signalised intersection: geometry, IDM driving, signal cycle, the 6% red-light runners,
  dilemma-zone behaviour and noise.
* How the GMM is used: fitted on the joint [history features, future] vector so each component gives p(k | h) and a
  history-conditioned mean (Gaussian conditioning). The paper may instead cluster futures only and classify the
  mode.
* The QP objective (Mahalanobis distance to the mode mean under the conditional covariance + acceleration penalty),
  the ADMM solver and the λ / K selection on validation.
* The single STL spec (G over the red interval of "stay behind the stop line") and how the probability is used:
  enforce the spec in every mode's QP when P_CFM(φ) ≥ 0.5. The paper's exact use of the probabilities (gating,
  chance constraints, weighting…) is not in the abstract.
* The baselines: DeepMTP (a winner-takes-all multi-modal MLP regressor) and CFM sampling as a generative predictor.
* Every number in `results/`.

The synthetic numbers are NOT comparable to anything in the paper.
