# Sourcing and honesty note (Day 83)

**Paper:** *ObsBridge: Observation-Grounded Conditioning for Ego Trajectory Prediction*, Zhenhao Wang, Shaofeng Liang,
Jiemin Wu, Sijia Chen, Keni Shi, Nan Li, Wenshuo Chen, Bowen Tian, Runwei Guan, Yutao Yue (cs.CV),
arXiv [2611.32447](https://arxiv.org/abs/2611.32447), submitted 24 Nov 2026. The authors list code at
https://github.com/shawnliang420/ObsBridge. I did not use it.

**What I read:** the abstract only, through the arXivSignals and arcxiv mirrors. arxiv.org was rate-limited. I did not
read the full text, tables, ablations or the limitations section.

**From the abstract:**
* The task is pedestrian forecasting from ego-view observations, where occlusion, limited visibility and tracking
  errors corrupt the history.
* Criticism of prior work: impute-then-forecast predictors are trained on clean histories. Auxiliary reconstruction
  computes interactions on raw corrupted coordinates.
* Method:
  * A frozen estimator recovers history from agent-relative and ego-relative positions, image-plane locations and
    visibility.
  * An agent-wise curriculum replaces clean teacher histories with estimated ones before context encoding.
  * A residual geometry adapter fuses the encoded motion with the original observation evidence.
  * Social attention conditions a flow-based trajectory generator.
* Result: on EgoTraj-TBD, minADE@20 drops by 6.5% and minFDE@20 by 8.7%. The abstract also claims SOTA "across
  multiple benchmarks", without numbers.

**My construction (everything else):**
* The 2D social-force world, the camera model and the corruption model: field of view, occlusion, track-loss bursts,
  depth noise and identity switches.
* The feature layout and the BiGRU estimator.
* The MLP motion encoder, the adapter's gating form and zero initialisation, the 2-layer social Transformer, and
  rectified flow with 10 Euler steps.
* The curriculum schedule (0 to 1 between 10% and 60% of training).
* All sizes, the losses, the baselines and the ablations.

The simulation clip uses a streaming version of the same corruption model, so gaps persist across frames. Track-loss
bursts are a per-step hazard in the clip, where the training data assigns one gap per agent per window.

**What this is not:** it is not the authors' model, data, benchmark or numbers. The absolute errors cannot be compared
with EgoTraj-TBD.
