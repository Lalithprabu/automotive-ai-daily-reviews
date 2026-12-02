# Sourcing

**Paper:** "An Adaptive Physics-Guided Framework for Lithium-Ion Battery Temperature Forecasting", Khoa Tran,
Phone Wai Yan Moe, Tri Le. arXiv 2611.41213 (cs.AI, cs.LG), submitted 30 Nov 2026. No code link found.

**What I could read:** the abstract and metadata, via the third-party mirrors arcxiv.org, syncai.news and
arxivlens.com (all three agree). arxiv.org itself (abs, html, pdf) returned rate-limit errors throughout this
run, so I did not see the full paper.

**Taken from the abstract:**
* the task: battery surface-temperature forecasting that accounts for operating history, inter-variable
  dependencies and cell-to-cell variation;
* the ingredients: a second-order equivalent circuit model with hysteresis plus an extended Kalman filter for
  SOC, polarisation voltages and hysteresis; an inverted Transformer (iTransformer) and a GRU for inter-variable
  and temporal dynamics; LoRA for parameter-efficient online adaptation using only previously observed
  temperature targets;
* the evaluation: two experimental datasets (LCO and NMC cells), loading profiles, ambient 5-45 °C;
* the numbers: RMSE 0.0491 / 0.1703 / 0.5867 °C (LCO) and 0.0065 / 0.1037 / 0.2556 °C (NMC) at 10 / 100 / 300 s;
  significantly better than learned baselines at every horizon on LCO, only at 10 s on NMC.

**My construction (not from the paper):** the synthetic cell simulator (ECM + two-node thermal model, all
parameters, aging shift, loads, sensor noise), the EKF tuning, the model name "ECM-iTGRU", every layer size, the
fusion and decoder design, the cumulative-sum output, the use of a known 300 s load plan, the per-horizon loss,
the LoRA placement, rank, schedule and learning rate, all baselines, metrics and results. The paper's own
baselines are not named in the abstract, so none of mine correspond to them.
