# Sourcing

**Paper:** "Accurate Battery Health Estimation with Uncertainty Awareness" (Amira Bellali, Mamadou Keita,
Abdessamad AitElCadi, Mohamed Amine Boudia, Smail Niar, Hamza Ouarnoughi), arXiv 2612.17076, listed 10-11 Dec 2026
(cs.AI / eess.SP). The short name "BEM-SOH" is the paper's.

**What I could read:** the abstract, through two mirrors (readsearch.ai and arxivsignals.io). The arxiv.org abstract
page was rate-limited by the fetch service twice (the limit is the fetch service's, not arXiv's). I did not read the
full text, tables or figures, and found no code.

**Taken from the abstract (paraphrased, numbers kept):**
* Gaps addressed: little validation on heterogeneous data, capturing both local patterns and long-term degradation,
  and missing reliable uncertainty.
* Model: multi-scale convolutions, a bidirectional Mamba encoder, attention pooling and an evidential regression head
  giving aleatoric and epistemic uncertainty; post-hoc isotonic calibration of the prediction intervals.
* MIT-Stanford dataset: MAE 0.0917 %, R^2 0.9986; calibration cuts interval width by 77 % with PICP 0.9109;
  1.12 M parameters; millisecond batched inference.
* Baselines are not named in the abstract.

**Mine (not from the paper):** the synthetic LFP fleet and its measurement windows, all layer sizes (48 k parameters,
not 1.12 M), the pure-PyTorch selective scan, the evidential loss weight (0.01), the isotonic recipe (Kuleshov et
al. 2018 on held-out cells), the 90 % nominal level, all baselines and the shift set. The paper's input format
(which signals, windowing, per-cycle vs within-cycle) is unknown to me; I chose within-cycle partial charge windows.

**References for the method pieces:** Amini et al., "Deep Evidential Regression", NeurIPS 2020 (NIG head and
regulariser); Kuleshov et al., "Accurate Uncertainties for Deep Learning Using Calibrated Regression", ICML 2018
(isotonic recalibration); Gu & Dao, "Mamba", 2023 (selective state spaces); Severson et al., Nature Energy 2019
(the MIT-Stanford fast-charging dataset the paper uses).
