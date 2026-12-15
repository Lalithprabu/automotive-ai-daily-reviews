# Sourcing

* **Paper:** Yiran Zhang, Hui Shi, Shanhe Lou, Chen Lv, "OOD-Aware Joint Prediction and Planning for Autonomous Driving
  with Contrastive Learning and Reconstruction-Based Filtering", arXiv 2612.15629 (cs.RO), submitted 9 Dec 2026.
* **What I read:** the abstract only, via arcxiv.org/abs/2612.15629 and arxivsignals.io/papers/2612.15629 (both
  paraphrased; numbers kept). arxiv.org/abs was rate-limited twice by the fetch service, so the PDF/HTML (method
  details, tables, ablations) was not read. No code link found.
* **From the abstract:** joint prediction-and-planning; Stackelberg-inspired sequential optimisation + diffusion models
  generate counterfactual samples; encoder trained on real + counterfactual samples; decoder learns to reconstruct
  anchors from the real dataset; inference filters candidates by contrastive similarity scores and reconstruction
  errors; contingency plan when no candidate passes; trained on Argoverse 2; closed-loop tests on AV2 test, HighD,
  RounD, NGSIM, nuScenes under log-replay, cooperative, hybrid-cooperative and adversarial settings; best variant
  85.3 % overall successful-accomplishment; the contingency can be over-conservative (unnecessary stops).
* **Mine, not the paper's:** the world, the expert, the Stackelberg follower rule, the omission of diffusion, the MLP
  predictor, the "anchor" interpretation (an auto-encoder of real joint futures), the constant-velocity residual input
  of both filters, the 2 % thresholds, the -6 m/s² contingency, the success definition, every number in RESULTS.md.
