# Sourcing (Day 91)

**Paper:** "GLANCE-LT: Human Planning-Aware Modelling for Long-Term Pedestrian Crossing Prediction", Leonardo
Vinkestijn and Shaodi You (University of Amsterdam, per awesomepapers.io), arXiv
[2611.37512](https://arxiv.org/abs/2611.37512), cs.CV. arXiv v1 announced 30 Nov 2026 (AI Wiki); ArxivLens lists
27 Nov 2026. Comments: "11 pages, 7 figures, 3 tables. Supplementary material and GIFs" on GitHub.

**What I read**
* arxiv.org (abs, html, pdf): **rate-limited for the whole run**. I never read the main paper.
* Abstract and metadata: aiwiki.equalexperts.ai, arxivlens.com, awesomepapers.io (the last two also carry
  AI-written summaries, which I did not use for any number).
* **The authors' GitHub repository** (Leonardovink/GLANCE-LT-Human-Planning-Aware-Modelling-for-Long-Term-Pedestrian-Crossing-Prediction),
  cloned: `supplementary.pdf` (8 pages) and four GIFs of PIE test clips. The supplementary gives:
  * why 2-4 s (braking times, a review of 40 papers: 14 test beyond 2 s, 7 reach 4 s),
  * the cue statistics at 4 s on PIE (head turned to the road 73 % vs 37 %, standing 34 % vs 64 %, moving towards
    the road 38 % vs 30 %),
  * the **full prompt** (system text, 7 cues, the ego-speed sentence, the no-cue ablation prompt),
  * model sizes (Qwen2.5-VL-32B + LoRA r = 8: 70.7 M trainable = 0.21 %; Qwen3-VL-8B + LoRA 21.8 M; TrEP 14.1 K;
    PVIM 27.7 M; one H100, bfloat16),
  * the **evaluation protocol** (threshold and fusion beta tuned on a stratified half per TTE, 20 splits),
  * the inputs of every baseline, training on PIE set01/02/04 with TTE 2-4 s, validation set05/06, test set03,
  * **Table S4 = the paper's Table 1 plus one extra row** (AUC / F1 / Acc at 4 / 3 / 2 / 1 s for every method),
  * Table S5 (JAAD, trained on PIE), S6-S7 (VGGT ego speed), S8 (Qwen3-VL-8B), S9 (32-frame observation),
    S10 (cue leave-one-out after fusion).
* Not available to me: the main paper's Section 4 text (how the "yes" score is read, the LoRA loss/epochs, the
  exact fusion definition beyond "beta"), its Table 3 (cue ablation of the VLM alone) and its dataset counts.
  I assume the score is P("yes") and the fusion is `beta * s_vlm + (1 - beta) * s_geo`; the supplementary's
  "beta from 0 to 1" is consistent with that but does not spell it out.

**Table S4 extraction.** The PDF's table came out as twelve columns of numbers. I mapped them to (TTE, metric)
by matching the GLANCE-LT rows to Table S8, which repeats them (VLM only 0.78/0.55/0.77 | 0.83/0.58/0.80 |
0.86/0.63/0.81 | 0.85/0.60/0.80; VLM + TrEP 0.84/0.66/0.81 | 0.89/0.73/0.84 | 0.89/0.74/0.85 | 0.88/0.78/0.87).

**Everything else is mine:** the synthetic world and renderer, the "VLM-lite" stand-in and its pretraining, the
geometric baselines (TrEP-lite, PVIM-lite), and all toy numbers.
