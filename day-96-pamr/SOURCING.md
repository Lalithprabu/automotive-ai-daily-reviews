# Sourcing

**Paper:** "PAMR: Precedence-Aware Mode Repair for Multimodal Trajectory Forecasting", Amirreza M. Shebly, Ehsan
Garaaghaji, Doruk Oner. arXiv 2612.09020 (cs.CV), listed 2026-12-08. Code: "will be released upon acceptance".

**What I read:** the abstract only, through two mirrors (arxivsignals.io and alphaxiv.org/abs). arxiv.org /pdf and /html
were rate-limited twice by the fetch service, and the alphaxiv PDF page carried only a truncated abstract.

**From the paper (abstract, paraphrased):** the precedence relation over agent-zone entry events; the three diagnostic
names (precedence coverage, order-collapse rate, bad-winner selection); that learned K-mode predictors fail all three
on four datasets and several model families; the two stages (PAMR-Warp: monotonic time-warp re-timing of base modes
into precedence-targeted candidates; PAMR-Select: precedence estimated from agent context, order-consistent mode picked
from the pool); and the qualitative claim (better diagnostics, geometric accuracy preserved). The abstract has no
numbers, and none are quoted.

**Mine:** the simulator, both forecaster families, the precedence net, exact diagnostic definitions, the warp rate laws
(hold / advance, stop margin, decel / accel limits, r <= 4, the 8 m/s² cap), the slot-replacement and scoring rule,
the validation rule, every number in this repository, and the clip selection rule.

**Search window (2026-11-25 to 2026-12-09):** arXiv cs.RO /new and /pastweek (stored copies, 7 Dec, page 1 only), cs.CV
/new (stored copy, 7 Dec), web search. Runner-ups: 2612.08146 OccCopy (occupancy world-model copy head, mIoU 17.49 ->
18.20 %, honest benchmark critique; occupancy was already covered on Days 92-93); 2612.11530 (interpretable crossing-order
prediction in unprotected left turns, 14 drivers, AUC 0.924 vs 0.943 for a logistic baseline); 2612.11311 Motion Prior
Conditioning (generic video point forecasting, not automotive). Battery / V2X: nothing new found in the window.
