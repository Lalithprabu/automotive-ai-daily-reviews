🚀 **[Day 96] Deep Dive: PAMR, a Forecaster Should Know Who Goes First**

🎬 **AI in action (watch the clip):** an unprotected intersection, two cars, one forecaster. Left: 6 predicted futures, all saying "A goes first". The truth (white rings): B goes first. Right: PAMR re-times one mode so B enters first, and the true order is back in the set.

**What is it?**
arXiv 2612.09020 argues that trajectory forecasters are graded on metres of error, while the safety question at a junction is the order: who enters the conflict zone first. PAMR is a post-hoc fix you bolt onto a frozen K-mode predictor.

🏗️ **The Architecture Shift**
* **The Blueprint:** frozen K-mode forecaster → precedence of each mode (which agent enters the zone first) → PAMR-Warp → PAMR-Select.
* **Core Innovation:** a monotonic time warp keeps each predicted path but changes when the car is on it. That turns a "goes first" mode into a "yields" mode. A context model then picks a mode whose order matches its estimate.

🔄 **The Evolution: minADE-Only K-Mode Forecasting vs. PAMR**
* **Old Way:** winner-take-all training spends modes on geometry (left/straight/right). The K futures can all tell the same order story, or the top-1 can pick the wrong order.
* **New Way:** three diagnostics (precedence coverage, order-collapse rate, bad-winner selection) plus a repair step that needs no retraining.

📈 **Key Improvements (paper)**
* 🎯 Better coverage, less collapse, fewer bad winners, with geometric accuracy preserved: four datasets, several model families. The abstract gives no numbers; code comes after acceptance.

🔬 **My CPU rebuild** (synthetic 2-car junction, 3×3 maneuvers, K = 6, 3 seeds, windows where the order is still open):
* Marginal forecaster: coverage 90.1 % → 99.5 %, order collapse 11.1 % → 3.4 %
* Top-1 order accuracy 67.8 % → 75.4 %, minADE 0.49 → 0.41 m
* Joint forecaster: coverage was already ~100 %, nothing to repair

⚠️ **Current Limitations**
* It is model-dependent. My jointly trained predictor already covered both orders, so PAMR had nothing to fix. The gain showed up on marginal (per-agent) models.
* A filled order is not a chosen order: bad-winner rate stayed ~24 %, and in the clip the top-1 stays wrong because the precedence model is wrong too.
* Re-timed modes brake harder (mean 4.9 vs 2.9 m/s²; P95 7.0).
* One zone, two agents; real junctions have many.
* ~17 ms per scene unbatched.

💡 **Visualizing the Concept**
Diagram: frozen forecaster → K modes tagged by order → diagnostics → warp (yielder holds 1.5 m short of the zone until the leader clears, leader's stall compressed) → select (log p_mode + λ·log P_order) → repaired K-set.
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #TrajectoryPrediction #ADAS #AutonomousVehicles #MachineLearning #DeepLearning #TechReview
