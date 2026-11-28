🚀 **[Day 85] Deep Dive: ProMo-CoOp, Trajectory Prediction That Obeys Traffic Rules**

🎬 **AI in action (watch the clip):** cars approach a signalised junction. Green is where each car really drives over the next 3 s. Red: a neural multi-modal predictor. Blue: ProMo-CoOp. A side panel shows, for each car facing a red light, how likely it is to stop and whether the rule was imposed on its prediction.

**What is it?**
ProMo-CoOp (arXiv 2611.28720, Li, Balaci, Cleaveland, Tron, 24 Nov) replaces a black-box predictor with behaviour modes plus convex optimisation. Traffic rules can be added as Signal Temporal Logic (STL) constraints.

🏗️ **The Architecture Shift**
* **The Blueprint:** a Gaussian Mixture Model clusters trajectories into behaviour modes. At prediction time, a convex optimisation produces one trajectory per mode.
* **Core Innovation:** STL rules (e.g. "stay behind the stop line while red") enter the optimisation. Conditional Flow Matching estimates how likely each rule is to hold.

🔄 **The Evolution: Neural Regressor vs. ProMo-CoOp**
* **Old Way:** one network regresses K trajectories. It follows rules only as well as the data taught it.
* **New Way:** modes you can inspect, an optimiser you can constrain, and a learned probability that decides when a rule applies.

📈 **Key Improvements**
* Paper: beats state-of-the-art baselines. The abstract gives no numbers or dataset.
* 🔬 My synthetic rebuild (8,000 held-out windows, 3 seeds):
* 🚦 The flow-matching gate gives P(stop) = 0.997 for cars that stop and 0.12 for red-light runners. It imposes the rule on 98% of stoppers and 12% of runners.
* ✅ With 1,000 training windows, rule-breaking top-1 predictions drop from 4.5% to 1.0%.
* 🎯 Runners' top-1 error: 1.07 m vs 1.26 m for the neural baseline (CI includes 0).

⚠️ **Current Limitations**
* The headline claim did NOT reproduce. The neural baseline wins: minADE6 0.17 vs 0.24 m, top-1 0.40 vs 0.43 m.
* Data efficiency didn't hold either. With 1,000 windows, ProMo is the least accurate (0.52 vs 0.45 m), though its paths stay smooth.
* The GMM needed 96 modes and was still improving at the top of my grid.
* Always enforcing the rule pushes runners' error from 1.0 to 7.9 m. The gate is essential.
* The smoothness term was tuned to zero, so the optimiser only matters when a rule is active.
* Invented junction, one rule, no benchmark.

💡 **Visualizing the Concept**
Diagram: top, a red "history → network → 6 trajectories" path. Below, a blue path: GMM modes → one convex QP per mode. An orange branch: flow-matching samples → P(stop-line rule) → "add the rule as bounds if P ≥ 0.5".
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #TrajectoryPrediction #ADAS #SignalTemporalLogic #FlowMatching #AutonomousVehicles #TechReview
