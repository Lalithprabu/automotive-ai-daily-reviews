🚀 **[Day 98] Deep Dive: OOD-Aware Joint Prediction & Planning**

🎬 **AI in action (watch the clip):** one network predicts the other cars AND plans the ego, in three highway scenes: an adversarial cut-in, a lead car's emergency brake, a fast but harmless road. Top: real logs only. Bottom: + counterfactual training + a filter that brakes when no candidate looks like real driving.

**What is it?**
arXiv 2612.15629 (Zhang, Shi, Lou, Lv, 9 Dec) trains a joint predictor-planner on real and generated critical scenes, then checks every candidate before it drives. If nothing passes, a contingency plan takes over.

🏗️ **The Architecture Shift**
* **The Blueprint:** Stackelberg-style sequential optimisation + diffusion generate counterfactual scenes → encoder trained on real + counterfactual → K joint candidates (ego plan + other agents).
* **Core Innovation:** two OOD checks per candidate: contrastive similarity to the scene, and reconstruction error of a decoder fitted on real data only.

🔄 **The Evolution: Imitation JPP vs. OOD-Aware JPP**
* **Old Way:** trained on clean logs where critical events are rare, the model is confidently wrong when one happens.
* **New Way:** generate the critical events for training, and refuse to act on candidates the model can't vouch for.

📈 **Key Improvements (paper)**
* 🎯 85.3% overall success for the best variant, closed loop: trained on Argoverse 2, tested on AV2, HighD, RounD, NGSIM and nuScenes, log replay to adversarial agents

🔬 **My CPU rebuild** (toy 2-lane highway, 4 test sets × 500 episodes, 3 seeds):
* 🛡️ Counterfactual cut-ins in training: collisions on adversarial cut-ins 10.7% → 0%
* 🚨 Filter on an emergency brake never seen in training: success 38.8% → 44.8%
* ⚡ 1.0 ms per scene on one CPU thread

⚠️ **Current Limitations**
* False alarms cost: with the filter, success fell 99.7% → 91.7% on adversarial scenes and 98.1% → 89.1% on fast benign roads (needless braking, as the authors warn).
* Net effect: 84.1% overall with counterfactuals alone, 81.2% with the filter.
* The decoder fitted on real data flags exactly the hard manoeuvres the counterfactuals taught.
* The contrastive score almost never fired (<1% of replans). Reconstruction did the work.
* Seed-sensitive: 74.0-84.9% for the full variant.
* A brake can't fix late detection: 53% still crash in the emergency-brake set.
* Toy world, my own success metric: not comparable to the paper's 85.3%.

💡 **Visualizing the Concept**
Diagram: real logs + Stackelberg counterfactuals → joint predictor → K candidates → contrastive and reconstruction gates → "both pass?" → execute, or contingency brake.
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #AutonomousVehicles #MotionPlanning #TrajectoryPrediction #OODDetection #MachineLearning #TechReview
