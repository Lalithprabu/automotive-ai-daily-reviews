🚀 **[Day 100] Deep Dive: BATPriors: One Demo, Nine Futures**

🎬 **AI in action (watch the clip):** a planner reads a bird's-eye road raster, proposes 9 behaviour plans (left/keep/right × accel/cruise/decel) and commits to one. White = the expert's single demonstration, cyan = BATPriors, orange = a single-trajectory regressor. Scene 3 is its worst test case: a lane change into a car.

**What is it?**
arXiv 2612.13257 (Gui et al., 8 Dec) tackles a quiet flaw in end-to-end driving data: one expert trajectory per scene, even when several manoeuvres are valid. It learns scene-conditioned trajectory priors per behaviour.

🏗️ **The Architecture Shift**
* **The Blueprint:** learnable behaviour queries (lateral × longitudinal) attend to hidden states from multiple VLM layers → a decoder emits trajectory priors per behaviour → several candidates each.
* **Core Innovation:** candidates are refined with local BEV features sampled at the vehicle's footprint at each future pose, not just its centre.

🔄 **The Evolution: Regression / Fixed Anchors vs. BATPriors**
* **Old Way:** regression averages modes (half brake, half lane change); winner-takes-all needs reliable mode assignment; fixed anchors ignore the scene.
* **New Way:** each query learns only from scenes where its behaviour was demonstrated, so one-demo data still trains 9 scene-aware priors.

📈 **Key Improvements (paper)**
* 🎯 NAVSIM v1 PDMS 92.7
* 🎯 NAVSIM v2 EPDMS 89.3

🔬 **My CPU rebuild** (synthetic 3-lane world, stochastic expert, 4,000 held-out scenes, 2 seeds, toy PDMS 0-100):
* 🎯 87.6 vs 78.5 regression, 83.1 fixed anchors, 73.1 winner-takes-all
* 🛣️ 0% of plans end between lanes (regression 11.8%)
* 📉 Stable: 87.0 / 88.1 per seed vs anchors 86.0 / 80.2, WTA 85.1 / 61.0

⚠️ **Current Limitations**
* Picking is the bottleneck: the best of its 36 candidates scores 98.2, the chosen one 87.6. 15% of its behaviour probability sits on infeasible manoeuvres; 6% of plans score 0 (clip, scene 3).
* Two ingredients didn't reproduce: queries reading only the LAST layer scored 90.7 (> 87.6 multi-layer). Refinement added 0.4 over raw priors; footprint vs centre-point sampling +1.6, near seed noise.
* My first selection rule (scores within each behaviour) lost to regression. Scoring all 36 jointly fixed it. The abstract doesn't say how it picks.
* A rule-distilled scorer on top: 89.1 (fewer crashes, less progress).
* Toy world, abstract-only rebuild, no VLM: not comparable to NAVSIM.

💡 **Visualizing the Concept**
Diagram: BEV → 4-layer encoder → 9 behaviour queries reading every layer → 9 × 4 priors → footprint BEV sampling → refine + score → pick. (Diagram + results tiles attached.)
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #AutonomousVehicles #EndToEndDriving #MotionPlanning #NAVSIM #DeepLearning #TechReview
