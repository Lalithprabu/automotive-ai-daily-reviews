🚀 **[Day 83] Deep Dive: ObsBridge, Forecasting Pedestrians from a Broken History**

🎬 **AI in action (watch the clip):** an ego camera tracks pedestrians who keep vanishing behind each other. Hollow dots are what the tracker actually saw. Green is where each person really walks over the next 4.8 s. Red: a forecaster trained on clean data. Blue: ObsBridge-style. Each draws 20 possible futures.

**What is it?**
ObsBridge (arXiv 2611.32447, Wang, Yue et al., 24 Nov) predicts pedestrian paths from ego-view video when occlusion and tracking errors corrupt the history. It conditions the forecast on both the recovered history and the raw evidence behind it.

🏗️ **The Architecture Shift**
* **The Blueprint:** a frozen estimator rebuilds each pedestrian's past from ego/agent-relative positions, image-plane location and visibility. Social attention then feeds a flow-matching generator.
* **Core Innovation:** an agent-wise curriculum swaps clean teacher histories for estimated ones during training. A residual geometry adapter then re-injects the raw detections.

🔄 **The Evolution: Impute-then-Forecast vs. ObsBridge**
* **Old Way:** fill the gaps, then run a predictor trained on perfect histories. At deployment it meets the imputer's errors for the first time.
* **New Way:** the predictor trains on what it will actually see, and keeps the raw evidence to judge how far to trust the repaired history.

📈 **Key Improvements**
* Paper (EgoTraj-TBD): minADE@20 −6.5%, minFDE@20 −8.7%.
* 🔬 My synthetic rebuild (2,000 held-out scenes, 9,856 pedestrians, 3 seeds):
* ⚡ minADE@20 1.17 → 0.88 m (−25%), minFDE@20 1.49 → 1.17 m (−22%).
* 🧩 Ablation: training on estimated histories gives −23% on its own. The adapter adds −2.3%.

⚠️ **Current Limitations**
* The curriculum did nothing in my toy: gradual vs abrupt switch, +0.1% (CI −0.2…+0.4%).
* The adapter's gain is real but small: 2.5% even for the 57% of pedestrians seen in ≤4 of 8 frames.
* A clean-history oracle reaches 0.51 m, so 0.37 m is still lost to corruption. A better estimator matters more.
* The baseline still wins on 32% of individual pedestrians, though on none of 99 whole clips.
* Invented camera and crowds, 2D, no image features. My gain is bigger than the paper's, likely as my corruption is heavier.

💡 **Visualizing the Concept**
Diagram: camera frustum with dashed occluded pedestrians → detection rows with gaps → frozen estimator → slider "clean teacher → estimated" (curriculum) → motion encoder. A red dashed bypass carries raw detections into a residual geometry adapter (+), then social attention → a flow head fanning out 20 paths.
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #TrajectoryPrediction #ADAS #PedestrianSafety #FlowMatching #AutonomousVehicles #TechReview
