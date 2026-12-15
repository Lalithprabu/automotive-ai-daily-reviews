🚀 **[Day 97] Deep Dive: Scene-Level Conformal Guarantees for BEV Detection**

🎬 **AI in action (watch the clip):** one drive, clear → rain → fog. Every detected car gets a "guaranteed" box. Left: object-level conformal boxes, red when the true box sticks out. Right: scene-level boxes. Watch the left panel fail whole frames at once when the weather turns.

**What is it?**
arXiv 2612.12332 (Saleem, Hyeon, 9 Dec) grows each predicted BEV box so the true box fits inside, with a guarantee per scene: in a new scene, a set fraction of objects is covered. Planners get boxes they can trust in the bad scenes too.

🏗️ **The Architecture Shift**
* **The Blueprint:** any detector → a score per object (how far the true box sticks out) → calibration over whole scenes → expanded boxes. Post hoc, no retraining.
* **Core Innovation:** separate longitudinal and lateral margins per object, so a truck grows along its length, not into the next lane.

🔄 **The Evolution: Object-Level CP vs. Scene-Level CP**
* **Old Way:** standard conformal prediction covers 90% of objects on average. Weather and sensor state hit every object in a scene at once, so misses cluster in hard scenes.
* **New Way:** calibrate the score of each scene's 90th-percentile object. Then ≥90% of a new scene's objects are covered, in ≥90% of scenes.

📈 **Key Improvements (paper)**
* 🎯 +15.6 to +34.8 pts of scenes meeting the target vs object-level and hierarchical CP (4 detectors, nuScenes + Waymo)
* 📦 Median box area −18.8% to −44% vs unscaled calibration

🔬 **My CPU rebuild** (synthetic LiDAR, PointNet refiner, 2,000 test scenes, 3 seeds):
* Scenes with ≥90% covered: 59.4% (object CP) / 60.6% (hierarchical) → 90.8%
* Median area ×5.43 unscaled → ×3.20 per-axis (−41%); cars ×5.42 → ×2.65
* Clip: 99/105 frames meet the target vs 62/105

⚠️ **Current Limitations**
* The guarantee costs area: 97.7% of objects covered instead of 90%, boxes ~33% larger than object-level CP.
* It holds on average over scenes, not per weather: fog scenes reach 83%, not 90%.
* Raising the object-level quantile on the calibration set gave the same boxes. The gain is a stated rule and guarantee, not tighter boxes.
* Most of the area saving comes from adaptive scales. Splitting them per axis adds −13%.
* Needs calibration scenes that look like deployment; under shift the guarantee is void.

💡 **Visualizing the Concept**
Diagram: detector → per-object score → two calibrators (object pool vs one score per scene) → expanded boxes. Inset: a truck with a long thin margin vs a big square one.
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #ADAS #ObjectDetection #UncertaintyQuantification #AutonomousVehicles #MachineLearning #TechReview
