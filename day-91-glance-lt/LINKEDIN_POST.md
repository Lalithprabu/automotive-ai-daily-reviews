🚀 **[Day 91] Deep Dive: GLANCE-LT, Will This Pedestrian Cross in 4 Seconds?**

🎬 **AI in action (watch the clip):** a synthetic street, a pedestrian in a red box, a clock counting down to the step off the kerb. Grey: a box-and-speed model. Blue: a cue-prompted vision-language model. Green: their fusion. Right: what each prompt cue "sees".

**What is it?**
arXiv 2611.37512 (Vinkestijn, You; Univ. of Amsterdam) predicts crossing 2-4 s ahead, not the 1-2 s benchmarks test. A surprised driver needs 2.5-3.4 s of warning at 30-70 km/h.

🏗️ **The Architecture Shift**
* **The Blueprint:** a frozen Qwen2.5-VL-32B reads an 8-frame contact sheet, LoRA-tuned (0.21% of weights) to answer yes/no, then fused with a geometric model: s = β·VLM + (1−β)·TrEP.
* **Core Innovation:** a prompt walking the VLM through 7 planning cues (head & gaze, waiting, movement, crossing place, light, other people, ego speed). 4 s out on PIE, motion barely differs (38% vs 30% moving to the road) but heads do (73% vs 37% turned to it).

🔄 **The Evolution: Trajectory Models vs. Planning-Aware VLM**
* **Old Way (TrEP, PVIM):** extrapolate boxes and poses. Strong at 1 s, blind to intent formed before anyone moves.
* **New Way (GLANCE-LT):** a VLM reasons over planning cues; geometry corrects it.

📈 **Key Improvements (PIE, 20-split protocol)**
* 🎯 4 s: F1 0.66 vs 0.62 (TrEP). 3 s: 0.73 vs 0.68.
* ⚡ VLM alone vs prior VLM ViCross (retrained): AUC 0.78 vs 0.58 at 4 s.
* 🔬 My synthetic rebuild (0.24M "VLM-lite", 2,000 held-out pedestrians):
* 🧠 Reading pixels beats box + speed: AUC 0.913 vs 0.820 at 4 s. Fusion adds a little (F1 0.805 → 0.822 at 3 s).
* 🧩 With 10% of the labels, the cue prompt pays: AUC 0.880 vs 0.836 without cues at 4 s, vs 0.849 for the same net from scratch. Gain largest at 4 s, ~0 at 1 s.

⚠️ **Current Limitations**
* With all labels the prompt barely matters (+0.006 AUC at 4 s, CI −0.001..+0.014) and a from-scratch net ties. Cues help when data is scarce.
* A box model trained on 2-4 s learns "walking to the road = not crossing" and collapses at 1 s (F1 0.50).
* Toy flatters vision: cues are 97-100% readable. On PIE the VLM alone trails TrEP (F1 0.55 vs 0.62 at 4 s).
* Paper: a 32B model on an H100; JAAD transfer weak (AUC 0.63).

💡 **Visualizing the Concept**
Diagram: contact sheet + 7-cue prompt → frozen VLM + LoRA → P(yes); box + speed → TrEP; both → β-fusion. Side panel: 4 s cue bars, crossers vs non-crossers.
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #ADAS #PedestrianSafety #VisionLanguageModels #AutonomousVehicles #DeepLearning #TechReview
