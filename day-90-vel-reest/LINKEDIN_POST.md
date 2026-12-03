🚀 **[Day 90] Deep Dive: Velocity Re-estimation, the Hidden Tax on Motion Forecasting**

🎬 **AI in action (watch the clip):** a held-out agent at an intersection. Green: clean history and true future. White: tracker boxes. Orange: velocity re-derived from them. Red: forecaster trained on clean logs. Blue: same network trained half on corrupted histories.

**What is it?**
arXiv 2612.02303 (Feng, Wang, Chen, Cai; WACV 2027 Workshops) asks why benchmark-leading forecasters degrade on a car. Answer: online trackers re-derive velocity from noisy positions, amplifying small box errors into large input errors.

🏗️ **The Architecture Shift**
* **The Blueprint:** Motion Transformer (MTR) on Waymo Open Motion plus a structured tracking-noise model: AR(1) position jitter growing with range, heading/size error, dropout, truncation, ID swaps.
* **Core Innovation:** paired interventions that split position error from velocity re-estimation, plus closed-form error propagation. 0.15 m of jitter → ~0.95 m/s velocity error → ~7.6 m after 8 s of constant-velocity extrapolation.

🔄 **The Evolution: Clean-Log Training vs. Noise-Aware Training**
* **Old Way:** train and test on offline-refined histories with smooth velocities. On the car, the channel the model trusts most becomes noise.
* **New Way:** train on a 50/50 mix of clean and corrupted histories. Same architecture.

📈 **Key Improvements**
* Paper (λ 0.5): velocity re-estimated, positions clean: −28.1% mAP. Positions jittered, velocity clean: only −4.0%.
* 🎯 Mixed training, default severity: mAP 0.087 → 0.163. Clean input stays 0.277.
* 🔬 My synthetic rebuild (MTR-lite, 9.6k held-out agents, 3 seeds):
* ⚡ Clean-trained, λ 0.5: offset only −7.6%, velocity only −96.8%. Same story, far stronger.
* 🧩 Mixed training at λ 1: minADE 9.4 → 3.5 m, mAP 0.006 → 0.092.

⚠️ **Current Limitations**
* My toy exaggerates it. Synthetic velocities and accelerations are exact, so the clean model leans on them: at λ 0.25 (~0.13 m/s velocity error) it already loses 94% mAP. Real logs are noisier.
* The mix costs clean accuracy here: mAP 0.51 → 0.42 (CI −0.094..−0.081). The paper reports no cost.
* Smoothing isn't a free fix: a Kalman velocity helps the clean model but HURTS the mix-trained one (jitter at λ 1: mAP 0.117 → 0.087). The paper's Kalman control agrees.
* In my toy, acceleration (diff of velocity, ~14 m/s² noise) does the damage; in the paper, velocity does.

💡 **Visualizing the Concept**
Diagram: tracked boxes (AR(1) jitter) → finite difference (×6.3/s) → velocity → again → acceleration → MTR encoder → 6 trajectories. Side panel: "offset only" vs "velocity only" bars and the 50/50 training loop.
*Simulation and PyTorch code in my GitHub repo below!*

🔗 Complete Code & Architecture Breakdown here: [INSERT GITHUB LINK]

#AutomotiveAI #MotionForecasting #AutonomousVehicles #ADAS #Robustness #DeepLearning #TechReview
