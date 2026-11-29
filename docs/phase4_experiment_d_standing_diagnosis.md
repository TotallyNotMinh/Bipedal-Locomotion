# Experiment D Locomotion Diagnosis: Root Cause Analysis of Stationary Behavior

**Date:** 2026-11-24  
**Subject:** Unitree G1 Humanoid PPO Policy under MJX Acceleration  
**Checkpoint Analyzed:** `results/experiments/experiment_d_gpu/checkpoints/checkpoint_best.pkl`  
**Evaluation Scope:** 5.0 seconds (250 steps @ 50 Hz), deterministic evaluation, flat terrain.

---

## 1. Executive Summary

In Experiment D, the policy achieved a 0.0% fall rate and completed all 5 deterministic evaluation episodes up to the 5.0-second horizon (250 steps). However, inspection of the physical simulation data and rendered demonstration video reveals that the robot **failed to perform bipedal walking**. 

Instead of an alternating walking gait, the robot engaged in a stationary "swaying / leaning" behavior:
- Both feet remained pinned to the ground in continuous double support for $> 80\%$ of the episode.
- The forward pelvis displacement over 5.0 seconds was only **0.2321 m** (effective forward velocity of **0.0464 m/s** vs commanded **0.2500 m/s**).
- Zero gait cycles and zero alternating steps were completed.
- Joint trajectories for hip pitch, knees, and ankles showed minimal dynamic amplitude ($\sigma_{\text{hip}} < 0.012$ rad, $< 0.7^\circ$).

---

## 2. Quantitative Diagnostic Telemetry

A step-by-step extraction of kinematic and contact data over 250 evaluation steps ($dt = 0.02$s) yields:

| Metric | Measured Value | Expected for True Walking | Status |
| :--- | :--- | :--- | :--- |
| **Total Episode Duration** | 5.00 s (250 steps) | $\ge 5.00$ s | **Passed** |
| **Total Forward Displacement** | 0.2321 m | $\ge 1.00$ m (@ 0.25 m/s) | **Failed** |
| **Mean Forward Velocity ($v_x$)** | 0.0464 m/s | $0.20 - 0.30$ m/s | **Failed** |
| **Left Foot $z$ Range** | $[0.0344, 0.0435]$ m ($t \le 4.0$s) | $[0.035, 0.100]$ m | **Failed** (No swing) |
| **Right Foot $z$ Range** | $[0.0340, 0.0381]$ m ($t \le 4.0$s) | $[0.035, 0.100]$ m | **Failed** (No swing) |
| **Left Hip Pitch Range** | $[-0.1330, -0.0902]$ rad | $[-0.40, +0.30]$ rad | **Failed** (Locked stance) |
| **Right Hip Pitch Range** | $[-0.1045, -0.0440]$ rad | $[-0.40, +0.30]$ rad | **Failed** (Locked stance) |
| **Left Knee Angle Range** | $[0.2576, 0.3606]$ rad | $[0.20, 0.80]$ rad | **Failed** (Locked flex) |
| **Right Knee Angle Range** | $[0.2629, 0.3918]$ rad | $[0.20, 0.80]$ rad | **Failed** (Locked flex) |
| **Completed Gait Cycles** | **0** | $\ge 5$ cycles | **Failed** |

---

## 3. Root Cause Analysis

### 3.1 Stationary Reward Maximization (Reward Exploitation)
The Experiment D reward function is:
$$r_t = \left( r_{\text{track\_lin}} + r_{\text{track\_ang}} \right) u_t + r_{\text{alive}} + r_{\text{action}} + r_{\text{roll\_pen}} + r_{\text{lat\_pen}} + r_{\text{clearance}} + r_{\text{height}}$$

When the robot stands virtually stationary with both feet on the ground:
1. **Linear velocity tracking:**
   $$r_{\text{track\_lin}} = \exp\left(-\frac{(v_x - v_{\text{cmd}})^2 + v_y^2}{0.10}\right) = \exp\left(-\frac{(0.046 - 0.25)^2}{0.10}\right) = \exp(-0.416) \approx 0.66$$
2. **Angular velocity tracking:** $r_{\text{track\_ang}} = 0.5 \times \exp(0) = 0.50$
3. **Upright gate:** Torso is upright $\implies u_t = 1.0$.
4. **Alive bonus:** $r_{\text{alive}} = 0.10$.
5. **Pelvis height reward:** $r_{\text{height}} \approx 0.20$.
6. **Differential foot clearance:** $r_{\text{clearance}} = 0.15 \times \min\left(\frac{|z_L - z_R|}{0.05}, 1.0\right)$.  
   By slightly tilting the pelvis or bending one knee by $0.04$ rad, the robot maintained $|z_L - z_R| \approx 0.04$ m continuously without ever lifting a foot off the ground, collecting $\sim 0.12$ per step!
7. **Action penalty:** Minimizing action norm $r_{\text{action}} = -0.001 \sum a_i^2$ strongly rewards maintaining the default nominal standing pose.

**Total step reward while standing still:**  
$$0.66 + 0.50 + 0.10 + 0.20 + 0.12 \approx 1.58 \text{ per step}$$  
Over 250 steps, standing still yields a guaranteed cumulative return of **$\approx 395$** with zero risk of falling!

### 3.2 The Asymmetric Risk of Stepping vs. Standing Still
In reinforcement learning with early episode termination upon falling ($z_{\text{pelvis}} < 0.60$ m or $R_{22} < 0.65$):
- Lifting a foot to step induces dynamic instability and single-support balance challenges. If the policy loses balance and falls at step 30, it receives total reward $\approx 30 \times 1.5 \approx 45$.
- Staying in double support guarantees surviving all 250 steps, securing $\approx 250 \times 1.58 \approx 395$.
- The gradient landscape created by the alive bonus and soft velocity tracking heavily penalizes exploration of dynamic single-support stepping.

### 3.3 Flaws in the Experiment D Clearance Shaping
The clearance term was formulated as:
$$r_{\text{clearance}} = 0.15 \cdot \text{clip}\left(\frac{|z_{\text{left}} - z_{\text{right}}|}{0.05}, 0, 1\right)$$
- This term does NOT require alternating steps: the left foot can remain higher than the right foot indefinitely.
- It does NOT require the swing foot to leave the ground: tilting the pelvis or ankle roll creates a differential height while both feet maintain contact.
- It contains NO phase clock or timing mechanism to enforce periodic transitions between left-support and right-support phases.

---

## 4. Required Structural Changes for Experiment E

1. **Periodic Gait Clock:** Introduce a canonical 2D gait clock $[\sin(2\pi \phi), \cos(2\pi \phi)]$ where phase $\phi(t) \in [0, 1)$ advances with frequency $f = 1.25$ Hz ($T = 0.8$s, 40 steps/cycle @ 50 Hz).
2. **Phase-Conditioned Observation Space:** Augment observation vector from 58 to 60 dimensions ($58 + 2$) so the policy observes the exact phase of the gait cycle.
3. **Explicit Stance/Swing Contact Schedule Reward:**
   - In phase $\phi \in [0, 0.5)$ (Left Stance, Right Swing):
     - Right foot is required to be airborne ($z_R \ge h_{\text{target}}$) and moving forward ($v_{x, R} > 0$).
     - Left foot is required to be in stance ($v_{xy, L} \approx 0$).
   - In phase $\phi \in [0.5, 1.0)$ (Right Stance, Left Swing):
     - Left foot is required to be airborne ($z_L \ge h_{\text{target}}$) and moving forward ($v_{x, L} > 0$).
     - Right foot is required to be in stance ($v_{xy, R} \approx 0$).
4. **Penalize Continuous Double Support:** Penalize states where both feet are grounded during the mid-swing phases ($0.10 \le \phi \le 0.40$ and $0.60 \le \phi \le 0.90$).
5. **Penalize Foot Slipping:** Penalize horizontal velocity of the designated stance foot to enforce clean ground grip and weight transfer.
6. **Strict Velocity Tracking:** Sharpen velocity tracking so $v_x \approx 0.05$ m/s receives negligible reward compared to target $v_x \approx 0.25$ m/s.
