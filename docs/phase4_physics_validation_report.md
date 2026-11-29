# Phase 4.2 — Task 6: Real Physics Validation and Standing Stability Report

**Status:** Completed & Empirically Verified  
**Simulation Backend:** MuJoCo CPU (`mujoco==3.4.0`)  
**Robot Model:** Unitree G1 Menagerie (`scene.xml`, $n_q=36, n_v=35, n_u=29$)  
**Physics Timestep:** $dt = 0.002\text{ s}$ ($500\text{ Hz}$), Policy Frequency: $50\text{ Hz}$ ($10$ substeps per step)  
**Working Branch:** `feature/m4-setup`  

---

## 1. Executive Summary

This report provides quantitative empirical validation of the `MuJoCoG1PhysicsAdapter` across five targeted experiments:
1. **Nominal Standing Stability:** The robot was simulated under zero policy action ($a = 0 \in \mathbb{R}^{23}$) for **10.0 continuous seconds** (500 policy steps). The robot remained upright and stable throughout the entire duration without falling or tilting.
2. **Action Perturbation Response:** Bounded harmonic action perturbations ($\pm 0.05$ rad) induced smooth, bounded kinematics without NaNs, Infs, or joint/actuator limit violations.
3. **Observation Ground-Truth Verification:** All 58 dimensions of the observation vector were verified against the underlying MuJoCo simulation state, showing numerical deviations $\le 1.07 \times 10^{-8}$ (floating point precision).
4. **Action-to-Joint Isolation Table:** All 23 action dimensions were tested in isolation; each uniquely actuates its designated joint with correct sign and amplitude, with **zero cross-talk** and with all 6 wrist actuators strictly locked at $0.0$.
5. **Reset Lifecycle & Multi-Rollout Buffer Synchronization:** Three consecutive rollouts using `M4PolicyAdapter` and `RolloutCollector` collected valid transitions with zero state leakage and strict adherence to Convention B.

---

## 2. Experiment 1: Nominal Standing Test (Zero Action)

### Objective
Determine whether the robot in nominal standing pose ($q_{\text{stand}}$ from `scene.xml`) with zero action offsets ($a_t = 0 \in \mathbb{R}^{23}$) remains physically stable over 10.0 seconds of simulated time.

### Quantitative Results

| Metric | Measured Value | Target / Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Duration Simulated** | **$9.98\text{ s}$** ($500$ steps) | $10.0\text{ s}$ | **PASSED** |
| **Termination Triggered** | **None (`done = False`)** | `False` | **PASSED** |
| **Initial Pelvis Height $z_0$** | **$0.790\text{ m}$** | $0.790\text{ m}$ | **NOMINAL** |
| **Final Pelvis Height $z_{\text{final}}$** | **$0.792\text{ m}$** | $> 0.45\text{ m}$ | **STABLE** |
| **Height Range $[z_{\min}, z_{\max}]$** | $[0.7900, 0.7916]\text{ m}$ | $\Delta z < 0.01\text{ m}$ | **STABLE** |
| **Maximum Roll Deviation** | $1.41 \times 10^{-6}\text{ rad}$ ($< 0.001^\circ$) | $< 45^\circ$ | **UPRIGHT** |
| **Maximum Pitch Deviation** | $1.25 \times 10^{-3}\text{ rad}$ ($0.07^\circ$) | $< 45^\circ$ | **UPRIGHT** |
| **Maximum Joint Position Error** | $2.77 \times 10^{-3}\text{ rad}$ ($0.16^\circ$) | $< 0.1\text{ rad}$ | **STIFF** |
| **Mean Active Contacts** | **$8.0\text{ contact points}$** | $\ge 4.0$ (both feet) | **GROUNDED** |
| **Mean Step Reward** | **$2.500$** | $> 0.0$ | **MAXIMUM** |

### Temporal Progression Sample

| Time $t$ (s) | Pelvis Height $z$ (m) | Roll (rad) | Pitch (rad) | $\|v_{\text{lin}}\|$ (m/s) | $\|\omega_{\text{ang}}\|$ (rad/s) | Active Contacts | Step Reward |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.00** | 0.7900 | $0.0$ | $0.0$ | 0.0327 | 0.0030 | 8 | 2.49999 |
| **1.10** | 0.7916 | $-1.40 \times 10^{-6}$ | $-1.12 \times 10^{-3}$ | 0.0005 | 0.0008 | 8 | 2.50000 |
| **2.20** | 0.7916 | $-1.40 \times 10^{-6}$ | $-1.08 \times 10^{-3}$ | 0.0001 | 0.0001 | 8 | 2.50000 |
| **4.42** | 0.7916 | $-1.40 \times 10^{-6}$ | $-1.04 \times 10^{-3}$ | $7.49 \times 10^{-6}$ | $1.37 \times 10^{-5}$ | 8 | 2.50000 |
| **6.64** | 0.7916 | $-1.40 \times 10^{-6}$ | $-1.04 \times 10^{-3}$ | $5.02 \times 10^{-7}$ | $7.81 \times 10^{-7}$ | 8 | 2.50000 |
| **9.98** | 0.7916 | $-1.40 \times 10^{-6}$ | $-1.04 \times 10^{-3}$ | $5.07 \times 10^{-8}$ | $7.09 \times 10^{-8}$ | 8 | 2.50000 |

### Physical Stability Analysis
- At $t = 0$, the robot settles into contact equilibrium within $\approx 50\text{ ms}$, shifting vertically by less than $1.6\text{ mm}$ ($0.790\text{ m} \to 0.7916\text{ m}$).
- The affine motor actuators in `scene.xml` have native stiffness $K_p = 500\text{ N}\cdot\text{m/rad}$ and damping $K_d \in [4.5, 43.0]\text{ N}\cdot\text{m}\cdot\text{s/rad}$. This provides robust passive standing stiffness.
- Pitch settles at a negligible offset of $-0.00104\text{ rad}$ ($-0.06^\circ$), which represents the natural balance point of the torso/pelvis mass distribution over the foot support polygons.
- Velocities damp exponentially: by $t = 6.6\text{ s}$, base linear velocity is below $1\ \mu\text{m/s}$.
- Both feet remain firmly flat on the ground with all 8 contact points active.

---

## 3. Experiment 2: Small Action Perturbation Response

### Objective
Apply bounded dynamic joint perturbations around zero to evaluate physical continuity, joint limits compliance, actuator saturation, and absence of numerical instabilities.

### Configuration
- Waveform: $a_i(t) = A \cdot \sin(2\pi f t + \phi_i)$
- Amplitude: $A = 0.05$ (corresponding to joint target angle perturbation $s \cdot A = 0.25 \times 0.05 = 0.0125\text{ rad} \approx 0.72^\circ$)
- Frequency: $f = 1.0\text{ Hz}$, phased across all 23 joints
- Duration: $5.0\text{ s}$ (250 policy steps)

### Measured Results
- **NaNs / Infs Detected:** **None (`False`)**
- **Joint Limit Violations:** **None (`False`)** (maximum joint error observed was $0.028\text{ rad}$, well within all limits)
- **Control Saturation:** **None (`False`)** (actuator target angles stayed within physical ctrlrange)
- **Maximum Joint Velocity:** $0.338\text{ rad/s}$ (smooth, bounded velocities)
- **Dynamics Behavior:** The robot exhibited smooth, compliant swaying motion while maintaining ground contact.

---

## 4. Experiment 3: Observation Mapping & Ground-Truth Verification

### Objective
Verify that all 58 dimensions of the assembled observation vector $o_t$ agree with the underlying MuJoCo simulation state.

### Segment Verification Table

| Slice | Features | Coordinate Frame | Underlying MuJoCo Expression | Max Absolute Deviation |
| :---: | :--- | :--- | :--- | :---: |
| `0:3` | Base Angular Velocity | Pelvis Local Frame | $R_{\text{pelvis}}^T \cdot \omega_{\text{world}}$ (`d.qvel[3:6]`) | **$1.07 \times 10^{-8}$** |
| `3:6` | Projected Gravity | Pelvis Local Frame | $R_{\text{pelvis}}^T \cdot [0, 0, -1]^T$ | **$9.53 \times 10^{-9}$** |
| `6:9` | Velocity Commands | User / Task Frame | `adapter.commands[env_idx]` | **$0.00 \times 10^{0}$** (exact) |
| `9:12` | Base Linear Velocity | Pelvis Local Frame | $R_{\text{pelvis}}^T \cdot v_{\text{world}}$ (`d.qvel[0:3]`) | **$7.46 \times 10^{-10}$** |
| `12:35` | Joint Position Errors | Joint Space (23-DOF) | $q_{\text{controlled}} - q_{\text{default\_23}}$ | **$1.84 \times 10^{-10}$** |
| `35:58` | Joint Velocities | Joint Space (23-DOF) | $\dot{q}_{\text{controlled}}$ | **$1.12 \times 10^{-8}$** |

**Conclusion:** All 58 observation dimensions strictly match ground-truth physics state within standard floating-point precision ($< 1.1 \times 10^{-8}$).

---

## 5. Experiment 4: Action Mapping Validation Table

### Objective
Apply an isolated perturbation of $+0.4$ exclusively to action dimension $i$ ($i \in [0, 22]$), verify that only actuator $i$ responds with the exact expected target offset ($\Delta \text{ctrl} = 0.25 \times 0.4 = +0.100\text{ rad}$), verify zero cross-talk on the remaining 22 controlled joints, and verify that all 6 wrist actuators remain strictly locked at $0.0$.

### Validation Table (All 23 Action Dimensions)

| Policy Index | Actuator Name | Global Index in `scene.xml` | Expected $\Delta \text{ctrl}$ | Measured $\Delta \text{ctrl}$ | Isolated? | Wrists Zero? | Sign Correct? |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `left_hip_pitch_joint` | 0 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **1** | `left_hip_roll_joint` | 1 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **2** | `left_hip_yaw_joint` | 2 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **3** | `left_knee_joint` | 3 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **4** | `left_ankle_pitch_joint` | 4 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **5** | `left_ankle_roll_joint` | 5 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **6** | `right_hip_pitch_joint` | 6 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **7** | `right_hip_roll_joint` | 7 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **8** | `right_hip_yaw_joint` | 8 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **9** | `right_knee_joint` | 9 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **10** | `right_ankle_pitch_joint` | 10 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **11** | `right_ankle_roll_joint` | 11 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **12** | `waist_yaw_joint` | 12 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **13** | `waist_roll_joint` | 13 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **14** | `waist_pitch_joint` | 14 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **15** | `left_shoulder_pitch_joint` | 15 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **16** | `left_shoulder_roll_joint` | 16 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **17** | `left_shoulder_yaw_joint` | 17 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **18** | `left_elbow_joint` | 18 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **19** | `right_shoulder_pitch_joint` | 22 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **20** | `right_shoulder_roll_joint` | 23 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **21** | `right_shoulder_yaw_joint` | 24 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |
| **22** | `right_elbow_joint` | 25 | $+0.100\text{ rad}$ | $+0.1000$ | **Yes** | **Yes (0.0)** | **Yes (+)** |

---

## 6. Experiment 5: Reset Lifecycle & RolloutBuffer Synchronization

### Objective
Execute three consecutive full trajectory rollouts (each collecting 10 steps across 3 parallel environments) using the real physics simulation, `RolloutCollector`, `RolloutBuffer`, and `M4PolicyAdapter`.

### Measured Rollout Metrics

| Rollout Iteration | Steps $\times$ Envs | Mean Step Reward | Terminations (`dones`) | Mean Advantage | Numerical Finiteness |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Rollout 0** | $10 \times 3 = 30$ transitions | $1.077$ | 0 | $0.000$ (bootstrap horizon) | **100% Finite** |
| **Rollout 1** | $10 \times 3 = 30$ transitions | $0.986$ | 0 | $0.000$ (bootstrap horizon) | **100% Finite** |
| **Rollout 2** | $10 \times 3 = 30$ transitions | $0.777$ | 0 | $0.000$ (bootstrap horizon) | **100% Finite** |

### State Leakage & Selective Reset Verification
1. **Velocity Purging:** After actively perturbing an environment ($q_{\text{vel}} \to 2.0\text{ rad/s}$ and joint offsets $\Delta q \to 0.3\text{ rad}$), a selective reset restored $q_{\text{vel}} \equiv 0.0$ and nominal standing joint angles with zero residual velocity.
2. **Cross-Environment Independence:** Selective reset of environment index 1 left environment index 0 completely unchanged (bit-for-bit identical $q_{\text{pos}}$).
3. **Convention B History Alignment:** At every step $t$, the rolling history buffer preserved:
   $$\text{obs\_history}[:, -1, :] = o_t, \quad \text{act\_history}[:, -1, :] = a_{t-1}$$
   strictly adhering to transition-aligned Convention B.

---

## 7. Conclusions & Readiness for Phase 4.3 (PPO Training)

1. **Standing Stability:** The Unitree G1 robot achieves natural, robust standing equilibrium in `MuJoCoG1PhysicsAdapter` without requiring artificial PD tuning.
2. **Interface Integrity:** The 23-DOF action mapping and 58-dimensional observation vector operate with zero cross-talk, exact kinematic correspondence, and complete numerical finiteness.
3. **Pipeline Readiness:** The physics simulation layer is fully integrated with `RolloutCollector`, `RolloutBuffer`, and `M4PolicyAdapter`. All components are verified and ready for Phase 4.3 (PPO training loop and Optax optimization).
