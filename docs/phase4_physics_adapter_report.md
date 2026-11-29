# Phase 4.2 — Task 5: MuJoCo G1 Physics Adapter Implementation Report

**Status:** Complete & Verified  
**Working Branch:** `feature/m4-setup`  
**Classification:**
- **[IMPLEMENTED]:** Realized in executable code and validated in unit/integration tests.
- **[VERIFIED]:** Direct confirmation from source code or MuJoCo model attributes.
- **[APPROVED]:** Agreed-upon specification resolving prior interface ambiguities.
- **[REMAINING / CALIBRATION]:** Areas requiring parameter tuning or simulation domain randomization.

---

## 1. Executive Summary

We have implemented the real MuJoCo CPU physics adapter for the Unitree G1 humanoid locomotion pipeline (`MuJoCoG1PhysicsAdapter`) in `src/envs/physics_adapter.py`.

The adapter replaces synthetic transition generators with high-fidelity CPU MuJoCo simulation while preserving all existing environment, M4 policy, rollout buffer, and collector contracts.

The entire test suite—now comprising **169 tests** (13 new physics adapter tests and 156 existing tests)—passes cleanly.

---

## 2. Exact Joint-to-Action Mapping (23-DOF vs. 29-DOF)

The base model in `mujoco_menagerie/unitree_g1/scene.xml` contains 29 actuators directly mapped to 29 revolute joints.

### Controlled 23-DOF Subset
The 23 policy action dimensions correspond directly to the leg, waist, and upper arm joints:

| Policy Index | Actuator Name in `scene.xml` | Joint Limit Range (rad) | Target Control Law |
| :---: | :--- | :---: | :--- |
| **0** | `left_hip_pitch_joint` | `[-2.53, 2.88]` | $q_{\text{stand}}[0] + s \cdot a_t[0]$ |
| **1** | `left_hip_roll_joint` | `[-0.52, 2.97]` | $q_{\text{stand}}[1] + s \cdot a_t[1]$ |
| **2** | `left_hip_yaw_joint` | `[-2.76, 2.76]` | $q_{\text{stand}}[2] + s \cdot a_t[2]$ |
| **3** | `left_knee_joint` | `[-0.09, 2.88]` | $q_{\text{stand}}[3] + s \cdot a_t[3]$ |
| **4** | `left_ankle_pitch_joint` | `[-0.87, 0.52]` | $q_{\text{stand}}[4] + s \cdot a_t[4]$ |
| **5** | `left_ankle_roll_joint` | `[-0.26, 0.26]` | $q_{\text{stand}}[5] + s \cdot a_t[5]$ |
| **6** | `right_hip_pitch_joint` | `[-2.53, 2.88]` | $q_{\text{stand}}[6] + s \cdot a_t[6]$ |
| **7** | `right_hip_roll_joint` | `[-2.97, 0.52]` | $q_{\text{stand}}[7] + s \cdot a_t[7]$ |
| **8** | `right_hip_yaw_joint` | `[-2.76, 2.76]` | $q_{\text{stand}}[8] + s \cdot a_t[8]$ |
| **9** | `right_knee_joint` | `[-0.09, 2.88]` | $q_{\text{stand}}[9] + s \cdot a_t[9]$ |
| **10** | `right_ankle_pitch_joint` | `[-0.87, 0.52]` | $q_{\text{stand}}[10] + s \cdot a_t[10]$ |
| **11** | `right_ankle_roll_joint` | `[-0.26, 0.26]` | $q_{\text{stand}}[11] + s \cdot a_t[11]$ |
| **12** | `waist_yaw_joint` | `[-2.62, 2.62]` | $q_{\text{stand}}[12] + s \cdot a_t[12]$ |
| **13** | `waist_roll_joint` | `[-0.52, 0.52]` | $q_{\text{stand}}[13] + s \cdot a_t[13]$ |
| **14** | `waist_pitch_joint` | `[-0.52, 0.52]` | $q_{\text{stand}}[14] + s \cdot a_t[14]$ |
| **15** | `left_shoulder_pitch_joint` | `[-3.09, 2.67]` | $q_{\text{stand}}[15] + s \cdot a_t[15]$ |
| **16** | `left_shoulder_roll_joint` | `[-1.59, 2.25]` | $q_{\text{stand}}[16] + s \cdot a_t[16]$ |
| **17** | `left_shoulder_yaw_joint` | `[-2.62, 2.62]` | $q_{\text{stand}}[17] + s \cdot a_t[17]$ |
| **18** | `left_elbow_joint` | `[-1.05, 2.09]` | $q_{\text{stand}}[18] + s \cdot a_t[18]$ |
| **19** | `right_shoulder_pitch_joint` | `[-3.09, 2.67]` | $q_{\text{stand}}[19] + s \cdot a_t[19]$ |
| **20** | `right_shoulder_roll_joint` | `[-2.25, 1.59]` | $q_{\text{stand}}[20] + s \cdot a_t[20]$ |
| **21** | `right_shoulder_yaw_joint` | `[-2.62, 2.62]` | $q_{\text{stand}}[21] + s \cdot a_t[21]$ |
| **22** | `right_elbow_joint` | `[-1.05, 2.09]` | $q_{\text{stand}}[22] + s \cdot a_t[22]$ |

*(Where $s = \text{action\_scale} = 0.25$ rad, and $q_{\text{stand}}$ is extracted from the `stand` keyframe).*

### Excluded 6 Wrist Joints
The 6 high-frequency wrist actuators are excluded from policy control and held at nominal zero angles:
- Actuator index 19: `left_wrist_roll_joint` $\to$ target fixed at $0.0$
- Actuator index 20: `left_wrist_pitch_joint` $\to$ target fixed at $0.0$
- Actuator index 21: `left_wrist_yaw_joint` $\to$ target fixed at $0.0$
- Actuator index 26: `right_wrist_roll_joint` $\to$ target fixed at $0.0$
- Actuator index 27: `right_wrist_pitch_joint` $\to$ target fixed at $0.0$
- Actuator index 28: `right_wrist_yaw_joint` $\to$ target fixed at $0.0$

---

## 3. Approved 58-Dimensional Observation Layout

Resolving the verified 3-dimensional gap in `README.md` (which previously listed 55 dimensions), the approved 58-dimensional layout incorporates base linear velocity in the local pelvis frame:

| Observation Slice | Dimension | Coordinate Frame | Source / Sensor | Description |
| :---: | :---: | :---: | :--- | :--- |
| `obs[0:3]` | 3 | Pelvis Body Frame | Gyro sensor / $R_{\text{pelvis}}^T \omega_{\text{world}}$ | Base angular velocity ($\omega_x, \omega_y, \omega_z$) |
| `obs[3:6]` | 3 | Pelvis Body Frame | $R_{\text{pelvis}}^T [0, 0, -1]^T$ | Projected gravity unit vector |
| `obs[6:9]` | 3 | World / Yaw Heading | `UnifiedG1TerrainEnv.sample_velocity_command` | Commanded velocities ($v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}}$) |
| `obs[9:12]` | 3 | Pelvis Body Frame | $R_{\text{pelvis}}^T v_{\text{world}}$ | Base linear velocity ($v_x, v_y, v_z$) |
| `obs[12:35]` | 23 | Joint Space | $q_{\text{controlled}} - q_{\text{default\_23}}$ | Joint position tracking error |
| `obs[35:58]` | 23 | Joint Space | $\dot{q}_{\text{controlled}}$ | Joint velocities |
| **Total** | **58** | | | **Actor-ready proprioceptive state** |

---

## 4. Timestep, Actuation, and PD Control

- **[VERIFIED] Simulation Timestep:** Physics advances at $dt = 0.002\text{ s}$ ($500\text{ Hz}$).
- **[VERIFIED] Control Frequency:** Policy steps advance at $\Delta t = 0.02\text{ s}$ ($50\text{ Hz}$).
- **[IMPLEMENTED] Substepping:** Each policy step executes $N_{\text{sub}} = \frac{0.02}{0.002} = 10$ simulation substeps of `mujoco.mj_step`.
- **[VERIFIED] Native Actuator Model:** In `scene.xml`, each actuator is configured as an affine position-control motor:
  $$\tau = 500 \cdot (\text{ctrl} - q) - K_d \cdot \dot{q}$$
  with native stiffness $K_p = 500\text{ N}\cdot\text{m/rad}$ and joint-specific damping $K_d \in [4.5, 43.0]\text{ N}\cdot\text{m}\cdot\text{s/rad}$ specified in the model XML.
  Setting `data.ctrl` to the desired target position naturally implements stiff, stable PD control without custom force calculation.

---

## 5. Rewards and Termination Conditions

### Termination (`dones: (N,) bool`)
An environment terminates when either:
1. **Fall Detection:** Pelvis center-of-mass height $z_{\text{pelvis}} < 0.45\text{ m}$ (nominal height is $0.79\text{ m}$).
2. **Excessive Tilt:** Pelvis projected z-gravity $g_z < 0.50$ (tilt exceeding $60^\circ$ from vertical).

### Locomotion Reward (`rewards: (N,) float32`)
$$r = r_{\text{track\_lin}} + 0.5 \cdot r_{\text{track\_ang}} + r_{\text{alive}} + r_{\text{upright}} + r_{\text{action\_penalty}}$$
where:
- $r_{\text{track\_lin}} = \exp\left(-\frac{(v_{x,\text{local}} - v_x^{\text{cmd}})^2 + (v_{y,\text{local}} - v_y^{\text{cmd}})^2}{0.25}\right)$
- $r_{\text{track\_ang}} = \exp\left(-\frac{(\omega_{z,\text{local}} - \omega_z^{\text{cmd}})^2}{0.25}\right)$
- $r_{\text{alive}} = 0.5$ if not terminated, else $0.0$
- $r_{\text{upright}} = 0.5 \cdot \max(0, g_z)$
- $r_{\text{action\_penalty}} = -0.01 \cdot \|a_t\|_2^2$

---

## 6. Reset Lifecycle & Convention B Synchronization

The integration strictly maintains synchronization across three layers:

```text
MuJoCoG1PhysicsAdapter              UnifiedG1TerrainEnv                  RolloutCollector / Buffer
──────────────────────              ───────────────────                  ─────────────────────────
reset(env_ids)                      reset(env_ids)                       reset()
  - Set qpos = stand pose             - episode_steps = 0                  - Buffer index = 0
  - Zero qvel, ctrl = stand           - friction = nominal                 - is_initialized = True
  - mj_forward()                      - history_buffer.reset()             - Stores initial obs o_0
  - Returns raw_obs o_0 (N, 58)         - Returns (o_0, (zeros, zeros))

step(actions)                       step(actions, raw_obs, dones)        collect()
  - 10 substeps mj_step()             - episode_steps += 1                 - Stores (s_t, a_t, r_t, d_t, v_t, lp_t)
  - Checks fall/tilt (dones)          - history_buffer.step(raw_obs, act)  - Bootstraps V(s_T)
  - Auto-resets done envs             - Non-done: [o_{t+1}, a_t] at -1     - Computes GAE
  - Returns (raw_obs, r, d, info)     - Done: history cleared to zero      - Returns RolloutBatch
```

- **[VERIFIED]** Zero state leakage: A reset purges all residual velocities, control signals, and position offsets.
- **[VERIFIED]** Convention B: The rolling buffer stores transition-aligned pairs $(o_{t+1}, a_t)$ at index $-1$.
- **[VERIFIED]** Production Protection: `UnifiedG1EnvAdapter(require_physics=True)` actively rejects accidental fallback to synthetic transitions.

---

## 7. Verification Test Results (`tests/test_physics_adapter.py`)

All 13 physics adapter unit and integration tests pass:

```text
tests/test_physics_adapter.py::test_model_loading PASSED                 [  7%]
tests/test_physics_adapter.py::test_actuator_and_joint_mapping PASSED    [ 15%]
tests/test_physics_adapter.py::test_observation_shape_and_finiteness PASSED [ 23%]
tests/test_physics_adapter.py::test_action_shape_validation PASSED       [ 30%]
tests/test_physics_adapter.py::test_physics_state_changes_after_stepping PASSED [ 38%]
tests/test_physics_adapter.py::test_excluded_wrists_remain_at_nominal_zero PASSED [ 46%]
tests/test_physics_adapter.py::test_reward_and_termination_outputs PASSED [ 53%]
tests/test_physics_adapter.py::test_fall_termination_trigger PASSED      [ 61%]
tests/test_physics_adapter.py::test_initial_and_selective_reset PASSED   [ 69%]
tests/test_physics_adapter.py::test_no_state_leakage_between_episodes PASSED [ 76%]
tests/test_physics_adapter.py::test_unified_env_adapter_with_physics PASSED [ 84%]
tests/test_physics_adapter.py::test_production_mode_rejects_synthetic PASSED [ 92%]
tests/test_physics_adapter.py::test_real_physics_rollout_with_m4_policy PASSED [100%]
```

Full repository regression test result:
```text
============================= 169 passed in 34.90s =============================
```

---

## 8. Remaining Limitations & Next Steps

1. **Procedural Heightfield Contact Patching:**
   - The current adapter runs on the nominal flat scene. `src/envs/terrain_utils.py:patch_mjcf_with_terrain` exists to insert procedural heightfield assets into MuJoCo XMLs. Future tasks should connect `patch_mjcf_with_terrain` directly into the physics adapter when curriculum difficulty $d > 0$.
2. **Domain Randomization & Friction Dynamics:**
   - The custom environment supports dynamic friction switches (`self.current_friction`). Future physics integration will dynamically update `model.geom_friction` for the ground geom during runtime.
3. **PPO Training Loop (Phase 4.3):**
   - With the verified physics simulation, M4 actor-critic, rollout buffer, and collector in place, the project is ready to implement the PPO learner and training loop.
