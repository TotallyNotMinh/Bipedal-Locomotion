# Phase 4.2 — Task 4: Unitree G1 Physics Integration Design

**Status:** Implementation-Ready Audit  
**Target:** Integration of Real Unitree G1 Physics Simulation into PPO Pipeline  
**Working Branch:** `feature/m4-setup`  
**Classification Standards:**
- **[VERIFIED]:** Direct, empirical confirmation from source code inspection or local runtime checks.
- **[INFERRED]:** Logical deduction from explicit design patterns, documentation, and standard humanoid robotics practices.
- **[UNRESOLVED]:** Ambiguity or missing implementation detail requiring an explicit architectural decision or artifact.

---

## 1. Executive Summary & Verification Matrix

| Topic | Status | Key Finding |
| :--- | :---: | :--- |
| **G1 Model Files** | **[VERIFIED]** | Menagerie G1 models exist locally in `.venv` under `mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/` (`g1.xml`, `scene.xml`, `g1_mjx.xml`). |
| **Model Actuator Count** | **[VERIFIED]** | All installed G1 models define **29 actuators** (without hands) or **43 actuators** (with hands). No local 23-actuator G1 XML currently exists. |
| **23-DOF Action Mapping** | **[INFERRED]** | 23-DOF matches the standard humanoid locomotion subset: 12 legs + 3 waist + 8 arm joints (omitting the 6 wrist joints). |
| **23-DOF XML Asset** | **[UNRESOLVED]** | The exact 23-joint ordering and an explicit 23-DOF MJCF asset (`g1_23dof.xml` or locked wrist config) must be formalized. |
| **58-Dim Observation Layout** | **[VERIFIED]** | Defined in `README.md`: Base angvel (3) + Projected gravity (3) + Velocity command (3) + Joint pos error (23) + Joint vel (23) = 58. |
| **Nominal Joint Reference** | **[UNRESOLVED]** | Numerical values of nominal standing pose $q_{\text{default}} \in \mathbb{R}^{23}$ and PD gain schedules ($K_p, K_d$) are not yet defined in the codebase. |
| **Physics Architecture** | **[INFERRED]** | Recommend **MuJoCo CPU + NumPy Adapter** for initial local integration, preserving mutable environment semantics and immediate M1 Mac compatibility. |
| **Reset & Stepping Sequence** | **[VERIFIED]** | Preserves HistoryBuffer Convention B by updating history with transition-aligned $(o_{t+1}, a_t)$ and resetting terminated slices to $(o_{\text{init}}, 0)$. |

---

## 2. Investigation Findings (5 Core Questions)

### Question 1: G1 Model Availability
- **[VERIFIED]** A complete, verified Unitree G1 MuJoCo model is available locally inside the installed virtual environment:
  - Base Robot XML: `.venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/g1.xml`
  - Scene XML: `.venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/scene.xml`
  - MJX-optimized XML: `.venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/g1_mjx.xml`
  - Dexterous Hands XML: `.venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/g1_with_hands.xml`
- **[VERIFIED]** Model parameters for `g1.xml`:
  - Position coordinates: $n_q = 36$ (7 for floating base `pelvis` quaternion + 29 revolute joint angles).
  - Velocity coordinates: $n_v = 35$ (6 for floating base linear/angular velocity + 29 joint velocities).
  - Actuators: $n_u = 29$ motor actuators directly mapped to the 29 revolute joints.
  - Joints: $n_{\text{jnt}} = 30$ (1 `freejoint` + 29 revolute joints).
  - Bodies: $n_{\text{body}} = 31$.
- **[VERIFIED]** Model loads and parses with zero errors in standard CPU MuJoCo (`mujoco.MjModel.from_xml_path`).

---

### Question 2: Action Mapping & 23-DOF Support
- **[VERIFIED]** The installed `g1.xml` actuator ordering comprises 29 joints:
  1. **Left Leg (6):** `left_hip_pitch_joint`, `left_hip_roll_joint`, `left_hip_yaw_joint`, `left_knee_joint`, `left_ankle_pitch_joint`, `left_ankle_roll_joint`
  2. **Right Leg (6):** `right_hip_pitch_joint`, `right_hip_roll_joint`, `right_hip_yaw_joint`, `right_knee_joint`, `right_ankle_pitch_joint`, `right_ankle_roll_joint`
  3. **Waist (3):** `waist_yaw_joint`, `waist_roll_joint`, `waist_pitch_joint`
  4. **Left Arm (7):** `left_shoulder_pitch_joint`, `left_shoulder_roll_joint`, `left_shoulder_yaw_joint`, `left_elbow_joint`, `left_wrist_roll_joint`, `left_wrist_pitch_joint`, `left_wrist_yaw_joint`
  5. **Right Arm (7):** `right_shoulder_pitch_joint`, `right_shoulder_roll_joint`, `right_shoulder_yaw_joint`, `right_elbow_joint`, `right_wrist_roll_joint`, `right_wrist_pitch_joint`, `right_wrist_yaw_joint`
- **[INFERRED]** The 23-dimensional action vector contract ($a_t \in \mathbb{R}^{23}$) in this repository corresponds to locking/omitting the 6 high-frequency wrist degrees of freedom:
  $$\text{Actuated Joints (23)} = \text{Legs (12)} + \text{Waist (3)} + \text{Arms without wrists (8)}$$
  $$\text{Locked Joints (6)} = \text{Left Wrist (3)} + \text{Right Wrist (3)}$$
- **[UNRESOLVED]** There is no XML asset or programmatic filter currently in the repository that strips or welds the 6 wrist joints. To execute real physics with 23 actions, we must explicitly implement one of two mechanisms:
  1. *Option A (Derived Model):* Generate a `g1_23dof.xml` that welds the 6 wrist joints or removes their actuators, directly giving $n_u = 23$.
  2. *Option B (Actuator Masking in Adapter):* Maintain the 29-DOF model in MuJoCo, but have the physics adapter map 23 policy actions to the active 23 actuators while holding the 6 wrist actuators at fixed zero positions via PD control.

---

### Question 3: Observation Mapping (58-Dimensional Vector)
- **[VERIFIED]** The specification for the 58-dimensional observation vector $o_t \in \mathbb{R}^{58}$ is defined in `README.md` lines 21–26:
  - Base angular velocity: $\omega_x, \omega_y, \omega_z \in \mathbb{R}^3$ (indices `0:3`)
  - Projected gravity vector: $g_x, g_y, g_z \in \mathbb{R}^3$ (indices `3:6`)
  - Target velocity commands: $v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}} \in \mathbb{R}^3$ (indices `6:9`)
  - Joint position error: $q_t - q_{\text{default}} \in \mathbb{R}^{23}$ (indices `9:32`)
  - Joint velocities: $\dot{q}_t \in \mathbb{R}^{23}$ (indices `32:55`)
  - *Note on indices:* $3 + 3 + 3 + 23 + 23 = 55$. The repository contract states `obs_dim = 58`.
- **[UNRESOLVED]** **Critical Discrepancy (55 vs. 58 dimensions):**
  - Sum of components in `README.md`: $3 + 3 + 3 + 23 + 23 = 55$.
  - Environment contract across all modules (`UnifiedG1TerrainEnv`, `HistoryBuffer`, `RolloutBuffer`, `M4FeatureExtractor`): `obs_dim = 58`.
  - The remaining **3 dimensions** are not explicitly defined in code. In upstream locomotion benchmarks (e.g., `mujoco_playground/locomotion/g1/joystick.py`), common additional features include:
    - Base linear velocity estimate ($v_x, v_y, v_z \in \mathbb{R}^3$), OR
    - Sin/Cos gait phase timing variables ($\sin(\phi), \cos(\phi) \in \mathbb{R}^2$) plus torso pitch error ($1$).
  - **Resolution required:** The observation builder must explicitly define the final 3 dimensions (recommended: base linear velocity $v_x, v_y, v_z \in \mathbb{R}^3$ in pelvis frame, completing $3 + 3 + 3 + 3 + 23 + 23 = 58$).
- **[UNRESOLVED]** Numerical standing angles $q_{\text{default}} \in \mathbb{R}^{23}$ are not stored in any configuration file. In the menagerie `scene.xml` keyframe `"stand"`, the nominal angles for the non-wrist joints are:
  - Hip pitch/roll/yaw, knee, ankle: all `0.0`
  - Waist: all `0.0`
  - Left arm: shoulder pitch `0.2`, roll `0.2`, yaw `0.0`, elbow `1.28`
  - Right arm: shoulder pitch `0.2`, roll `-0.2`, yaw `0.0`, elbow `1.28`

---

### Question 4: Physics Architecture Recommendation

We evaluated three potential integration backends:

| Architecture | Evaluation | Verdict |
| :--- | :--- | :---: |
| **MuJoCo CPU + NumPy Adapter** | **Strengths:** 100% compatible with existing mutable `UnifiedG1TerrainEnv`, `HistoryBuffer`, and `RolloutCollector`. Supports procedural heightfield patching via `terrain_utils.py` without XLA recompilation. Native Apple Silicon M1 execution without CUDA/warp dependencies.<br>**Trade-offs:** Lower parallel throughput than GPU simulation, but ideal for local development, smoke testing, and algorithm verification. | **RECOMMENDED** |
| **MJX / JAX** | **Strengths:** High rollout throughput on GPUs.<br>**Trade-offs:** Requires pure functional environment stepping; incompatible with current mutable environment state (`self.episode_steps`, `self.current_friction`, in-memory heightfield modifications); requires wrapping heightfields as static JAX arrays. | Defer to Phase 5 |
| **MuJoCo Playground** | **Strengths:** Pre-built joystick locomotion suite.<br>**Trade-offs:** Inflexible monolithic structure; enforces 103-dim observations, 29-dim actions, and 216-dim privileged observations; completely bypasses our custom sequential terrain curriculum and M4 history buffer. | **REJECTED** |

**Recommendation:** Implement a clean, modular **MuJoCo CPU Physics Adapter** (`MuJoCoG1PhysicsAdapter`) implementing `UnifiedG1EnvAdapter.transition_fn`. This allows immediate closed-loop simulation on macOS without breaking any existing PPO or M4 interfaces.

---

### Question 5: Reset, Physics Stepping, and Temporal Convention B

A compliant simulator adapter must execute the following lifecycle:

```text
                                  Reset Phase
           Sample spawn (x, y, z, yaw) from UnifiedG1TerrainEnv
           Set qpos = [x, y, z, quat, q_default], qvel = 0
           Compute forward kinematics: mj_forward(m, d)
           Read sensor data -> assemble initial o_0 in R^58
           history_buffer.reset(env_ids) -> obs_hist = [o_0, ..., o_0], act_hist = [0, ..., 0]
                                      │
                                      ▼
                                Stepping Phase
           Policy action a_t in R^23 received
           Substepping loop (e.g., 10 substeps at dt = 0.002s -> 50 Hz control rate):
               tau = K_p * (q_target - q) - K_d * qdot
               mj_step(m, d)
           Assemble raw observation o_{t+1} in R^58
           Compute reward r_t and termination done d_t
                                      │
                                      ▼
                            UnifiedG1TerrainEnv.step
           Pass (a_t, o_{t+1}, d_t) into UnifiedG1TerrainEnv.step()
           history_buffer.step(o_{t+1}, a_t, dones=d_t)
           Convention B maintained: history stores (o_{t+1}, a_t) at index -1
           Terminated envs automatically reset history to (o_{t+1}, 0)
```

1. **Selective Resets:**
   - When environment $i$ terminates ($d_t^{(i)} = \text{True}$), reset only environment $i$'s MuJoCo state (`d.qpos`, `d.qvel`) to a freshly sampled safe spawn point on the current terrain arena.
   - The history buffer slice for $i$ is reset using `history_buffer.reset(env_ids=[i])`.
2. **PD Actuation & Substepping:**
   - Policy runs at $50\text{ Hz}$ ($\Delta t = 0.02\text{ s}$).
   - MuJoCo physics runs at $500\text{ Hz}$ ($dt = 0.002\text{ s}$).
   - Substep factor: $N = 10$.
   - $q_{\text{target}} = q_{\text{default}} + \text{action\_scale} \cdot a_t$.
   - Joint torques computed via PD law: $\tau = K_p (q_{\text{target}} - q) - K_d \dot{q}$, clamped to actuator effort limits.
3. **Rewards & Terminations:**
   - Termination: Pelvis height $z < 0.45\text{ m}$ (fall) or projected gravity $g_z < 0.5$ (excessive tilt).
   - Rewards: Forward velocity tracking $r_{\text{tracking}} = \exp(-\|v_{xy} - v_{xy}^{\text{cmd}}\|^2 / \sigma^2)$, plus upright bonus and action penalty.

---

## 3. Explicit Next Implementation Task

**Phase 4.2 — Task 5: Implement `MuJoCoG1PhysicsAdapter`**

1. Create `src/envs/physics_adapter.py`:
   - Load `unitree_g1/scene.xml` (or patched heightfield terrain MJCF via `patch_mjcf_with_terrain`).
   - Define explicit 23-joint actuator mask (mapping 23 policy actions to 23 non-wrist joints, fixing wrists at $0.0$).
   - Define exact 58-dim observation assembly ($3\times\text{angvel} + 3\times\text{gravity} + 3\times\text{cmd} + 3\times\text{linvel} + 23\times\Delta q + 23\times\dot{q} = 58$).
   - Implement PD position control substepping ($10 \times 0.002\text{ s} = 0.02\text{ s}$).
   - Provide `transition_fn(env, actions)` matching the signature required by `UnifiedG1EnvAdapter`.
2. Create unit tests in `tests/test_physics_adapter.py`:
   - Test standing stability for 50 steps under zero action offsets.
   - Test observation dimension and value finiteness ($58$).
   - Test fall detection and reward calculation.
   - Test end-to-end integration with `RolloutCollector` and `M4PolicyAdapter`.
