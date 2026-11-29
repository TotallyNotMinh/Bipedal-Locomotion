# M4 Interface & Repository Audit: Temporal Context Contract

**Author:** M4 ML Research Engineer  
**Branch:** `feature/m4-setup`  
**Robot:** Unitree G1 (29-DOF Humanoid)  
**Task:** `G1JoystickFlatTerrain` (MuJoCo Playground v0.1.0 / MJX)  
**Status:** Audit Complete  

---

## 1. Executive Summary

This document audits the existing observation/action temporal context interfaces within `Bipedal-Locomotion` and establishes the technical contract for **M4 (Learned History Encoder)**. 

Phase 1 runtime verification established that the Unitree G1 environment exposes:
- **Actor observation dimension:** $D_o = 103$
- **Critic privileged state dimension:** $D_s = 216$
- **Action dimension:** $D_a = 29$
- **Control timestep:** $\Delta t = 0.02\text{ s}$ ($50\text{ Hz}$)

Our audit identifies critical dimensional discrepancies in existing draft files, evaluates the current NumPy-based buffer implementation, and resolves a fundamental **observation-action duplication redundancy** in the upstream observation vector.

---

## 2. Existing Interface Audit

### 2.1 File: `src/envs/history_wrapper.py`
The current implementation consists of `HistoryConfig`, `HistoryBuffer`, and `format_policy_input()`.

#### Key Findings:
1. **Outdated Dimensional Assumptions:**
   - `HistoryConfig.obs_dim = 47` (Default hardcoded in lines 23–27).
   - `HistoryConfig.action_dim = 23`.
   - `src/envs/g1_terrain_env.py` assumed `obs_dim = 58` and `action_dim = 23`.
   - **Ground Truth:** Both are outdated. As verified in Phase 1 runtime checks on `G1JoystickFlatTerrain`, the Unitree G1 model contains 29 actuated joints ($D_a = 29$) and the actor observation vector contains 103 elements ($D_o = 103$).

2. **Storage and Memory Layout:**
   - Stored in CPU memory as NumPy ndarrays:
     - `obs_history`: shape `(num_envs, K, obs_dim)`, dtype `float32`.
     - `act_history`: shape `(num_envs, K, action_dim)`, dtype `float32`.
   - Rolling mechanism: In-place array slicing:
     ```python
     self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :]
     self.obs_history[:, -1, :] = current_obs
     ```

3. **Causality & Temporal Ordering:**
   - The ordering is strictly causal: index `0` represents the oldest timestep ($t - K$) and index `-1` represents the most recent timestep ($t - 1$).
   - No future observations or non-causal operations are present.

4. **Episode Boundary & Reset Semantics:**
   - When an environment terminates (`dones = True`), `HistoryBuffer.step()` calls `self.reset(done_idx)`.
   - In `reset()`, histories for terminated environments are filled with `0.0`.
   - **Correctness:** Zero-padding ensures no cross-episode information leakage across episode boundaries.

5. **JAX Transformation Compatibility (`jit`, `vmap`):**
   - **Incompatibility:** `HistoryBuffer` is entirely implemented in NumPy using mutable array assignments and dynamic boolean indexing (`np.where(dones)[0]`).
   - It cannot be traced by `jax.jit` or vectorized via `jax.vmap`. In a fully vectorized JAX/Brax PPO pipeline, this implementation would cause tracing errors or force expensive device-to-host CPU transfers.
   - For standalone M4 model prototyping, input tensors to the neural network will be pure JAX arrays (`jax.Array`). When full PPO integration occurs, a pure functional JAX history buffer will be required.

---

## 3. Critical Observation / Action Duplication Analysis

### 3.1 Upstream Actor Observation Breakdown ($D_o = 103$)
In `mujoco_playground._src.locomotion.g1.joystick.Joystick._get_obs`, the actor observation vector `state` is assembled as:

$$\begin{aligned}
o_t = [ & \text{noisy\_linvel} \in \mathbb{R}^3, \\
       & \text{noisy\_gyro} \in \mathbb{R}^3, \\
       & \text{noisy\_gravity} \in \mathbb{R}^3, \\
       & \text{command} \in \mathbb{R}^3, \\
       & \text{noisy\_joint\_pos\_err} \in \mathbb{R}^{29}, \\
       & \text{noisy\_joint\_vel} \in \mathbb{R}^{29}, \\
       & \mathbf{last\_act} \in \mathbb{R}^{29}, \\
       & \text{phase} \in \mathbb{R}^4 ] \quad \implies \text{Total: } 103\text{ dimensions}
\end{aligned}$$

Notice that **$o_t$ already contains $a_{t-1}$** (the 29-dimensional `last_act` slice).

### 3.2 The Redundancy Conundrum
If history $H_t$ is constructed by pairing $o_\tau$ with an explicit action array $a_\tau$:
$$\tau = t-1: \quad o_{t-1} \text{ contains } a_{t-2}, \text{ and is paired with } a_{t-1}$$
$$\tau = t: \quad o_t \text{ contains } a_{t-1}, \text{ and is paired with } a_t$$

Every executed action $a_\tau$ would appear **twice**: once in the explicit action channel, and once in the next timestep's observation slice.

### 3.3 Comparative Analysis of Design Alternatives

| Criterion | Alternative A: Observation History Only ($H_t = [o_{t-K+1}, \dots, o_t]$) | Alternative B: Full Pair Stacking ($H_t = [(o_\tau, a_\tau)]_{\tau=t-K}^{t-1}$) | Alternative C: Sliced De-duplicated Stacking ($H_t = [(o'_\tau, a_\tau)]$) |
|---|---|---|---|
| **Input Shape per Timestep** | $103$ | $103 + 29 = 132$ | $(103 - 29) + 29 = 103$ |
| **Total Features ($K=8$)** | $8 \times 103 = 824$ | $8 \times 132 = 1,056$ | $8 \times 103 = 824$ |
| **Information Completeness** | **Full** (contains full proprioception, command, phase, and past actions via `last_act`) | **Full** (contains identical information, with $a_\tau$ repeated twice) | **Full** (de-duplicated by stripping `last_act` from $o_t$) |
| **Redundancy** | **Zero redundancy** | High ($29$ duplicate floats per past step) | **Zero redundancy** |
| **Upstream Contract Cleanliness** | **Cleanest:** Accepts raw `env.step()` output directly without slicing or modifying env code | Requires maintaining parallel action buffer alongside observation | Requires brittle slice indexing into upstream observation vector |
| **PPO Parity (M1–M4)** | Perfect parity with M1/M2/M3 | Diverges from M1 obs format | Modifies observation slice contract |

### 3.4 Recommendation for M4

We recommend **Alternative A as the primary representation**, with modular support for **Alternative B**:
1. **Primary Contract (Alternative A):**
   Input tensor $H_o \in \mathbb{R}^{B \times K \times 103}$.  
   Since $o_\tau$ already contains $a_{\tau-1}$, a sequence of observations over $K$ steps naturally provides the temporal trajectory of both proprioceptive states AND actions without tensor duplication or fragile slicing.
2. **Modular Architecture Flexibility & Single Source of Truth:**
   The M4 encoder interface accepts $H_o \in \mathbb{R}^{B \times K \times D_o}$ and an optional action history $H_a \in \mathbb{R}^{B \times K \times D_a}$. It derives whether actions are included directly from the environment's `HistoryConfig.include_actions` (single source of truth) or dynamically if `H_a` is passed. Model hyperparameters are strictly isolated in `HistoryEncoderConfig` without duplicating environment dimensions.

---

## 4. Required Interfaces for Group Coordination

To ensure seamless integration with group members responsible for M1, M2, and M3:
1. **PPO Actor Head:** The actor network must accept a combined input vector $u_t = [o_t, z_t] \in \mathbb{R}^{103 + d_z}$.
2. **Critic Parity:** The critic may either take the privileged state $s_t \in \mathbb{R}^{216}$ directly (asymmetric actor-critic) or $[s_t, z_t]$. This choice should be uniform across M1–M4.
3. **History Buffer Modernization:** The shared `HistoryBuffer` should eventually be rewritten in functional JAX for multi-environment GPU stepping, while maintaining the $(B, K, 103)$ tensor shape.
