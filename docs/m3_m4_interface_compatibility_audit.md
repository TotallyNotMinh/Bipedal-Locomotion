# M3–M4 Interface Compatibility Audit

**Document**: M3–M4 Interface Compatibility Audit & Unification Blueprint  
**Deliverable File**: `docs/m3_m4_interface_compatibility_audit.md`  
**Audit Date**: 2026-11-23  
**Audited Branches**: `m3-kaggle` (commit `f66c65b`) vs. `feature/m4-setup` (commit `ed1fa79`)  
**Status**: Comprehensive Source Audit (Strictly Non-Destructive; Zero Code or Config Changes)  

---

## 1. Executive Summary

This audit compares the existing `m3-kaggle` branch against the current `feature/m4-setup` branch in the local repository. The objective is to identify all architectural, environmental, temporal, and algorithmic divergences and define a shared execution framework so M3 (Explicit History Stacking) and M4 (Learned Latent Temporal Encoding) can be fairly compared by varying **only the history representation**.

### Primary Findings
1. **The M3 Dimension Discrepancy is Fully Resolved**:
   - The documentation mentions three conflicting numbers: **67/547** (`KAGGLE_GUIDE.md`), **58/463** (`README.md`), and **103** (`m4_architecture_design.md`).
   - The actual executed code in `m3-kaggle` (`src/training/m3_env.py`) wraps MuJoCo Playground's `G1JoystickFlatTerrain`, which operates on **all 29 robot actuators** (including 6 wrists), yielding an observation dimension of **67**, an action dimension of **29**, and an M3 stacked policy input dimension of **$67 + 5 \times (67 + 29) = 547$**.
   - In contrast, `feature/m4-setup` (`src/envs/physics_adapter.py`) explicitly locks the 6 wrist joints, resulting in **23 controlled actuators**, an observation dimension of **58**, and an M3 input dimension of **$58 + 5 \times (58 + 23) = 463$**.
   - The number **103** is the raw observation dimension of upstream MuJoCo Playground G1 before `m3_env.py` overrides it.
2. **Temporal Alignment Inversion (Convention A vs. Convention B)**:
   - `m3-kaggle` (`src/training/m3_history.py`) implements **Convention A**, storing historical pairs $(o_\tau, a_\tau)$ where the observation precedes the action: $[o_{t-5}, a_{t-5}], \dots, [o_{t-1}, a_{t-1}]$.
   - `feature/m4-setup` (`src/envs/history_wrapper.py`) implements **Convention B**, storing transition pairs $(o_{\tau+1}, a_\tau)$ where the observation succeeds the action: $[o_{t-4}, a_{t-5}], \dots, [o_t, a_{t-1}]$.
3. **Severe Experimental Confounders**:
   - The two branches differ not merely in history handling, but across **every experimental dimension**: physics backend (MJX GPU vs. MuJoCo C CPU), action scaling ($0.50\text{ rad}$ vs. $0.25\text{ rad}$), nominal pose (straight vs. bent knee), reward formulation (15-term DeepMind playground reward vs. Formulation 1 custom tracking), velocity command distribution ($[-1, 1]$ with 10% zero commands vs. strictly forward $[0.2, 1.0]$), and PPO hyperparameters (learning rate, discount, rollout horizon, minibatches, epochs).
   - In their current states, any benchmark comparison between `m3-kaggle` and `feature/m4-setup` would be invalid because the history representation is confounded by over 10 independent physical and algorithmic variables.

---

## 2. Resolution of the M3 Dimension Discrepancy

| Document / Implementation | Proprioceptive Obs ($o_t$) | Action Dim ($a_t$) | Stacked History ($h_t$) | Total Policy Input | Source Location & Reason |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`KAGGLE_GUIDE.md`** | **67** | **29** | $5 \times 96 = 480$ | **547** | True runtime dimension of `m3-kaggle`. Uses all 29 G1 joints in MuJoCo Playground. |
| **`m3-kaggle/README.md`** | **58** | **23** | $5 \times 81 = 405$ | **463** | Design specification assuming 23 controlled joints, but never wired to `m3_env.py`. |
| **`m4_architecture_design.md`** | **103** | **29** | $5 \times 132 = 660$ | **763** | Upstream MuJoCo Playground raw `state` observation before `_actor_obs` override. |
| **`feature/m4-setup`** | **58** | **23** | $5 \times 81 = 405$ | **463** (M3) / **122** (M4) | Verified runtime dimension of `feature/m4-setup` with 6 wrists fixed. |

### Mathematical Lineage of Each Dimension
1. **The 103 Dimension (Upstream Playground G1)**:
   In `mujoco_playground._src.locomotion.g1.joystick.Joystick._get_obs()`:
   $$\text{state} = [\mathbf{v}_{\text{lin}} (3), \boldsymbol{\omega} (3), \mathbf{g} (3), \mathbf{v}_{\text{cmd}} (3), \Delta \mathbf{q}_{29} (29), \dot{\mathbf{q}}_{29} (29), \mathbf{a}_{\text{last}} (29), \phi_{\text{phase}} (4)] = \mathbf{103}$$
2. **The 67 Dimension (`m3-kaggle` Executed Code)**:
   In `m3_tree/src/training/m3_env.py` (`HistoryJoystick._actor_obs()`):
   The author stripped `noisy_linvel` (3), `last_act` (29), and `phase` (4):
   $$\text{actor\_obs} = [\boldsymbol{\omega} (3), \mathbf{g} (3), \mathbf{v}_{\text{cmd}} (3), \Delta \mathbf{q}_{29} (29), \dot{\mathbf{q}}_{29} (29)] = 3 + 3 + 3 + 29 + 29 = \mathbf{67}$$
   With action dimension $W_a = 29$, each observation-action pair is $67 + 29 = 96$.
   For history length $k = 5$:
   $$\text{Total M3 input} = W_o + k \cdot (W_o + W_a) = 67 + 5 \times 96 = 67 + 480 = \mathbf{547}$$
3. **The 58 Dimension (`feature/m4-setup` Executed Code)**:
   In `src/envs/physics_adapter.py` (`get_single_observation()`):
   The 6 wrist joints (indices 19, 20, 21, 26, 27, 28) are excluded and locked at $0.0$, leaving 23 controlled joints. However, local linear velocity $\mathbf{v}_{\text{local}} \in \mathbb{R}^3$ is included:
   $$\text{obs} = [\boldsymbol{\omega}_{\text{local}} (3), \mathbf{g}_{\text{local}} (3), \mathbf{v}_{\text{cmd}} (3), \mathbf{v}_{\text{local}} (3), \Delta \mathbf{q}_{23} (23), \dot{\mathbf{q}}_{23} (23)] = 3 + 3 + 3 + 3 + 23 + 23 = \mathbf{58}$$
   With action dimension $W_a = 23$, each observation-action pair is $58 + 23 = 81$.
   Under M3 history stacking:
   $$\text{Total M3 input} = 58 + 5 \times (58 + 23) = 58 + 405 = \mathbf{463}$$
   Under M4 learned history encoding:
   $$\text{Total M4 fused input} = [o_t, z_t] = 58 + 64 = \mathbf{122}$$

---

## 3. Temporal Alignment Verification

### 3.1 The Two Competing Conventions
We audit both implementations against the canonical history alignment convention:
- Current observation: $o_t$
- Observation history: $(o_{t-4}, \dots, o_t)$
- Action history: $(a_{t-5}, \dots, a_{t-1})$
- Temporal pairing: $(o_{\tau+1}, a_\tau)$ for $\tau \in [t-5, t-1]$.

```text
Convention A (m3-kaggle):
  Pair tau: (o_tau, a_tau)  --> Observation before action
  History:  [(o_{t-5}, a_{t-5}), (o_{t-4}, a_{t-4}), (o_{t-3}, a_{t-3}), (o_{t-2}, a_{t-2}), (o_{t-1}, a_{t-1})]
  Current:  o_t
  Vector:   [o_t, o_{t-5}, a_{t-5}, o_{t-4}, a_{t-4}, ..., o_{t-1}, a_{t-1}]

Convention B (feature/m4-setup):
  Pair tau: (o_{tau+1}, a_tau) --> Observation after action (state transition result)
  History:  obs_history = [o_{t-4}, o_{t-3}, o_{t-2}, o_{t-1}, o_t]
            act_history = [a_{t-5}, a_{t-4}, a_{t-3}, a_{t-2}, a_{t-1}]
  Current:  o_t
  Vector:   [o_t, o_{t-4}, a_{t-5}, o_{t-3}, a_{t-4}, ..., o_t, a_{t-1}]
```

### 3.2 Exact Source-Code Trace

#### 1. In `m3-kaggle` (`src/training/m3_history.py`):
```python
def initial_input(obs, action_width, length, xp):
    shape = (*obs.shape[:-1], length * (obs.shape[-1] + action_width))
    return xp.concatenate((obs, xp.zeros(shape, dtype=obs.dtype)), axis=-1)

def next_input(previous, action, observation, done, xp):
    width = observation.shape[-1]
    pair_width = width + action.shape[-1]
    history = xp.concatenate(
        (previous[..., width + pair_width:], previous[..., :width], action), axis=-1
    )
    return xp.concatenate((observation, xp.where(done[..., None], 0, history)), axis=-1)
```
- **Analysis**:
  - `previous[..., :width]` is the observation from the *preceding* timestep ($o_{t-1}$).
  - `action` is the action executed at that timestep ($a_{t-1}$).
  - The appended pair is `(previous[..., :width], action) = (o_{t-1}, a_{t-1})`.
  - The newest observation $o_t$ is placed **only** at the head of the vector `(observation, history)`.
  - **Verdict**: Implements **Convention A**. $o_t$ is not present in the history buffer.

#### 2. In `feature/m4-setup` (`src/envs/history_wrapper.py` & `src/training/collector.py`):
```python
# In collector.py (lines 185-193):
raw_obs, rewards, dones, sim_info = self.transition_fn(self.env, actions) # raw_obs is o_{t+1}
policy_obs, env_info = self.env.step(actions, raw_obs, dones)

# In g1_terrain_env.py (lines 201-204):
self.history_buffer.step(current_raw_obs, actions, dones=dones)

# In history_wrapper.py (lines 66-71):
self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :]
self.act_history[:, :-1, :] = self.act_history[:, 1:, :]
self.obs_history[:, -1, :] = current_obs   # Inserts o_{t+1}
self.act_history[:, -1, :] = last_action  # Inserts a_t
```
- **Analysis**:
  - The environment steps physics with $a_t$ to produce next observation $o_{t+1}$.
  - It then pushes $(o_{t+1}, a_t)$ into the newest slot (`-1`) of the history buffer.
  - At the start of the next policy step, the history buffer's latest observation is $o_t$, paired with $a_{t-1}$.
  - The structured history returns $o_{\text{hist}} = [o_{t-4}, \dots, o_t]$ and $a_{\text{hist}} = [a_{t-5}, \dots, a_{t-1}]$.
  - **Verdict**: Implements **Convention B**. $o_t$ appears twice: once in `current_obs`, and once as the final element of `obs_history`.

### 3.3 Newest Action Check & Boundary Masking
- **Newest Action Check**: Neither implementation leaks the current unexecuted action $a_t$ into the history before execution. Both store actions strictly after they have been selected and passed to the environment.
- **Initial Buffer Padding**: Both implementations zero-pad the history buffer on reset (`zeros` array).
- **Episode Termination & Reset**:
  - `m3-kaggle`: Applies `xp.where(done[..., None], 0, history)` inside `next_input`, masking all history elements to zero if the transition resulted in `done=True`.
  - `feature/m4-setup`: Performs selective reset: `self.reset(np.where(dones)[0])` inside `HistoryBuffer.step`, zeroing out histories only for terminated environment indices.

---

## 4. Source-Level Interface Comparison Table

| Component / Subsystem | `m3-kaggle` Implementation | `feature/m4-setup` Implementation | Compatible? | Required Change for Shared Evaluation |
| :--- | :--- | :--- | :---: | :--- |
| **Physics Backend** | MuJoCo MJX (GPU/JAX, `mujoco.mjx.put_model`) | Real MuJoCo C/CPU (`mujoco.mj_step` C API) | **NO** | Must execute on identical physics engine (CPU MuJoCo or MJX). |
| **Actuator Count ($W_a$)** | **29 actuators** (includes wrists) | **23 actuators** (6 wrists locked at 0.0) | **NO** | Unify to 23 controlled joints (matching hardware G1 specs). |
| **Observation Dim ($W_o$)** | **67 dims** ($3\omega + 3g + 3v_{\text{cmd}} + 29\Delta q + 29\dot{q}$) | **58 dims** ($3\omega + 3g + 3v_{\text{cmd}} + 3v_{\text{lin}} + 23\Delta q + 23\dot{q}$) | **NO** | Standardize observation contract: either add $v_{\text{lin}}$ to M3 or drop from M4. |
| **Policy Input Dim** | **547 dims** ($67 + 5 \times 96$) | **463 dims** (M3) / **122 dims** (M4) | **NO** | Rebuild M3 policy head for unified 463-dim input vector. |
| **Temporal Alignment** | **Convention A** ($[o_\tau, a_\tau]$) | **Convention B** ($[o_{\tau+1}, a_\tau]$) | **NO** | Standardize on Convention B across both models. |
| **Action Scaling** | **$0.50\text{ rad}$** (`action_scale = 0.5`) | **$0.25\text{ rad}$** (`action_scale = 0.25`) | **NO** | Standardize action scale to $0.25\text{ rad}$. |
| **Nominal Lower Pose** | **Straight** ($q_{\text{leg}} = 0.0\text{ rad}$) | **Bent** ($q_{\text{knee}} = +0.30, q_{\text{hip}} = -0.10, q_{\text{ankle}} = -0.20$) | **NO** | Standardize nominal pose to bent knees to prevent saturation. |
| **Reward Function** | 15-term Playground Joystick reward (air time, phase, etc.) | Formulation 1 (Tracking + Continuous Upright Gate) | **NO** | Standardize on Formulation 1 (F1) across all compared models. |
| **Command Sampling** | Omnidirectional $[-1, 1]$ + 10% zero command (Playground) | Strictly forward $[0.2, 1.0]$, 0% zero command (`g1_terrain_env.py`) | **NO** | Standardize command generator and evaluation commands. |
| **PPO Implementation** | Brax PPO (`brax.training.agents.ppo.train`) | Custom Linen/JAX PPO (`src/training/ppo.py`, `train.py`) | **NO** | Train both M3 and M4 using the shared Flax/JAX PPO trainer. |
| **Actor Architecture** | MLP `[512, 256, 128]` | M4 Feature Extractor + MLP Trunk `[256, 256]` | Legitimate | M3 uses stacked MLP trunk; M4 uses encoder + fused trunk. |
| **Critic Architecture** | Asymmetric MLP on `privileged_state` (216 dims) | Symmetric MLP on fused representation $u_t$ (122 dims) | **NO** | Standardize critic interface (symmetric or asymmetric). |
| **Observation Normalizer** | Running mean/std (`running_statistics.normalize`) | Unnormalized raw observation features | **NO** | Standardize observation normalization setting. |
| **Rollout Buffer** | Brax JAX PyTree Buffer (horizon 20) | Preallocated NumPy/JAX Buffer (horizon 32) | **NO** | Use shared RolloutBuffer with horizon 32. |
| **Evaluation Protocol** | 10 seeds ($10,000\text{--}10,009$), horizon 1,000 steps | Standardized protocol (`EVAL_SEED=1000`), 5 episodes, 250 steps | **NO** | Standardize evaluation protocol on `EVAL_SEED=1000`. |
| **Curriculum & Terrain** | `src/envs/curriculum.py` (5 levels, heightfield) | `src/envs/curriculum.py` (Flat baseline in Exp A–C) | Legitimate | Both support singular heightfield curriculum. |

---

## 5. Classification of Experimental Confounders

### Category 1: MUST Be Unified for Controlled Comparison
These differences represent external experimental noise that would invalidate comparing M3 and M4:
1. **Actuator & Observation Dimensions**: M3 cannot use 29 joints while M4 uses 23. Both must use the verified 23-DOF G1 setup ($W_o = 58, W_a = 23$).
2. **Physics Backend**: Both models must be trained and evaluated on the identical simulator (real MuJoCo CPU adapter or identical MJX setup).
3. **Action Scale & Nominal Pose**: Both models must use `action_scale = 0.25` and the bent-knee nominal pose ($q_{\text{knee}} = +0.30\text{ rad}$) to avoid joint saturation.
4. **Reward Function**: Both models must optimize the exact same objective (Formulation 1: tracking + continuous upright gate).
5. **Command Distribution**: Both models must train on identical velocity command ranges ($v_x \in [0.2, 1.0]\text{ m/s}$) and be evaluated on the identical 5 benchmark command sequences.
6. **PPO Algorithm & Hyperparameters**: Both models must use identical learning rate ($3\times 10^{-4}$), discount ($\gamma = 0.99$), GAE ($\lambda = 0.95$), clip ($\epsilon = 0.20$), epochs ($4$), minibatches ($4$), horizon ($32$), and transitions ($16,384$).
7. **Temporal Alignment**: Both models must use **Convention B** ($[o_{\tau+1}, a_\tau]$).
8. **Evaluation Protocol**: Both models must be evaluated using the standardized `EVAL_SEED = 1000` protocol over 5 episodes ($H = 250$).

### Category 2: May Legitimately Differ (Intrinsic Architectural Distinction)
These differences reflect the core scientific hypothesis under test:
1. **History Ingestion Interface**:
   - **M3**: Concatenates raw structured history into a single vector $[o_t, o_{\text{hist}}, a_{\text{hist}}] \in \mathbb{R}^{58 + 5 \times 81} = \mathbb{R}^{463}$ and feeds it directly into an MLP trunk.
   - **M4**: Feeds $(o_{\text{hist}}, a_{\text{hist}}) \in \mathbb{R}^{5 \times 81}$ into a learned temporal encoder $f_\phi$, yielding latent feature $z_t \in \mathbb{R}^{64}$, which is concatenated with $o_t$ to form $u_t \in \mathbb{R}^{122}$.
2. **Parameter Distribution**:
   - M3 places all model capacity into the policy trunk.
   - M4 divides capacity between the history encoder ($f_\phi$) and the policy trunk.
   - A capacity-matched control (M2) can optionally match M3's total parameter count.

---

## 6. Recommended Shared Interface Architecture

To enable running M1, M2, M3, and M4 through an identical pipeline with zero code duplication, we specify the minimal shared interface:

```text
               Unified Vectorized G1 Environment (23 DOF, MuJoCo Physics)
                                    │
                                    ▼
                         Raw Observation (58-dim)
                                    │
                                    ▼
           History Buffer (Convention B: 5 steps of [o_{t+1}, a_t])
                                    │
               ┌────────────────────┴────────────────────┐
               │                                         │
        Stacked History (M3)                    Structured History (M4)
     shape: (B, 58 + 5*81) = (B, 463)             shape: (B, 58), (B, 5, 81)
               │                                         │
               ▼                                         ▼
         M3 Actor Trunk                           M4 History Encoder
      Linear(463 -> 256)                        Linear(81 -> 64) -> z_t (64)
      Linear(256 -> 256)                                 │
               │                                         ▼
               │                                   M4 Fused Input
               │                                 [o_t, z_t] in R^122
               │                                         │
               │                                         ▼
               │                                   M4 Actor Trunk
               │                                 Linear(122 -> 256)
               │                                 Linear(256 -> 256)
               │                                         │
               └────────────────────┬────────────────────┘
                                    │
                                    ▼
                       Action Distribution (23-dim)
                         Gaussian mean mu + log_std
                                    │
                                    ▼
                           PPO Trainer (Shared)
```

### 6.1 Shared History Wrapper Contract
The existing `src/envs/history_wrapper.py` in `feature/m4-setup` already contains the correct abstraction:
```python
def format_policy_input(model_id: str, current_obs: np.ndarray, history_buffer: HistoryBuffer):
    if model_id in ("M1", "M2"):
        return current_obs                          # (B, 58)
    elif model_id == "M3":
        history = history_buffer.get_stacked_history() # (B, 405)
        return np.concatenate([current_obs, history], axis=-1) # (B, 463)
    elif model_id == "M4":
        return current_obs, history_buffer.get_structured_history() # (B, 58), ((B, 5, 58), (B, 5, 23))
```

### 6.2 Shared M3 Actor-Critic Model
Implement an `M3ActorCritic` Linen module in `src/models/m3_actor_critic.py` that conforms to the exact Linen/JAX signature of `M4ActorCritic`:
- Input: `policy_obs` $\in \mathbb{R}^{B \times 463}$.
- Trunk: `Dense(256) -> Tanh -> Dense(256) -> Tanh`.
- Heads: Actor head (`Dense(23)` + `log_std`) and Critic head (`Dense(1)`).
- Methods: `__call__`, `get_action_and_value`, `evaluate_action`, `evaluate_value`.

---

## 7. Prioritized Implementation Plan

1. **Step 1: Standardize M3 Model Architecture**:
   - Implement `M3ActorCritic` in `src/models/m3_actor_critic.py` with input dimension 463 and output dimension 23.
   - Verify parameter initialization, forward pass, and log-probability evaluation using unit tests.
2. **Step 2: Create Experiment M3 Configuration**:
   - Author `configs/experiment_m3_16k.yaml` holding all PPO, nominal pose, and F1 reward parameters identical to `experiment_c_16k.yaml`.
3. **Step 3: Wire Model Selection in Pipeline Runner**:
   - Update `src/training/train.py` to instantiate `M3ActorCritic` when `config.model_id == "M3"`.
4. **Step 4: Execute Controlled M3 Experiment (16,384 transitions)**:
   - Run under identical seed 42, 8 envs, horizon 32, $\sigma_{\text{init}} = 0.35$, bent nominal pose, and F1 reward.
5. **Step 5: Perform Standardized 5-Way Comparison**:
   - Evaluate M3 under `EVAL_SEED = 1000` and compare directly with Baseline, A, B, and C (M4).
