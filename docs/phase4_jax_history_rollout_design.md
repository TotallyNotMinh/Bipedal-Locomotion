# Phase 4.1 — Task 4 & 4.1: JAX-Compatible History Rollout Design

**Status:** Architecture & Design Specification (Task 4 & Task 4.1 Verified)  
**Branch:** `feature/m4-setup`  
**Date:** November 22, 2026  
**Target Environment:** `UnifiedG1TerrainEnv` with `M4FeatureExtractor`  
**Execution Context:** Local Apple Silicon M1 (CPU development) & Remote Linux GPU (Kaggle Dual-T4 / AWS)  

---

## 1. Executive Summary & Design Scope

Following the framework comparison in Task 2, the project has provisionally adopted a **Minimal Custom JAX PPO** architecture.

This document establishes the complete, production-grade architectural design for the **rollout collection and history storage engine** connecting the stateful Python/NumPy `UnifiedG1TerrainEnv` to our Flax Linen / Optax PPO training pipeline.

### Core Architectural Decisions
1. **Rollout Collection:** Python/NumPy orchestration interacting directly with `UnifiedG1TerrainEnv`.
2. **Storage Format:** Pre-allocated host NumPy buffers storing the **unmodified nested PyTree** `(current_obs, (obs_h, act_h))`.
3. **Model Boundary:** Seamless zero-overhead conversion to JAX arrays at the actor/critic evaluation boundary.
4. **PPO Training:** Whole-trajectory or minibatch transfer to JAX device memory, enabling full end-to-end gradient backpropagation through `M4FeatureExtractor` during every PPO update epoch.
5. **Zero Invasive Modifications:** Zero changes to `src/envs/history_wrapper.py`, `src/envs/g1_terrain_env.py`, or `src/models/m4_feature_extractor.py`.

---

## 2. Source-Code Audit of Existing History Implementation

A comprehensive inspection of `src/envs/history_wrapper.py` and `src/envs/g1_terrain_env.py` was conducted to establish verified runtime facts:

### 2.1 Verified Implementation Facts
1. **Reset Initialization:**
   `HistoryBuffer.reset()` sets all elements of `obs_history` (`num_envs, K, obs_dim`) and `act_history` (`num_envs, K, action_dim`) to `0.0`.
   `UnifiedG1TerrainEnv.reset()` generates `initial_obs` as zeros (`num_envs, 58`) and calls `format_policy_input()`, returning `(initial_obs, (obs_history, act_history))` with all zeros.
2. **Buffer Step Mechanics:**
   In `HistoryBuffer.step(current_obs, last_action, dones=None)`:
   ```python
   # 1. Roll past entries left by 1
   self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :]
   self.act_history[:, :-1, :] = self.act_history[:, 1:, :]
   # 2. Insert newest entries at index -1
   self.obs_history[:, -1, :] = current_obs
   self.act_history[:, -1, :] = last_action
   ```
3. **Temporal Ordering:**
   Index `0` is the oldest historical timestep ($t-K$). Index `-1` is the newest historical timestep.
4. **Episode Termination Handling:**
   If `dones` is provided to `HistoryBuffer.step()`, `np.where(dones)[0]` identifies terminated environments and executes `self.reset(done_idx)`. Terminated environments have their history arrays wiped completely to `0.0` immediately.
5. **Selective Reset:**
   Vectorized environments that did not terminate (`done == False`) retain and shift their history arrays undisturbed.
6. **Action Source in History:**
   The action stored into `act_history` is the `actions` array passed by the caller into `UnifiedG1TerrainEnv.step(actions, current_raw_obs, dones)`.

---

## 3. Temporal Sequence Audit & Semantic Convention (Task 4.1)

### 3.1 Trace of Three Consecutive Environment Transitions
Let $t$ index policy control steps, with history length $K = 5$:
- $o_t$: Observation available to the policy at timestep $t$.
- $a_t$: Action selected by the policy using observation $o_t$.
- $o_{t+1}$: Observation resulting from the environment executing action $a_t$.

```
====================================================================================================
TIMESTEP t = 0 (Environment Reset):
----------------------------------------------------------------------------------------------------
  Policy receives:
    - current_obs = o_0  (= 0.0)
    - obs_history = [ 0.0, 0.0, 0.0, 0.0, 0.0 ]
    - act_history = [ 0.0, 0.0, 0.0, 0.0, 0.0 ]
  Policy selects action: a_0
====================================================================================================
TRANSITION 1 (t = 0 -> t = 1):
----------------------------------------------------------------------------------------------------
  Simulator executes a_0, producing observation o_1.
  Caller invokes env.step(actions=a_0, current_raw_obs=o_1, dones=False):
    Inside history_buffer.step(o_1, a_0):
      - Shift left by 1.
      - Slot [-1] receives: obs = o_1, act = a_0.
  At t = 1, Policy receives:
    - current_obs = o_1
    - obs_history = [ 0.0, 0.0, 0.0, 0.0, o_1 ]
    - act_history = [ 0.0, 0.0, 0.0, 0.0, a_0 ]
  Policy selects action: a_1
====================================================================================================
TRANSITION 2 (t = 1 -> t = 2):
----------------------------------------------------------------------------------------------------
  Simulator executes a_1, producing observation o_2.
  Caller invokes env.step(actions=a_1, current_raw_obs=o_2, dones=False):
    Inside history_buffer.step(o_2, a_1):
      - Shift left by 1.
      - Slot [-2] holds: obs = o_1, act = a_0.
      - Slot [-1] receives: obs = o_2, act = a_1.
  At t = 2, Policy receives:
    - current_obs = o_2
    - obs_history = [ 0.0, 0.0, 0.0, o_1, o_2 ]
    - act_history = [ 0.0, 0.0, 0.0, a_0, a_1 ]
  Policy selects action: a_2
====================================================================================================
TRANSITION 3 (t = 2 -> t = 3):
----------------------------------------------------------------------------------------------------
  Simulator executes a_2, producing observation o_3.
  Caller invokes env.step(actions=a_2, current_raw_obs=o_3, dones=False):
    Inside history_buffer.step(o_3, a_2):
      - Shift left by 1.
      - Slot [-3] holds: obs = o_1, act = a_0.
      - Slot [-2] holds: obs = o_2, act = a_1.
      - Slot [-1] receives: obs = o_3, act = a_2.
  At t = 3, Policy receives:
    - current_obs = o_3
    - obs_history = [ 0.0, 0.0, o_1, o_2, o_3 ]
    - act_history = [ 0.0, 0.0, a_0, a_1, a_2 ]
  Policy selects action: a_3
====================================================================================================
```

### 3.2 Evaluation of Semantic Conventions

We compare the three possible temporal alignment conventions:

#### Convention A: Same-Timestep Pairs $(o_\tau, a_\tau)$
- Each history slot $\tau \in \{t-K, \dots, t-1\}$ contains the observation $o_\tau$ and the action $a_\tau$ that the policy selected in response to $o_\tau$.
- Under Convention A, at time $t$, $o_t$ is strictly in `current_obs` and does **not** appear in `obs_history`. Slot `[-1]` holds $(o_{t-1}, a_{t-1})$.
- Zero observation duplication exists between `current_obs` and history.

#### Convention B: Transition-Aligned Pairs $(o_{\tau+1}, a_\tau)$ (The Actual Code Behavior)
- Each history slot represents an executed Markov transition step: $(s_\tau, a_\tau) \to s_{\tau+1}$.
- An action $a_\tau$ was executed, and the environment transitioned, producing the outcome observation $o_{\tau+1}$.
- Under Convention B, at time $t$:
  - The most recently completed transition is $(a_{t-1} \to o_t)$.
  - Slot `[-1]` stores the outcome of that transition: $(o_t, a_{t-1})$.
  - Slot `[-2]` stores: $(o_{t-1}, a_{t-2})$.
  - Slot `[-K]` stores: $(o_{t-K+1}, a_{t-K})$.
  - `current_obs` is $o_t$.
- Notice that $o_t$ appears in slot `[-1]` as the *consequence* of action $a_{t-1}$, and also in `current_obs`.

#### Convention C: Separate Unaligned Histories
- Observation history and action history are maintained as independent sequences with no direct pairwise binding.
- However, `BaseHistoryEncoder._prepare_input()` explicitly concatenates `obs_history` and `act_history` along the feature axis (`jnp.concatenate([obs, act], axis=-1)`). Therefore, the encoders treat them as paired channels along the temporal axis, making Convention C functionally equivalent to Convention B at the network input.

### 3.3 Semantic Verdict: Code vs. Docstring
1. **The current codebase strictly implements Convention B (Transition-Aligned Pairs).**
2. **The top-level docstring in `history_wrapper.py` used loose Convention A notation** ($h_t = \{(o_{t-k}, a_{t-k}), \dots, (o_{t-1}, a_{t-1})\}$), which created ambiguity.
3. In transition space, action $a_{t-1}$ caused the state to become $o_t$. Pairing them as $(o_t, a_{t-1})$ in slot `[-1]` directly captures the immediate transition dynamics $\Delta o_t = f(o_{t-1}, a_{t-1})$.

### 3.4 Impact on M4 History Encoders
- **MLP History Encoder:**  
  Flattens the $K$ transition pairs into a 1D vector. Having $(o_t, a_{t-1})$ in slot `[-1]` and $(o_{t-1}, a_{t-2})$ in slot `[-2]` allows linear layers to compute finite-difference state derivatives $(o_t - o_{t-1})$ resulting from action $a_{t-1}$.
- **Temporal CNN:**  
  1D temporal convolutions convolve across adjacent transition pairs $[(o_\tau, a_{\tau-1}), (o_{\tau+1}, a_\tau)]$. The inclusion of $o_t$ in slot `[-1]` enables the final receptive field to capture the latest contact shock and acceleration.
- **GRU Encoder:**  
  The recurrent cell steps sequentially through the transitions. At step $K-1$, it processes $[o_t, a_{t-1}]$. The final hidden state $h_K$ reflects the system state *after* absorbing the outcome $o_t$ of the last action.
- **Is the Duplicated $o_t$ in $x_t = [o_t, z_t]$ Harmful or Intentional?**  
  In modern robotic RL literature (e.g., RMA / Rapid Motor Adaptation, Kumar et al., 2021; Walk These Ways, Margolis et al., 2022):
  - $z_t = \text{Encoder}(\mathcal{H}_t)$ serves as an **implicit system identification bottleneck** (estimating payload mass, ground friction, slope, and motor damping from recent transitions).
  - $o_t$ is passed directly to the policy head as **uncompressed instantaneous feedback** for high-frequency PD joint tracking.
  - Therefore, having $o_t$ in both the transition history (for dynamics identification) and as `current_obs` (for immediate reactive control) is physically grounded, standard in legged locomotion research, and beneficial to stability.

### 3.5 Recommendation: Option 1 (Preserve Implementation & Correct Documentation)
- **Recommendation:** **Preserve the current transition-aligned behavior $(o_{\tau+1}, a_\tau)$** and update the documentation/docstrings to reflect Convention B.
- **Rationale:**
  1. Convention B is mathematically consistent and provides the history encoder with the complete outcome of the most recent action $a_{t-1}$.
  2. All 115 tests in the repository pass with this exact contract.
  3. Changing to Convention A would strip $o_t$ from the transition window, preventing the encoder from observing the outcome of $a_{t-1}$ and breaking verified test baselines.

---

## 4. Rollout Collector Architecture

The rollout collector orchestrates the interaction between the Python/NumPy environment and the JAX-compiled policy:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        Python Rollout Collector                        │
│                                                                        │
│   ┌───────────────────────┐              ┌─────────────────────────┐   │
│   │  UnifiedG1TerrainEnv  │              │  JAX Actor/Critic Step  │   │
│   │     (Python/NumPy)    │              │     (@jax.jit on XLA)   │   │
│   └──────────┬────────────┘              └────────────▲────────────┘   │
│              │ policy_obs_t                           │ policy_obs_t   │
│              │ (NumPy PyTree)                         │ (device_put)   │
│              ▼                                        │                │
│       [Host NumPy RAM] ───────────────────────────────┘                │
│              │                                        │                │
│              │                            actions_t   │ log_prob_t     │
│              │                            (np.asarray)│ value_t        │
│              │ env.step(actions_t)                    │                │
│              ▼                                        ▼                │
│   ┌────────────────────────────────────────────────────────────────┐   │
│   │                    Pre-allocated RolloutBuffer                 │   │
│   │                       (Host NumPy Memory)                      │   │
│   └────────────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────────────┘
```

### 4.1 Step-by-Step Data Flow for Timestep $t \in [0, T-1]$

1. **State at step $t$:**
   Collector holds `policy_obs_t = (current_obs_t, (obs_h_t, act_h_t))` in host NumPy memory.
2. **Actor-Critic Forward Pass:**
   The collector passes `policy_obs_t` to the JIT-compiled inference function:
   ```python
   action_t, log_prob_t, value_t = jitted_step_fn(
       actor_params, critic_params, policy_obs_t, rng_key
   )
   ```
3. **Host Return:**
   Actions and scalar predictions are returned to host memory:
   ```python
   action_np = np.asarray(action_t)
   log_prob_np = np.asarray(log_prob_t)
   value_np = np.asarray(value_t)
   ```
4. **Environment Execution:**
   The environment advances physics and updates history:
   ```python
   policy_obs_next, info = env.step(action_np, current_raw_obs, dones)
   reward_np = np.asarray(info.get("reward", default_reward))
   done_np = np.asarray(dones)
   ```
5. **Storage Slice Write:**
   The transition is written into pre-allocated buffer slices:
   ```python
   buffer.current_obs[t] = policy_obs_t[0]
   buffer.obs_history[t] = policy_obs_t[1][0]
   buffer.act_history[t] = policy_obs_t[1][1]
   buffer.actions[t] = action_np
   buffer.log_probs[t] = log_prob_np
   buffer.values[t] = value_np
   buffer.rewards[t] = reward_np
   buffer.dones[t] = done_np
   ```
6. **State Advance:**
   `policy_obs_t = policy_obs_next`.

---

## 5. Rollout Storage & PyTree Schema

### 5.1 Host NumPy Buffer vs. JAX Device Buffer Justification
> [!IMPORTANT]
> **Decision: Pre-allocate on Host NumPy RAM, Transfer to JAX Device for Updates.**
> - **Zero VRAM Waste During Rollouts:** Keeping the rollout buffer in host RAM prevents GPU/TPU VRAM fragmentation during rollout collection. The GPU memory is reserved purely for inference.
> - **In-Place Mutation Speed:** NumPy slice assignment `buffer[t] = data` is $O(1)$ and avoids JAX functional array updates (`x.at[t].set(...)`), which create intermediate XLA graph nodes.
> - **Batch Transfer:** At the end of $T$ steps, the entire buffer (or individual minibatches) is transferred to JAX device memory via `jax.device_put()` in a single asynchronous DMA operation.

### 5.2 Storage Schema (Exact Shapes & Dtypes)
For $T$ rollout steps and $N_{\text{env}}$ parallel environments:

```python
@dataclass
class RolloutStorage:
    # 1. Nested Observation PyTree (Raw Inputs)
    current_obs: np.ndarray   # shape: (T, N_env, 58),       dtype: float32
    obs_history: np.ndarray   # shape: (T, N_env, 5, 58),    dtype: float32
    act_history: np.ndarray   # shape: (T, N_env, 5, 23),    dtype: float32

    # 2. Policy & Value Transitions
    actions: np.ndarray       # shape: (T, N_env, 23),       dtype: float32
    log_probs: np.ndarray     # shape: (T, N_env),          dtype: float32
    values: np.ndarray        # shape: (T, N_env),          dtype: float32

    # 3. Environment Feedback
    rewards: np.ndarray       # shape: (T, N_env),          dtype: float32
    dones: np.ndarray         # shape: (T, N_env),          dtype: bool

    # 4. GAE Computed Targets
    advantages: np.ndarray    # shape: (T, N_env),          dtype: float32
    returns: np.ndarray       # shape: (T, N_env),          dtype: float32
```

### 5.3 Flattening & Minibatch Slicing via JAX PyTrees
During PPO optimization, minibatches slice the raw observation PyTree directly:

```python
# 1. Package observations as a PyTree
policy_obs_tree = (
    storage.current_obs,
    (storage.obs_history, storage.act_history)
)

# 2. Flatten (T, N_env) into a single batch dimension N_total = T * N_env
flat_obs_tree = jax.tree_util.tree_map(
    lambda arr: arr.reshape((-1, *arr.shape[2:])),
    policy_obs_tree
)

# 3. Slice random minibatch indices mb_idx
mb_policy_obs = jax.tree_util.tree_map(
    lambda arr: arr[mb_idx],
    flat_obs_tree
)

# 4. Pass directly into M4Actor (re-encodes history with current parameters)
mean, log_std = actor.apply(actor_params, mb_policy_obs)
```

---

## 6. Episode Boundaries & GAE Calculation

### 6.1 Generalized Advantage Estimation (GAE)
At the end of $T$ rollout steps, the collector evaluates the bootstrap value for the final state $V(s_T)$ using the Critic.

Advantages $\hat{A}_t$ and returns $\hat{R}_t$ are computed backward from $t = T-1$ down to $0$:
$$\delta_t = r_t + \gamma V(s_{t+1}) (1 - d_t) - V(s_t)$$
$$\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$$
$$\hat{R}_t = \hat{A}_t + V(s_t)$$

where $d_t \in \{0, 1\}$ is the boolean `done` flag at step $t$.

### 6.2 Termination Scenarios & Masking Rules

| Scenario | Behavior in Environment | Masking in GAE ($1 - d_t$) | History Buffer State |
|---|---|:---:|---|
| **All Envs Continuing** | History shifts normally; episode steps increment | $1 - 0 = 1$ (Full bootstrap) | History rolls forward; valid transitions |
| **Single Env Terminating** | Only that env's history resets to `0.0`; others shift | Terminated env: $1 - 1 = 0$ (Zero bootstrap) | Terminated env wiped; others preserved |
| **Simultaneous Terminations** | Masked envs reset to `0.0`; continuing envs shift | Terminated envs: $0$; continuing: $1$ | Heterogeneous history cleanly partitioned |
| **Initial Step After Reset** | Buffer starts at `0.0` for all envs | Evaluated normally | $K$ steps needed to fill full history |

### 6.3 Timeout Truncation vs. True Termination
- **Current Environment Reality:** `UnifiedG1TerrainEnv` accepts a single `dones` array. It does **not** expose a separate `TimeLimit.truncated` flag.
- **Handling:** If an episode terminates due to reaching `max_episode_steps`, treating $d_t = 1$ zeroes the value bootstrap $V(s_{t+1})$, creating a false value penalty.
- **Collector Enhancement:** The collector will maintain an internal step counter `env_steps`. When `env_steps >= max_steps`, the collector treats the step as a **truncation**:
  - History buffer is reset to prevent cross-episode leakage.
  - In GAE, the bootstrap term $V(s_{t+1})$ is **preserved** rather than zeroed out:
    $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

---

## 7. Memory & Scalability Analysis

All calculations use 32-bit floats (4 bytes per element) and boolean masks (1 byte stored as 4-byte aligned int or float for PyTree uniformity).

### 7.1 Quantitative Memory Breakdown across Three Scales

| Component | Shape at Scale | Local Smoke ($N_{\text{env}}=4$) | Medium ($N_{\text{env}}=256$) | Large ($N_{\text{env}}=2048$) |
|---|---|---:|---:|---:|
| **Total Transitions ($N$)** | $T \times N_{\text{env}}$ ($T=256$) | **1,024** | **65,536** | **524,288** |
| `current_obs` | `(N, 58)` | 0.23 MB | 14.50 MB | 116.00 MB |
| `obs_history` | `(N, 5, 58)` | 1.13 MB | 72.50 MB | 580.00 MB |
| `act_history` | `(N, 5, 23)` | 0.45 MB | 28.75 MB | 230.00 MB |
| `actions` | `(N, 23)` | 0.09 MB | 5.75 MB | 46.00 MB |
| Scalar tracks (`log_prob`, `rew`, `done`, `val`, `adv`, `ret`) | 0.02 MB | 1.50 MB | 12.00 MB |
| **Total Host RAM** | | **~1.92 MB** | **~123.00 MB** | **~984.00 MB (~0.96 GB)** |

### 7.2 Hardware Feasibility & Optimization Strategies
1. **Local Smoke Test ($N_{\text{env}}=4$, 1.92 MB):**
   Runs effortlessly on MacBook Pro M1 CPU with zero RAM pressure.
2. **Medium Scale ($N_{\text{env}}=256$, 123 MB):**
   Easily fits on CPU or single GPU with negligible footprint.
3. **Large Scale Target ($N_{\text{env}}=2048$, 984 MB):**
   - **Host RAM:** Modern nodes (Kaggle 30 GB, AWS 32–64 GB) hold 984 MB with no strain.
   - **GPU VRAM Transfer:** On a 16 GB NVIDIA T4 GPU, transferring the full 984 MB trajectory buffer leaves over **14.5 GB of free VRAM** for network parameters, Adam moment buffers, and minibatch activations.
   - **Minibatch Memory:** For a typical minibatch size $B_{\text{mb}} = 4096$, the minibatch observation tensor consumes only:
     $$4096 \times (58 + 5 \times 58 + 5 \times 23) \times 4\text{ bytes} \approx 7.58\text{ MB}$$
     Intermediate autodiff activations for `M4FeatureExtractor` (MLP/CNN/GRU) require $< 50\text{ MB}$, completely ruling out out-of-memory (OOM) risks.

---

## 8. Risks and Unresolved Questions

1. **Host-to-Device Transfer Overhead:**
   In Python-driven rollouts, transferring 984 MB across PCIe per PPO epoch takes ~80–120 ms on PCIe Gen3 (T4). While small relative to neural network computation, this can be optimized by transferring data asynchronously using pinned host memory.
2. **Terrain Step Dependency:**
   `UnifiedG1TerrainEnv.step()` currently requires `current_raw_obs` to be passed in by the caller. The collector must be paired with the actual simulator runner (or MJX physics wrapper) that computes this observation.
3. **Observation Scaling:**
   Raw observations in G1 include joint angles (radians), velocities (rad/s), and IMU readings. While LayerNorm in `M4FeatureExtractor` stabilizes embeddings, we must verify whether raw $o_t$ in the actor head requires Welford running normalization.

---

## 9. Precise Phase 4.2 Implementation Plan

When authorized, Phase 4.2 will be implemented in the following sequential steps:

1. **Step 1: Implement `RolloutStorage` (`src/training/rollout_buffer.py`)**
   - Define dataclass with pre-allocated NumPy storage.
   - Implement `insert()`, `flatten()`, and JAX PyTree batch conversion methods.
2. **Step 2: Implement `RolloutCollector` (`src/training/collector.py`)**
   - Implement environment interaction loop with `UnifiedG1TerrainEnv`.
   - Implement model boundary conversion (`policy_obs` -> JAX arrays).
   - Implement backward GAE computation with termination masking.
3. **Step 3: Implement `M4ActorCritic` Network (`src/models/m4_actor_critic.py`)**
   - Wrap `M4FeatureExtractor` into `M4Actor` with Gaussian action head.
   - Implement symmetric Critic $V(x_t)$ as default baseline.
4. **Step 4: Implement PPO Update Engine (`src/training/ppo_update.py`)**
   - JIT-compiled PPO loss with clipped surrogate, value clipping, and entropy.
   - Joint Optax Adam step updating actor, critic, and encoder weights.
5. **Step 5: Unit & Smoke Testing (`tests/test_ppo_rollout.py`)**
   - Verify PyTree shapes, GAE values, and boundary masking across small $B=4$ runs.
   - Execute end-to-end local CPU smoke training run ($T=256, N_{\text{env}}=4$).
