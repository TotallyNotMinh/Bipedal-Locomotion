# PPO Integration Design Around the Existing M4 Feature Extractor

**Status:** Research & Architecture Specification (Task 3 — Revised)  
**Target Module:** [`src/models/m4_feature_extractor.py`](../src/models/m4_feature_extractor.py)  
**Branch:** `feature/m4-setup`  
**Date:** November 22, 2026  

---

## 1. Executive Summary

This document specifies the integration of the existing `M4FeatureExtractor` into a future Proximal Policy Optimization (PPO) Actor architecture.

In accordance with project constraints:
- **`M4FeatureExtractor` is already implemented and verified** (all 115 repository tests passing). It will **not** be redesigned, modified, or duplicated.
- No Actor, Critic, or PPO training code is implemented in this phase.
- The design strictly preserves the modularity of M1 (Markov baseline), M2 (capacity control), M3 (raw stacked history), and M4 (learned history encoder).

> [!CAUTION]
> **Critical Architectural Clarification on Privileged Critic State:**  
> A 216-dimensional privileged observation exists in the upstream `google-deepmind/mujoco_playground` (`G1JoystickFlatTerrain`). However, an audit of the custom `UnifiedG1TerrainEnv` reveals that **no privileged observation is currently exposed or implemented** in this repository. Therefore, **asymmetric Critic support is marked as NOT AVAILABLE / UNVERIFIED** for the custom environment. The default architecture must use a **symmetric Critic**, unless the environment is explicitly extended in a future phase.

---

## 2. Existing Public API of `M4FeatureExtractor`

### 2.1 Module Definition
```python
class M4FeatureExtractor(nn.Module):
    architecture: str = "mlp"                       # "mlp", "temporal_cnn", "gru"
    config: Optional[HistoryEncoderConfig] = None   # Hyperparameters (embedding_dim, layers)
    history_config: Optional[HistoryConfig] = None  # Environment settings (include_actions)
```

### 2.2 Public Methods
1. **`setup()`**:
   Dynamically instantiates `self.encoder = create_history_encoder(...)`. All encoder parameters reside under `params["encoder"]`.
2. **`encode_history(observation_history, action_history=None) -> z_t`**:
   Extracts learned temporal representation $z_t \in \mathbb{R}^{B \times 64}$.
3. **`fuse(current_obs, embedding) -> x_t`**:
   Concatenates current observation $o_t$ and embedding $z_t$ along the feature axis to yield $x_t = [o_t, z_t] \in \mathbb{R}^{B \times 122}$.
4. **`__call__(current_obs, structured_history=None, action_history=None, return_embedding=False) -> x_t | (x_t, z_t)`**:
   Accepts:
   - Packed environment tuple: `extractor((current_obs, (obs_history, act_history)))`
   - Unpacked environment tuple: `extractor(current_obs, (obs_history, act_history))`
   - Explicit 3-argument call: `extractor(current_obs, obs_history, act_history)`
   Returns fused actor-ready features $x_t$.

---

## 3. Data Contracts & Parameter Management

### 3.1 Dimension Contracts for Verified Custom Environment
- Current observation $o_t$: `(B, 58)`
- Observation history $o_{t-K:t-1}$: `(B, 5, 58)`
- Action history $a_{t-K:t-1}$: `(B, 5, 23)`
- History embedding $z_t$: `(B, 64)`
- **Fused actor-ready features $x_t$**: `(B, 122)`

### 3.2 Flax/JAX Parameter Hierarchy & Joint Optimization
When `M4FeatureExtractor` is integrated as a submodule within a PPO Actor (`M4Actor`), Flax Linen composes the parameter dictionary automatically:

```
actor_params:
├── extractor:
│   └── encoder:
│       ├── Dense_0 / Conv_0 / GRUCell_0: { "kernel": ..., "bias": ... }
│       ├── Dense_1 / Conv_1:            { "kernel": ..., "bias": ... }
│       ├── Dense_projection:            { "kernel": ..., "bias": ... }
│       └── LayerNorm_0:                 { "scale": ..., "bias": ... }
└── policy_head:
    ├── Dense_0: { "kernel": (122, 256), "bias": (256,) }
    ├── Dense_1: { "kernel": (256, 256), "bias": (256,) }
    ├── mean:    { "kernel": (256, 23),  "bias": (23,) }
    └── log_std: (23,)
```

#### Joint Differentiation & Updates
In PPO, the policy gradient objective is:
$$\mathcal{L}_{\text{clip}}(\theta) = -\hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right] - c_e \mathcal{H}(\pi_\theta)$$
where:
$$\pi_\theta(a_t \mid o_t, \mathcal{H}_t) = \mathcal{N}\left( \mu_\theta(x_t), \, \text{diag}(\sigma_\theta^2) \right), \quad x_t = \text{M4FeatureExtractor}_\theta(o_t, \mathcal{H}_t)$$

The reverse-mode automatic differentiation $\nabla_\theta \mathcal{L}_{\text{clip}}$ computes gradients jointly through:
$$\frac{\partial \mathcal{L}}{\partial \theta_{\text{encoder}}} = \frac{\partial \mathcal{L}}{\partial \pi} \cdot \frac{\partial \pi}{\partial x_t} \cdot \frac{\partial x_t}{\partial z_t} \cdot \frac{\partial z_t}{\partial \theta_{\text{encoder}}}$$
Because all parameters reside in a single `TrainState`, Optax applies Adam momentum and updates both the encoder weights and policy head weights simultaneously in a single optimizer step.

---

## 4. Rollout Collection & Minibatch Update Pipeline

### 4.1 Rollout Collection Phase
During environment rollout collection across $N_{\text{env}}$ parallel environments for $T$ timesteps:
1. At step $t$, `UnifiedG1TerrainEnv.step()` returns:
   `policy_obs = (current_obs, (obs_history, act_history))`
2. The Actor network evaluates `policy_obs` directly via `actor.apply(actor_params, policy_obs)` to sample actions $a_t \sim \pi_\theta(\cdot \mid policy\_obs)$ and compute $\log \pi_\theta(a_t \mid policy\_obs)$.
3. **Rollout Buffer Storage:**
   The rollout buffer stores `policy_obs` as a nested PyTree:
   - `buffer["obs"]`: shape `(T, N_env, 58)`
   - `buffer["obs_history"]`: shape `(T, N_env, 5, 58)`
   - `buffer["act_history"]`: shape `(T, N_env, 5, 23)`
   - `buffer["actions"]`: shape `(T, N_env, 23)`
   - `buffer["log_probs"]`: shape `(T, N_env)`
   - `buffer["values"]`: shape `(T, N_env)`
   - `buffer["advantages"]`: shape `(T, N_env)`
   - `buffer["returns"]`: shape `(T, N_env)`

### 4.2 Minibatch Reconstruction Phase (Why History Must Be Stored)
PPO executes $K_{\text{epoch}}$ epochs over the collected rollouts using minibatches of size $B_{\text{mb}}$.

> [!IMPORTANT]
> **End-to-End Encoder Training Requires Raw History in Minibatches:**  
> If one were to cache only the embedding $z_t$ during rollout collection, the encoder parameters would be cut off from gradient backpropagation during PPO update epochs. To optimize the encoder parameters $\theta_{\text{encoder}}$ via the PPO surrogate loss, minibatches must slice the raw history tensors and re-encode them during each PPO epoch:
> ```python
> # 1. Flatten rollout buffer along (T, N_env) -> N_total = T * N_env
> flat_policy_obs = jax.tree_util.tree_map(
>     lambda x: x.reshape((-1, *x.shape[2:])),
>     rollout_policy_obs
> )
> # 2. Slice minibatch indices
> mb_policy_obs = jax.tree_util.tree_map(lambda x: x[mb_indices], flat_policy_obs)
> # 3. Re-evaluate actor under updated actor_params
> new_log_probs, entropy = actor.apply(actor_params, mb_policy_obs, method=actor.evaluate_action, actions=mb_actions)
> ```

### 4.3 Detailed Rollout Memory Footprint Analysis
For a standard high-throughput JAX rollout configuration ($T = 256$ steps, $N_{\text{env}} = 2048$ parallel agents, total transitions $N_{\text{total}} = 524,288$):

#### Explicitly Included Tensors (32-bit float = 4 bytes/element)
| Tensor Name | Shape | Element Count | Memory (MB) |
|---|---|---:|---:|
| `current_obs` | `(524288, 58)` | 30,408,704 | 121.63 MB |
| `obs_history` | `(524288, 5, 58)` | 152,043,520 | 608.17 MB |
| `act_history` | `(524288, 5, 23)` | 60,293,120 | 241.17 MB |
| `actions` | `(524288, 23)` | 12,058,624 | 48.23 MB |
| `log_probs` | `(524288,)` | 524,288 | 2.10 MB |
| `values` | `(524288,)` | 524,288 | 2.10 MB |
| `advantages` | `(524288,)` | 524,288 | 2.10 MB |
| `returns` | `(524288,)` | 524,288 | 2.10 MB |
| **Total Included Memory** | | **256,901,120 elements** | **~1,027.60 MB (1.03 GB)** |

#### Explicitly Excluded Components
- **Privileged Critic State:** NOT stored because it is not exposed by `UnifiedG1TerrainEnv`.
- **MuJoCo Simulator Physics State:** Internal simulator structures (`data.qpos`, `data.qvel`, contacts, Jacobian matrices) are kept inside the simulator environment and not stored in the PPO trajectory buffer.
- **Intermediate Network Activations:** Activations from encoder layers (Conv/GRU/Dense) are computed on-the-fly and discarded, recomputed as needed during minibatch autodiff.
- **Rewards / Dones:** Handled during Generalized Advantage Estimation (GAE) calculation and discounted directly into `advantages` and `returns`.

---

## 5. Architectural Interchangeability: MLP, Temporal CNN, GRU

Because `M4FeatureExtractor` hides the underlying encoder architecture behind a unified interface, the PPO Actor is completely agnostic to whether MLP, Temporal CNN, or GRU is selected:

```
                      ┌─ MLPHistoryEncoder ─────┐
(obs_h, act_h) ─────> ├─ TemporalCNNEncoder ────┼──> z_t (64) ──┐
                      └─ GRUHistoryEncoder ─────┘               │
                                                                ▼
current_obs (58) ──────────────────────────────────────────> [Concatenation] ──> x_t (122) ──> Policy MLP
```

- **Output Invariant:** For all three encoders, $z_t \in \mathbb{R}^{B \times 64} \implies x_t \in \mathbb{R}^{B \times 122}$.
- **Switching Encoder:** Changing `architecture="mlp"` to `"temporal_cnn"` or `"gru"` in `HistoryEncoderConfig` requires **zero changes** to the PPO Actor network or training loop.
- **Topology Invariant:** The downstream policy head is identical: $122 \to 256 \to 256 \to 23$.

---

## 6. Critic Architecture & Multi-Model Support

### 6.1 Audit of Custom Environment vs. Upstream Playground
A detailed audit of the repository code reveals important differences:

| Capability | Upstream `G1JoystickFlatTerrain` | Custom `UnifiedG1TerrainEnv` |
|---|---|---|
| **Actor Observation** | $D_o = 103$ | $D_o = 58$ (`self.obs_dim`) |
| **Action Dimension** | $D_a = 29$ | $D_a = 23$ (`self.action_dim`) |
| **Privileged State** | Exists in `state.info["privileged_obs"]` ($D_s = 216$) | **NOT IMPLEMENTED / NOT EXPOSED** |
| **`reset()` Return** | Returns `mjx.State` | Returns `policy_obs` (`format_policy_input()`) |
| **`step()` Return** | Returns `mjx.State` | Returns `policy_obs, info` |
| **`info` Dictionary** | Contains ground-truth contacts, velocities, privileged obs | Contains only `events`, `friction`, `episode_steps` |

### 6.2 Critic Design: Symmetric Baseline (Default)
Because `UnifiedG1TerrainEnv` does not provide privileged critic observations, **the default Critic design must be symmetric**:
- **Symmetric Critic:** $V_\psi(x_t)$ evaluates the same actor-ready feature vector $x_t \in \mathbb{R}^{B \times D_{\text{feat}}}$ (or $o_t$):
  - For M1/M2: $V_\psi(o_t)$ where $o_t \in \mathbb{R}^{B \times 58}$.
  - For M3: $V_\psi([o_t, \text{flatten}(H_t)])$ where input is in $\mathbb{R}^{B \times 463}$.
  - For M4: $V_\psi([o_t, z_t])$ where input is in $\mathbb{R}^{B \times 122}$, or an independent value head sharing the M4 feature extractor.

### 6.3 Requirements for Future Asymmetric Critic Support
If the research team decides to adopt an asymmetric Critic in future phases, the following environment modifications to `src/envs/g1_terrain_env.py` would be strictly required:
1. **Define Privileged State Construction:** Implement a method `_get_privileged_obs()` that extracts ground-truth simulator states from the physics model (e.g. true base linear velocity without noise, ground-truth terrain height scan grid under/ahead of the feet, external disturbance forces, foot contact forces).
2. **Expose Privileged State in `reset()` and `step()`:** Modify `reset()` to return `(policy_obs, privileged_obs)` and `step()` to return `(policy_obs, privileged_obs), reward, done, info` (or attach `privileged_obs` into `info["privileged_obs"]`).
3. **Formalize Privileged Dimension:** Establish and document the exact dimension $D_s$ rather than assuming the upstream 216-dim structure.

### 6.4 Multi-Model Feature Routing (M1–M4)
Without modifying `M4FeatureExtractor`, feature routing across the four model configurations is cleanly partitioned:

| Model ID | Environment Output | Feature Preprocessor | Feature Dim $D_{\text{feat}}$ | Actor Head Architecture | Default Symmetric Critic |
|---|---|---|:---:|---|---|
| **M1** (Baseline) | `current_obs` | Identity Pass-Through | $58$ | $58 \to 256 \to 256 \to 23$ | $V(o_t): 58 \to 256 \to 256 \to 1$ |
| **M2** (Capacity Control) | `current_obs` | Identity Pass-Through | $58$ | $58 \to 512 \to 512 \to 256 \to 23$ | $V(o_t): 58 \to 512 \to 512 \to 1$ |
| **M3** (Raw Stacked) | `concat([obs, hist])` | Identity Pass-Through | $463$ | $463 \to 256 \to 256 \to 23$ | $V(x_t): 463 \to 256 \to 256 \to 1$ |
| **M4** (Learned Encoder) | `(obs, (obs_h, act_h))` | `M4FeatureExtractor` | $122$ | $122 \to 256 \to 256 \to 23$ | $V(x_t): 122 \to 256 \to 256 \to 1$ |

---

## 7. Conclusion

1. **`M4FeatureExtractor` is 100% Preserved:** The module in `src/models/m4_feature_extractor.py` remains unchanged, handling input parsing, encoding, and concatenation.
2. **Critic Design Grounded in Reality:** Asymmetric Critic is marked **NOT AVAILABLE** in `UnifiedG1TerrainEnv`. A symmetric Critic is established as the default baseline.
3. **Rollout Memory Quantified:** Full tensor breakdown confirms ~1.03 GB memory requirement for 524k transitions, detailing all included and excluded components.
