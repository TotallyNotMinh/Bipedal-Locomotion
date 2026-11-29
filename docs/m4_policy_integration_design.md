# M4 Policy Integration Audit & Architectural Design

**Phase:** 3.1 — Policy Integration Audit & Design  
**Author:** M4 ML Research Engineer  
**Branch:** `feature/m4-setup`  
**Date:** November 2026  
**Status:** Audit Complete — Ready for Review  

---

## 1. Current Repository Architecture & File References

An audit of the codebase reveals that the repository currently contains environment, terrain, curriculum, and M4 history encoder modules, but **does not contain any existing policy network, critic network, or PPO training implementation**.

### Verified Repository Map
- **Environment & Terrain:**
  - [`src/envs/g1_terrain_env.py`](../src/envs/g1_terrain_env.py): `UnifiedG1TerrainEnv`, `G1EnvConfig`. Bookkeeping vector environment wrapper. Hardcodes `obs_dim = 58`, `action_dim = 23`, `history_length = 5`. Expects `actions`, `current_raw_obs`, and `dones` from an external driver.
  - [`src/envs/history_wrapper.py`](../src/envs/history_wrapper.py): `HistoryConfig`, `HistoryBuffer`, `format_policy_input()`. Manages rolling history buffers in NumPy.
  - [`src/envs/curriculum.py`](../src/envs/curriculum.py): `TerrainCurriculum`. Manages sequential stage promotion and prerequisite health checks.
  - [`src/envs/terrain.py`](../src/envs/terrain.py): Procedural singular terrain generators (Levels 0–4).
  - [`src/envs/terrain_utils.py`](../src/envs/terrain_utils.py): MuJoCo `<hfield>` binary export and MJCF patching.
- **M4 History Encoders:**
  - [`src/models/history_encoders/config.py`](../src/models/history_encoders/config.py): `HistoryEncoderConfig`. Contains only model hyperparameters (`embedding_dim`, `mlp_hidden_dims`, `conv_channels`, `conv_kernel_size`, `gru_hidden_dim`, `activation`, `use_layer_norm`).
  - [`src/models/history_encoders/base.py`](../src/models/history_encoders/base.py): `BaseHistoryEncoder`. Prepares input dynamically from shapes and `HistoryConfig`.
  - [`src/models/history_encoders/mlp_encoder.py`](../src/models/history_encoders/mlp_encoder.py): `MLPHistoryEncoder`.
  - [`src/models/history_encoders/temporal_cnn.py`](../src/models/history_encoders/temporal_cnn.py): `TemporalCNNEncoder`.
  - [`src/models/history_encoders/gru_encoder.py`](../src/models/history_encoders/gru_encoder.py): `GRUHistoryEncoder`.
  - [`src/models/history_encoders/__init__.py`](../src/models/history_encoders/__init__.py): Factory function `create_history_encoder` and `count_parameters`.
- **Scripts:**
  - [`scripts/train_kaggle.py`](../scripts/train_kaggle.py): Entrypoint skeleton. Instantiates `UnifiedG1TerrainEnv`, exports heightfield binary, calls `env.reset()`, and prints `"Ready for PPO rollouts and policy training!"`. No training loop or policy execution exists.

---

## 2. Existing Policy and Training Implementation Status

### 2.1 Policy / Actor / Critic Implementation
- **Status: Completely Unimplemented.**
- There are no Flax Linen or JAX modules for an Actor, Critic, Policy Value network, or Gaussian distribution head in `src/`.
- Neither `src/training/` nor `src/models/` (outside our isolated `history_encoders/`) contains any policy definitions.

### 2.2 Representation of M1, M2, and M3
In [`src/envs/history_wrapper.py:94-114`](../src/envs/history_wrapper.py#L94-L114), the representations are defined only as output formatting shapes in `format_policy_input`:
- **M1:** Returns `current_obs` (intended for standard MLP policy).
- **M2:** Returns `current_obs` (intended for capacity-matched larger MLP policy).
- **M3:** Returns `jnp.concatenate([current_obs, history_buffer.get_stacked_history()], axis=-1)` (flattened history vector).
- **M4:** Returns `(current_obs, (obs_history, act_history))` (structured observation and history tuple).

### 2.3 Training Pipeline & Parameter Initialization
- No training loop, loss calculation (clipped surrogate loss, value loss, entropy bonus), advantage computation (GAE), or Optax optimizer exists in the repository.
- Upstream Brax PPO (`brax.training.agents.ppo`) or custom JAX PPO has not yet been integrated.

### 2.4 Placement of M4 Policy Adapter
An adapter module should be placed in:
`src/models/m4_policy.py` (or `src/models/actor_critic.py`)
This adapter wraps the selected `BaseHistoryEncoder` and an Actor MLP, accepting structured inputs `(o_t, H_t)` and exposing a clean unified interface.

---

## 3. M4 Data-Flow Trace & Contract

### 3.1 Complete Data Path
```text
┌────────────────────────────────────────────────────────┐
│ UnifiedG1TerrainEnv (or Upstream Playground Env)       │
│  - Step / Reset                                        │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│ format_policy_input("M4", current_raw_obs, buffer)     │
│  - Returns: (o_t, (H_o, H_a))                          │
└──────────────┬───────────────────────────┬─────────────┘
               │                           │
               │ o_t (Current Obs)         │ (H_o, H_a) (Structured History)
               │                           ▼
               │              ┌──────────────────────────┐
               │              │ BaseHistoryEncoder       │
               │              │ (MLP / Conv1D / GRU)     │
               │              └────────────┬─────────────┘
               │                           │
               │                           ▼ z_t (Embedding, dz)
               ▼                           ▼
┌────────────────────────────────────────────────────────┐
│ Policy Input Fusion: x_t = [o_t, LayerNorm(z_t)]       │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│ M4 Actor MLP (Flax Linen)                              │
│  - Dense Layers (e.g. 512 -> 256 -> 128)               │
│  - Action Distribution: Normal(mean(x_t), log_std)     │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼ a_t (Sampled Action)
```

### 3.2 Dimensionality Contexts: Custom Environment vs. Upstream Playground

Our refactored M4 encoder dynamically supports both environments because zero dimensions are hardcoded:

| Dimension Property | Custom `UnifiedG1TerrainEnv` | Upstream `G1JoystickFlatTerrain` |
|---|:---:|:---:|
| **Observation Dim ($D_o$)** | $58$ | $103$ |
| **Action Dim ($D_a$)** | $23$ | $29$ |
| **History Length ($K$)** | $5$ (from `G1EnvConfig`) | $8$ (from Phase 2 design) |
| **Current Obs ($o_t$)** | $(B, 58)$ | $(B, 103)$ |
| **Observation History ($H_o$)** | $(B, 5, 58)$ | $(B, 8, 103)$ |
| **Action History ($H_a$)** | $(B, 5, 23)$ | $(B, 8, 29)$ |
| **Latent Embedding ($z_t$)** | $(B, d_z)$ (e.g., $d_z = 64$) | $(B, d_z)$ (e.g., $d_z = 64$) |
| **Fused Actor Input ($x_t$)** | $(B, 58 + 64) = \mathbf{(B, 122)}$ | $(B, 103 + 64) = \mathbf{(B, 167)}$ |

---

## 4. Proposed Policy Architecture & Interfaces

### 4.1 Modular Actor Module with History Fusion (`M4ActorModule`)
We design a clean Flax Linen actor module that encapsulates the history encoder and policy head:

```python
class M4ActorModule(nn.Module):
    """M4 Actor Network fusing current observation with learned history embedding."""
    encoder: BaseHistoryEncoder
    action_dim: int
    actor_hidden_dims: Tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"

    @nn.compact
    def __call__(
        self,
        current_obs: jax.Array,  # (B, Do)
        observation_history: jax.Array,  # (B, K, Do)
        action_history: Optional[jax.Array] = None,  # (B, K, Da)
    ) -> Tuple[jax.Array, jax.Array]:
        # 1. Compute latent temporal embedding z_t: (B, dz)
        z_t = self.encoder(observation_history, action_history)

        # 2. Fuse current observation with latent temporal context: (B, Do + dz)
        fused_input = jnp.concatenate([current_obs, z_t], axis=-1)

        # 3. Propagate through Actor MLP
        act_fn = get_activation_fn(self.activation)
        x = fused_input
        for h_dim in self.actor_hidden_dims:
            x = nn.Dense(features=h_dim)(x)
            x = act_fn(x)

        # 4. Action Distribution Parameters
        action_mean = nn.Dense(features=self.action_dim)(x)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))

        return action_mean, log_std
```

### 4.2 Clean Unified Wrapper Supporting M1–M4
To preserve M1, M2, and M3 behavior while integrating M4, a unified policy interface can branch on `model_id`:
- **If `model_id in ("M1", "M2", "M3")`:** Receives a single flat array $x_t \in \mathbb{R}^{B \times D_{\text{flat}}}$ and passes it directly through the Actor MLP.
  - M1: $x_t = o_t$
  - M2: $x_t = o_t$ (larger MLP)
  - M3: $x_t = [o_t, \text{flatten}(H_t)]$
- **If `model_id == "M4"`:** Receives $(o_t, (H_o, H_a))$, passes $(H_o, H_a)$ through the history encoder, and fuses $[o_t, z_t]$ before the Actor MLP.

---

## 5. Critic Separation Strategy (Preventing Information Leakage)

1. **Privileged State Isolation:**
   - In `G1JoystickFlatTerrain`, the privileged critic state is **216 dimensions** (including ground contact forces, true unnoised velocities, foot air-time, and friction coefficients).
   - **Strict Rule:** The actor's history encoder **must never receive** any component of the privileged critic state.
2. **Asymmetric Critic Architecture:**
   - The Critic evaluates state values using:
     $$V_\psi(s_t), \quad s_t \in \mathbb{R}^{B \times 216}$$
   - The Critic does **not** need the history embedding $z_t$, because $s_t$ already provides direct physical ground truth for the latent contact dynamics that $z_t$ is attempting to infer.
   - This keeps the Critic architecture **identical across M1, M2, M3, and M4**, ensuring that value estimation quality is controlled across experimental comparisons.

---

## 6. JAX / Flax Compatibility & Transformation Guarantees

1. **`jax.jit`:** Both the encoder and policy head are stateless functional Linen modules. Static shapes $(B, D_o)$ and $(B, K, D_o)$ compile into an optimized single XLA graph.
2. **`jax.vmap`:** Automatic vectorization over parallel environments without manual looping.
3. **End-to-End Gradient Flow:**
   During PPO policy loss backpropagation:
   $$\nabla_\theta \mathcal{L}_{\text{PPO}} = \frac{\partial \mathcal{L}_{\text{PPO}}}{\partial a} \cdot \frac{\partial a}{\partial x_t} \cdot \frac{\partial x_t}{\partial z_t} \cdot \frac{\partial z_t}{\partial \theta}$$
   Gradients flow seamlessly from the action distribution parameters through the fused vector into the history encoder parameters $\theta$.

---

## 7. Integration Risks & Unresolved Questions

1. **NumPy to JAX Buffer Migration:**
   - `src/envs/history_wrapper.py:HistoryBuffer` is currently NumPy-based.
   - For vectorized GPU rollouts, trajectory collection must be implemented in functional JAX (`jax.Array`) to avoid CPU-GPU device transfer bottlenecks.
2. **Observation Dimension Standardization:**
   - Custom `UnifiedG1TerrainEnv` uses $D_o = 58, D_a = 23, K = 5$.
   - Upstream `G1JoystickFlatTerrain` uses $D_o = 103, D_a = 29, K = 8$.
   - *Resolution:* M4's dynamic shape derivation insulates our code from this choice. However, the team must decide which physics environment is used for baseline benchmarking.
3. **Trajectory Buffer Storage:**
   - In PPO rollouts, storing full history $H_t \in \mathbb{R}^{B \times K \times D_o}$ at every step requires $K\times$ more memory than storing $o_t$.
   - *Optimization:* The rollout buffer can store only $o_t$ and reconstruct $H_t$ via strided slicing during minibatch updates, saving significant GPU memory.

---

## 8. Precise Implementation Plan for Phase 3.2

```text
Step 1: Implement Standalone M4 Actor Module (`src/models/m4_policy.py`)
  ├── Fuses current observation o_t with BaseHistoryEncoder output z_t
  ├── Implements Gaussian action distribution head (mean, log_std)
  └── Evaluates parameter initialization under pure JAX/Flax

Step 2: Implement Unified Policy Wrapper (`src/models/actor_critic.py`)
  ├── Unifies M1, M2, M3, and M4 input contracts
  └── Implements Asymmetric Critic Module accepting privileged state s_t (216-dim)

Step 3: Verification Unit Tests (`tests/test_m4_policy.py`)
  ├── Test forward pass with MLP, Temporal CNN, and GRU encoders
  ├── Test JIT compilation and VMAP vectorization
  ├── Test gradient flow through policy and history encoder simultaneously
  └── Verify strict critic/privileged state isolation

Step 4: Team Interface Sign-off
  └── Share integration contract with M1/M2/M3 developers prior to PPO trainer integration
```

---

*Phase 3.1 Design complete. No implementation files or shared configurations were modified. Standing by for Phase 3.2 approval.*
