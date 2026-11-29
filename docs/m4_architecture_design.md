# M4 Architecture Design: Learned History Encoders for Humanoid Locomotion

**Author:** M4 ML Research Engineer  
**Branch:** `feature/m4-setup`  
**Robot:** Unitree G1 (29-DOF Humanoid)  
**Task:** `G1JoystickFlatTerrain` (MuJoCo Playground v0.1.0 / MJX)  
**Deliverable:** Architecture Design & Comparative Specification  

---

## 1. Research Context & Formulation

In partially observable Markov decision processes (POMDPs) for bipedal locomotion, physical parameters such as ground contact geometry, frictional properties ($\mu$), center-of-mass shifts, and motor back-EMF are latent. While baseline policies (M1) observe only the current proprioceptive frame $o_t \in \mathbb{R}^{103}$, temporal history encapsulates the derivative signatures of contact forces, slip velocities, and mechanical compliance.

M4 learns a non-linear temporal mapping:
$$z_t = f_\theta(H_t), \quad z_t \in \mathbb{R}^{d_z}$$
where $H_t = [o_{t-K+1}, \dots, o_t] \in \mathbb{R}^{K \times D_{\text{in}}}$ denotes the causal sequence of the past $K$ timesteps, and $z_t$ is a compact latent representation fed to the policy network alongside $o_t$:
$$a_t \sim \pi_\phi(a_t \mid o_t, z_t)$$

---

## 2. History Length Analysis ($K \in \{4, 8, 16\}$)

The policy operates at **$50\text{ Hz}$** ($\Delta t = 0.02\text{ s} = 20\text{ ms}$).

| History Length $K$ | Time Window | Humanoid Locomotion Relevance | Compute / Memory Impact |
|:---:|:---:|---|---|
| **$K = 4$** | **$80\text{ ms}$** | Captures immediate impact dynamics, instantaneous joint accelerations, and sensor noise filters. Shorter than half of a single leg stance phase ($\sim 180\text{ ms}$). | Minimal parameter count and memory footprint; fastest inference. |
| **$K = 8$** | **$160\text{ ms}$** | **Optimal balance.** Covers approximately one full single-leg support phase. Enables estimation of stance compliance, friction coefficient $\mu$, and forward momentum change. | Moderate compute; sufficient temporal horizon without temporal dilution. |
| **$K = 16$** | **$320\text{ ms}$** | Covers a complete step cycle (touchdown $\to$ mid-stance $\to$ push-off $\to$ swing). Captures full cyclic gait asymmetry and periodic gait cadence. | $2\times$ memory footprint during PPO rollouts; potential gradient attenuation in recurrent models. |

**Recommendation:** Adopt **$K = 8$** ($160\text{ ms}$) as the primary benchmark window, with modular scalability to $K = 4$ and $K = 16$.

---

## 3. Candidate Encoder Architectures

All architectures are designed to accept batched input $H \in \mathbb{R}^{B \times K \times D_{\text{in}}}$ and output $z \in \mathbb{R}^{B \times d_z}$, implemented purely in JAX and Flax Linen.

```
       Input History: (Batch, K, Din)
                      │
     ┌────────────────┼────────────────┐
     ▼                ▼                ▼
┌─────────┐     ┌───────────┐     ┌─────────┐
│   MLP   │     │  1D CNN   │     │   GRU   │
│ Encoder │     │  Encoder  │     │ Encoder │
└────┬────┘     └─────┬─────┘     └────┬────┘
     │                │                │
     └────────────────┼────────────────┘
                      ▼
            Latent Vector: (Batch, dz)
                      │
             LayerNorm Projection
                      ▼
            Policy Fusion: [ot, zt]
```

### 3.1 Architecture 1: Flattened MLP History Encoder (`MLPHistoryEncoder`)
- **Structure:**
  1. Flatten: $\mathbb{R}^{B \times K \times D_{\text{in}}} \to \mathbb{R}^{B \times (K \cdot D_{\text{in}})}$.
  2. Dense Layers: $\text{Dense}(256) \to \text{ELU} \to \text{Dense}(128) \to \text{ELU} \to \text{Dense}(d_z)$.
  3. Output: $\text{LayerNorm}(d_z)$.
- **Temporal Modeling:** Implicitly models relative time positions via input slot indices.
- **Complexity:** $\mathcal{O}(B \cdot K \cdot D_{\text{in}} \cdot W_1)$. Parameter count scales directly with $K$.
- **Advantages:**
  - Extremely fast compilation and inference under `jax.jit`.
  - Non-sequential: parallelizable across all tensor dimensions.
  - No vanishing or exploding gradient dynamics.
- **Limitations:** No weight sharing across time steps; susceptible to overfitting if $K$ is large.

### 3.2 Architecture 2: Temporal 1D Convolutional Encoder (`TemporalCNNEncoder`)
- **Structure:**
  1. Conv1D Layer 1: $\text{kernel\_size}=3$, $\text{stride}=1$, filters $=64$, activation $=$ ELU.
  2. Conv1D Layer 2: $\text{kernel\_size}=3$, $\text{stride}=1$, filters $=64$, activation $=$ ELU.
  3. Global Average Pooling over time or Flattening of remaining temporal channels.
  4. Projection Dense Layer: $\text{Dense}(d_z) \to \text{LayerNorm}(d_z)$.
- **Temporal Modeling:** Hierarchical local feature extractors; translation-equivariant across the temporal receptive field (derivatives, velocities, vibration patterns).
- **Complexity:** $\mathcal{O}(B \cdot K \cdot D_{\text{in}} \cdot C_{\text{conv}} \cdot k_{\text{size}})$. Parameter count is independent of $K$.
- **Advantages:**
  - Strong inductive bias for temporal signals (detecting foot strike transients, slip vibrations).
  - Parameter efficient due to weight sharing.
  - Fast vectorized inference in JAX.
- **Limitations:** Sensitive to kernel size choices for very small $K$ ($K=4$).

### 3.3 Architecture 3: Gated Recurrent Unit Encoder (`GRUHistoryEncoder`)
- **Structure:**
  1. Scan/Loop over $K$ steps with `flax.linen.GRUCell(hidden_dim=64)`.
  2. Sequential state update: $h_\tau = \text{GRUCell}(h_{\tau-1}, o_\tau)$.
  3. Final hidden state extraction: $h_K \in \mathbb{R}^{B \times 64}$.
  4. Projection Dense Layer: $\text{Dense}(d_z) \to \text{LayerNorm}(d_z)$.
- **Temporal Modeling:** Full recurrent Markovian state compression with reset and update gates.
- **Complexity:** $\mathcal{O}(B \cdot K \cdot (D_{\text{in}} \cdot H + H^2))$. Sequential in $K$.
- **Advantages:**
  - Optimal inductive bias for dynamic temporal transitions.
  - Variable-length history support without architectural changes.
- **Limitations:**
  - Sequential dependence limits temporal parallelization.
  - Slower JIT execution on CPU/GPU compared to feedforward architectures.
  - Potential optimization sensitivity in PPO actor-critic training loops.

---

## 4. Latent Embedding Design ($d_z \in \{32, 64, 128\}$)

We evaluate three latent dimensions:
- **$d_z = 32$ (Lightweight):** Highly compact bottleneck. Forces the encoder to discard high-frequency observation noise and isolate low-frequency physical latents (e.g., ground slope and effective friction).
- **$d_z = 64$ (Balanced Standard):** Preserves rich multi-joint dynamics while maintaining an observation-to-latent ratio of $103 : 64 \approx 1.6 : 1$.
- **$d_z = 128$ (Over-parameterized):** $128 > 103$; risks overwhelming the immediate proprioceptive observation during policy input fusion.

### Fusion Formulation
The actor receives:
$$u_t = [o_t, z_t] \in \mathbb{R}^{103 + d_z}$$

**Crucial Normalization Strategy:**  
Because raw observations $o_t$ span varying physical scales ($\text{rad}$, $\text{rad/s}$, $\text{m/s}$), feeding unconstrained latent features $z_t$ can lead to gradient dominance by the encoder. We enforce:
1. **LayerNorm** on $z_t$ prior to concatenation, guaranteeing zero mean and unit variance.
2. An optional learned scaling parameter initialized to small magnitude ($\approx 0.1$) to ensure the initial policy behaves predictably near baseline (M1) behavior before temporal context is fully learned.

---

## 5. Standalone Experimental Design & Recommendation

### Unified Model Interface
All three encoders conform to an identical JAX/Flax Linen contract where environment dimensions ($D_o, D_a$) and temporal length ($K$) are derived dynamically from input tensor shapes or from the environment's `HistoryConfig` (never duplicated in model config):

```python
class BaseHistoryEncoder(nn.Module):
    config: HistoryEncoderConfig  # Contains ONLY model hyperparameters (dz, hidden dims, activation)
    history_config: Optional[HistoryConfig] = None  # Single source of truth from environment

    @nn.compact
    def __call__(
        self,
        observation_history: jax.Array,  # shape: (B, K, Do)
        action_history: Optional[jax.Array] = None,  # shape: (B, K, Da)
    ) -> jax.Array:  # shape: (B, dz)
        ...
```

### Recommendation
1. **Primary Candidate for PPO Integration:** **Temporal 1D CNN Encoder** (`TemporalCNNEncoder`).
   - Reason: Superior inductive bias for contact vibration and foot-strike derivatives, completely independent parameter count with respect to $K$, and superior parallelization compared to GRU.
2. **Lightweight Baseline:** **MLP History Encoder** (`MLPHistoryEncoder`).
   - Reason: Unmatched computational simplicity, minimal JIT compilation latency, and transparent gradient flow.
3. **Exploratory Recurrent Baseline:** **GRU History Encoder** (`GRUHistoryEncoder`).
   - Reason: Evaluates the advantage of gated memory cells under severe non-Markovian friction shifts.
