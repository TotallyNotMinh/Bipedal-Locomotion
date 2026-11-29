# M4 Architecture Comparison & Recommendation

**Author:** M4 ML Research Engineer  
**Branch:** `feature/m4-setup`  
**Date:** November 2026  
**Document Purpose:** Comparative analysis and reasoned recommendation for the M4 Learned History Encoder.  

---

## 1. Architectural Comparison Matrix

| Evaluation Criterion | MLP History Encoder (`MLPHistoryEncoder`) | Temporal 1D CNN (`TemporalCNNEncoder`) | GRU History Encoder (`GRUHistoryEncoder`) |
|---|---|---|---|
| **Temporal Modeling Capability** | Positional slot alignment (no weight sharing across time steps). Treats time slots as distinct feature channels. | **Local temporal translation equivariance.** Hierarchically extracts derivative signatures, vibration frequency, and contact impact shocks. | **Continuous recursive memory.** Gated hidden state integration over sequential timesteps. |
| **Parameter Footprint ($K=8, d_z=64$)** | High ($252,480$ parameters). Scales linearly with history length $K$ ($\approx 463\text{k}$ at $K=16$). | **Compact ($36,480$ parameters).** Strictly invariant to history length $K$. | **Compact ($36,608$ parameters).** Strictly invariant to history length $K$. |
| **Single-Step Latency ($B=1$, CPU)** | **$23.1\ \mu\text{s}$** | **$27.2\ \mu\text{s}$** | **$43.8\ \mu\text{s}$** |
| **Batched Throughput ($B=2048$, CPU)** | $492,406\text{ samples/s}$ ($4.16\text{ ms}$) | $342,909\text{ samples/s}$ ($5.97\text{ ms}$) | $265,554\text{ samples/s}$ ($7.71\text{ ms}$) |
| **JAX Transformation Compatibility** | Full (`jit`, `vmap`, autodiff). Simplest XLA graph compilation. | Full (`jit`, `vmap`, autodiff). Highly optimized parallel tensor operations. | Full (`jit`, `vmap`, autodiff). Sequential dependency inside time loop. |
| **Implementation Complexity** | Minimal. Straightforward dense feedforward layers. | Low-to-Moderate. 1D convolutions with temporal pooling. | Moderate. Recurrent cell execution across sequential carry states. |
| **Potential for Humanoid Locomotion** | Strong baseline; risk of overfitting on fixed time offsets; parameter hungry. | **High.** Captures physical derivatives (joint accelerations, jerk, ground slip phase) efficiently. | Moderate-to-High. Adaptive memory gates, but may suffer optimization lag during early PPO exploration. |

---

## 2. In-Depth Comparative Discussion

### 2.1 Which architecture is the best initial M4 candidate?
**Recommendation: Temporal 1D CNN (`TemporalCNNEncoder`).**
- **Reasoning:** Humanoid walking dynamics are fundamentally continuous and governed by differential equations (accelerations, rates of change of ground contact reaction forces, joint torques). A 1D convolutional kernel sliding across time functions as a learnable bank of finite-difference derivative and frequency filters.
- **Capacity Control:** At $K=8$, the Temporal CNN requires only **$36,480$ parameters**—nearly $7\times$ fewer than the MLP ($252,480$)—preventing the history encoder from dominating the actor network's capacity.
- **History Length Flexibility:** In future ablations testing $K=4$ vs $K=16$, the Temporal CNN's weights remain invariant to $K$, allowing direct capacity-controlled comparisons without altering model size.

### 2.2 Which architecture is the best lightweight option?
**Answer: MLP History Encoder (`MLPHistoryEncoder`).**
- For very short history windows ($K=4$, $80\text{ ms}$), the MLP requires $147\text{k}$ parameters and executes in just **$23.1\ \mu\text{s}$** per step on CPU. It offers the fastest warm-up JIT compilation and the simplest gradient flow. It serves as an unconstrained upper-bound capacity benchmark against M3 (raw history stacking).

### 2.3 Which architecture is the most expressive?
**Answer: GRU History Encoder (`GRUHistoryEncoder`).**
- The GRU offers the most expressive non-linear gating mechanism, capable of selectively resetting or preserving latent representations across variable-duration perturbations. However, sequential recurrence incurs $1.8\times$ higher inference latency on CPU ($43.8\ \mu\text{s}$ vs $23.1\ \mu\text{s}$) and presents potential optimization challenges in actor-critic policy gradient updates.

---

## 3. Implementation Risks & Mitigation Strategies

1. **Latent Representation Dominance:**
   - *Risk:* If unconstrained, the latent embedding $z_t \in \mathbb{R}^{d_z}$ may dominate the actor MLP input layer relative to raw proprioception $o_t \in \mathbb{R}^{103}$.
   - *Mitigation:* Layer normalization (`nn.LayerNorm`) is integrated directly onto the output layer of all three encoder architectures, standardizing latent feature scales to zero mean and unit variance.
2. **Early Policy Instability in PPO:**
   - *Risk:* At initialization, an untrained encoder outputs changing latent features that destabilize early policy exploration.
   - *Mitigation:* The encoder output projection is initialized with standard variance scaling; when fusing with the policy, an optional zero-initialized or small-scale gain ($\gamma \approx 0.1$) can be applied during initial PPO warmup.
3. **Observation-Action Duplication:**
   - *Risk:* If both observation history and action history are concatenated, the 29-dimensional `last_act` feature is duplicated across channels.
   - *Mitigation:* The encoder interface modularly supports both Alternative A (observation-only history, $D_{\text{in}} = 103$) and Alternative B (paired history, $D_{\text{in}} = 132$). Alternative A is recommended as the default.

---

## 4. Pre-Integration Checklist for Shared Pipeline

Before integrating M4 into the shared PPO training pipeline with M1, M2, and M3 developers, the following decisions must be aligned:
- [x] **Input Tensor Contract Frozen:** $H_o \in \mathbb{R}^{B \times K \times 103}$ with optional $H_a \in \mathbb{R}^{B \times K \times 29}$.
- [x] **Embedding Dimension Frozen:** $d_z = 64$ selected as default, with $d_z = 32$ as lightweight alternative.
- [x] **Default History Length Frozen:** $K = 8$ ($160\text{ ms}$ temporal context at $50\text{ Hz}$).
- [ ] **Actor Policy Fusion Interface:** Agree on actor input shape $(B, 103 + 64) = (B, 167)$.
- [ ] **Critic Architecture Contract:** Agree whether critic receives privileged state $s_t \in \mathbb{R}^{216}$ directly or fused $[s_t, z_t]$.
- [ ] **Shared History Buffer Modernization:** Coordinate transitioning `src/envs/history_wrapper.py` from NumPy to functional JAX for GPU-vectorized PPO rollouts.

*Note: Relative locomotion performance between M1, M2, M3, and M4 can only be determined through full reinforcement learning experiments. No claims of walking stability or adaptation are made prior to PPO training.*
