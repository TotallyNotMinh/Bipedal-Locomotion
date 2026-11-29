# M4 Feature Integration Report (Phase 3.2)

**Branch:** `feature/m4-setup`  
**Date:** November 22, 2026  
**Status:** Completed & Fully Verified (104/104 repository unit tests passing)

---

## 1. Executive Summary

In Phase 3.2, we implemented the M4 feature extraction and fusion module (`M4FeatureExtractor`) in Flax Linen under `src/models/m4_feature_extractor.py`.

The module implements the exact causal fusion pipeline:
$$\left(o_t, \mathcal{H}_t\right) \xrightarrow{\text{M4 Encoder}} z_t \xrightarrow{\text{Concatenation}} x_t = [o_t, z_t]$$

Strict scope boundaries were maintained:
- **No speculative Actor/Critic/PPO scaffolding** was invented.
- **No privileged state contracts** were assumed or accessed.
- **Zero hardcoded environment dimensions**: all tensor dimensions, batch shapes, and history lengths are derived dynamically from input tensors and `HistoryConfig`.
- **Zero changes** to protected environment, wrapper, or curriculum files.

---

## 2. Implemented Architecture & Module Design

### 2.1 File Structure
```
src/models/
├── __init__.py                     # Package exports: M4FeatureExtractor, create_m4_feature_extractor, encoders
├── m4_feature_extractor.py         # M4FeatureExtractor Flax module & factory
└── history_encoders/
    ├── __init__.py                 # Factory create_history_encoder, parameter counter
    ├── base.py                     # BaseHistoryEncoder with dynamic shape handling
    ├── config.py                   # HistoryEncoderConfig (architecture hyperparameters only)
    ├── mlp_encoder.py              # MLPHistoryEncoder
    ├── temporal_cnn.py             # TemporalCNNEncoder
    └── gru_encoder.py              # GRUHistoryEncoder
```

### 2.2 Class Interface: `M4FeatureExtractor`
```python
class M4FeatureExtractor(nn.Module):
    architecture: str = "mlp"                       # "mlp", "temporal_cnn", "gru"
    config: Optional[HistoryEncoderConfig] = None   # Model hyperparameters
    history_config: Optional[HistoryConfig] = None  # Environment configuration
```

### 2.3 Input Signatures Supported
The module supports multiple flexible calling styles to ensure seamless interoperation with both existing environment wrappers and future policy networks:

1. **Environment Output Tuple (Packed):**
   ```python
   policy_obs = env.reset() # (current_obs, (obs_history, act_history))
   fused_x = extractor(policy_obs)
   ```
2. **Unpacked Environment Tuple:**
   ```python
   current_obs, structured_history = policy_obs
   fused_x = extractor(current_obs, structured_history)
   ```
3. **Explicit 3-Argument Signature:**
   ```python
   fused_x = extractor(current_obs, obs_history, act_history)
   ```
4. **Observation-Only History Signature:**
   ```python
   fused_x = extractor(current_obs, obs_history)
   ```
5. **Direct History Embedding Extraction:**
   ```python
   z_t = extractor.apply(variables, obs_h, act_h, method=extractor.encode_history)
   # Or with flag:
   fused_x, z_t = extractor(policy_obs, return_embedding=True)
   ```

---

## 3. Data Contracts and Actual Tensor Shapes

### 3.1 Custom Repository Environment (`UnifiedG1TerrainEnv`)
- Proprioceptive observation dimension: $D_o = 58$
- Actuation joint dimension: $D_a = 23$
- History length: $K = 5$ timesteps ($100\text{ ms}$ at $50\text{ Hz}$)
- Default latent embedding dimension: $D_z = 64$

| Tensor | Unbatched Shape | Batched Shape ($B=16$) | Vector Env Shape ($B=2048$) |
|---|---|---|---|
| $o_t$ (Current Observation) | `(58,)` | `(16, 58)` | `(2048, 58)` |
| $o_{t-K:t-1}$ (Obs History) | `(5, 58)` | `(16, 5, 58)` | `(2048, 5, 58)` |
| $a_{t-K:t-1}$ (Act History) | `(5, 23)` | `(16, 5, 23)` | `(2048, 5, 23)` |
| $z_t$ (History Embedding) | `(64,)` | `(16, 64)` | `(2048, 64)` |
| **$x_t = [o_t, z_t]$ (Fused Features)** | **`(122,)`** | **`(16, 122)`** | **`(2048, 122)`** |

### 3.2 Upstream Playground Environment (`G1JoystickFlatTerrain`)
- Proprioceptive observation dimension: $D_o = 103$
- Actuation joint dimension: $D_a = 29$
- History length: $K = 8$ timesteps
- Embedding dimension: $D_z = 64$ (or custom, e.g. $128$)
- **Fused Features ($D_z=64$):** `(B, 103 + 64) = (B, 167)`
- **Fused Features ($D_z=128$):** `(B, 103 + 128) = (B, 231)`

Zero dimension values are hardcoded in the feature extractor; all shapes adjust dynamically at runtime.

---

## 4. Verification Results

A focused test suite consisting of 25 new tests was added in `tests/test_m4_feature_extractor.py`:

```
tests/test_m4_feature_extractor.py:
  TestCustomEnvDimensionsAndSignatures:
    - test_single_step_unbatched_forward[mlp]          PASSED
    - test_single_step_unbatched_forward[temporal_cnn] PASSED
    - test_single_step_unbatched_forward[gru]          PASSED
    - test_batched_forward[mlp]                        PASSED
    - test_batched_forward[temporal_cnn]               PASSED
    - test_batched_forward[gru]                        PASSED
    - test_packed_environment_tuple_signature          PASSED
    - test_explicit_3arg_signature                     PASSED
    - test_return_embedding_and_encode_history        PASSED
  TestDynamicDimensions:
    - test_upstream_g1_dimensions                      PASSED
    - test_custom_embedding_dim                       PASSED
  TestObservationModes:
    - test_observation_only_with_history_config        PASSED
    - test_observation_action_requires_actions         PASSED
  TestJITVmapAndGradients:
    - test_jit_compilation[mlp]                        PASSED
    - test_jit_compilation[temporal_cnn]               PASSED
    - test_jit_compilation[gru]                        PASSED
    - test_vmap_vectorization[mlp]                     PASSED
    - test_vmap_vectorization[temporal_cnn]            PASSED
    - test_vmap_vectorization[gru]                     PASSED
    - test_joint_gradient_backpropagation[mlp]         PASSED
    - test_joint_gradient_backpropagation[temporal_cnn]PASSED
    - test_joint_gradient_backpropagation[gru]          PASSED
  TestUnifiedG1TerrainEnvIntegration:
    - test_env_reset_and_step_compatibility            PASSED
  TestErrorHandling:
    - test_batch_dimension_mismatch                    PASSED
    - test_missing_observation_history                 PASSED
```

### Full Repository Regression Status
- **Total Tests Passing:** 104 / 104
- **Execution Time:** ~22.2s on macOS Apple Silicon CPU backend
- **Broken requirements:** None (`pip check` clean)

### Gradient Flow Verification
For all three architectures (MLP, Temporal CNN, GRU), reverse-mode automatic differentiation ($\nabla_\theta \sum (x_t)^2$) was computed:
- **MLP:** 8 gradient leaves (Dense kernels, biases, LayerNorm scale and offset). Every leaf is non-zero, non-NaN, and non-Inf.
- **Temporal CNN:** 8 gradient leaves (Conv kernels, biases, Dense projection, LayerNorm).
- **GRU:** 14 gradient leaves (GRU cell internal gates, Dense projection, LayerNorm).

---

## 5. Remaining Limitations & Boundaries

1. **Downstream Policy Head Not Implemented:**
   In compliance with Phase 3.2 instructions, the actor head (Gaussian policy mapping $x_t \to \pi(a_t \mid x_t)$) and asymmetric critic ($V(s_t)$) have not been implemented yet, pending project-level interface consensus.
2. **Translation Invariance in Temporal CNN:**
   As established in Phase 3.1, Temporal CNN uses global average pooling across the temporal dimension $K$, making it translation-invariant to isolated impulse events within the history window.
3. **PPO Training Integration:**
   Full RL training has not been initiated.
