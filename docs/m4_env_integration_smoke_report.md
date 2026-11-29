# M4 Real Environment Integration Smoke Test Report (Phase 3.3)

**Branch:** `feature/m4-setup`  
**Date:** November 22, 2026  
**Status:** Completed & Verified (115/115 repository tests passing)

---

## 1. Objective & Verification Scope

The objective of Phase 3.3 was to verify the complete runtime integration between the actual custom `UnifiedG1TerrainEnv` and the `M4FeatureExtractor` across all three architectures (MLP, Temporal CNN, GRU) using real environment reset and step outputs.

Zero synthetic/mock environment data was used. All observations, actions, and history buffers were produced directly by `UnifiedG1TerrainEnv` and `HistoryBuffer`.

---

## 2. Actual Observed Environment Output Contract

When `UnifiedG1TerrainEnv` is initialized with `model_id="M4"`, `env.reset()` and `env.step()` return a nested tuple:

```
policy_obs = (
    current_obs,                  # numpy.ndarray: (num_envs, 58)
    (
        observation_history,      # numpy.ndarray: (num_envs, K=5, 58)
        action_history            # numpy.ndarray: (num_envs, K=5, 23)
    )
)
```

### Verified Dimensions ($B = 4$ environments, $K = 5$ history steps):
- **`current_obs`**: `(4, 58)` (float32)
- **`observation_history`**: `(4, 5, 58)` (float32)
- **`action_history`**: `(4, 5, 23)` (float32)
- **`fused_features`**: `(4, 122)` (float32, where $122 = 58 + 64$)
- **`history_embedding z_t`**: `(4, 64)` (float32)

---

## 3. Integration & Execution Verification

### 3.1 Zero-Manipulation Direct Input
The `M4FeatureExtractor` accepts `policy_obs` directly:
```python
variables = extractor.init(rng, policy_obs)
fused_features = extractor.apply(variables, policy_obs)
```
No manual tuple unpacking, slicing, or tensor reshaping is required by the caller.

### 3.2 Encoder Architecture Compatibility (Real Env Data)
All three encoder architectures were verified on real environment reset and step outputs:

| Architecture | Trainable Parameters | Reset Fused Shape | JIT Execution | Step 1 Fused Shape | $\Delta \|z_1 - z_0\|_\infty$ |
|---|---:|:---:|:---:|:---:|:---:|
| **MLP** | 145,216 | `(4, 122)` | **PASSED** | `(4, 122)` | $2.701394$ |
| **Temporal CNN** | 32,256 | `(4, 122)` | **PASSED** | `(4, 122)` | $2.375717$ |
| **GRU** | 32,384 | `(4, 122)` | **PASSED** | `(4, 122)` | $2.139118$ |

### 3.3 History Update Reflection
- At step 0 (`reset`), `obs_history` and `act_history` are all zeros.
- At step 1, the newest observation and action are inserted at `[:, -1, :]`. The embedding $z_1$ shifts significantly from $z_0$ ($\Delta > 2.0$), confirming that history updates are properly reflected in the learned embedding.
- At step 2, temporal shifting was verified: past entries shifted to `[:, -2, :]`, new entries at `[:, -1, :]`, and $z_2 \neq z_1$.

### 3.4 Episode Done Masking
When `dones = [True, False, False, False]` was passed to `env.step()`, environment 0 history was reset to all zeros, while environments 1–3 retained their accumulated histories. The heterogeneous batch processed cleanly through the extractor.

### 3.5 JAX JIT Compatibility
`@jax.jit` compilation works seamlessly on the outer function accepting `policy_obs` directly, producing numerically identical outputs to eager execution (`atol < 1e-5`).

---

## 4. Test Suite Summary

1. Standalone smoke test script:
   - [`scripts/smoke_m4_integration.py`](../scripts/smoke_m4_integration.py)
2. Integration unit tests (11 new tests):
   - [`tests/test_m4_env_smoke.py`](../tests/test_m4_env_smoke.py)
3. Total repository test suite:
   - **115 / 115 passing** in ~23.8s.
