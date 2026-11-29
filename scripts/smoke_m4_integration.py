#!/usr/bin/env python3
"""Standalone Smoke Test: Real UnifiedG1TerrainEnv to M4FeatureExtractor.

Executes the complete runtime data path:
    UnifiedG1TerrainEnv.reset()
    -> Environment M4 structured output
    -> M4FeatureExtractor.init / apply
    -> Fused actor-ready features
    -> UnifiedG1TerrainEnv.step()
    -> Updated history embedding verification
"""

import sys
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig
from src.models.m4_feature_extractor import create_m4_feature_extractor


def run_smoke_test():
    print("=" * 70)
    print("Phase 3.3 Smoke Test: Real UnifiedG1TerrainEnv -> M4FeatureExtractor")
    print("=" * 70)

    # 1. Initialize custom environment configured for M4
    num_envs = 4
    cfg = G1EnvConfig(
        model_id="M4",
        num_envs=num_envs,
        history_length=5,
    )
    print(f"\n[1] Initializing UnifiedG1TerrainEnv (num_envs={num_envs}, history_length=5)...")
    env = UnifiedG1TerrainEnv(config=cfg)
    print(f"    - Environment obs_dim: {env.obs_dim}")
    print(f"    - Environment action_dim: {env.action_dim}")
    print(f"    - Terrain category: {env.terrain_arena.category}")

    # 2. Reset environment
    print("\n[2] Executing env.reset()...")
    reset_obs = env.reset()
    assert isinstance(reset_obs, tuple) and len(reset_obs) == 2
    cur_obs, (obs_h, act_h) = reset_obs
    print(f"    - current_obs shape: {cur_obs.shape} (dtype: {cur_obs.dtype})")
    print(f"    - obs_history shape: {obs_h.shape} (dtype: {obs_h.dtype})")
    print(f"    - act_history shape: {act_h.shape} (dtype: {act_h.dtype})")

    # 3. Test all three architectures with real reset output
    architectures = ["mlp", "temporal_cnn", "gru"]
    print(f"\n[3] Testing M4FeatureExtractor across architectures: {architectures}")

    for arch in architectures:
        print(f"\n  --- Testing Architecture: {arch.upper()} ---")
        extractor = create_m4_feature_extractor(
            architecture=arch,
            history_config=env.history_config,
        )
        rng = jax.random.PRNGKey(42)

        # Direct initialization using environment output tuple
        variables = extractor.init(rng, reset_obs)
        param_count = sum(x.size for x in jax.tree_util.tree_leaves(variables["params"]))
        print(f"    - Trainable parameters: {param_count:,}")

        # Eager forward pass
        fused_0, z_0 = extractor.apply(variables, reset_obs, return_embedding=True)
        print(f"    - Reset fused output shape: {fused_0.shape}")
        print(f"    - Reset latent embedding shape: {z_0.shape}")
        assert fused_0.shape == (num_envs, 122)
        assert z_0.shape == (num_envs, 64)
        assert jnp.all(jnp.isfinite(fused_0))

        # JIT-compiled forward pass
        @jax.jit
        def jitted_forward(p, o):
            return extractor.apply(p, o, return_embedding=True)

        jit_fused_0, jit_z_0 = jitted_forward(variables, reset_obs)
        np.testing.assert_allclose(fused_0, jit_fused_0, atol=1e-5)
        print(f"    - JIT forward pass: VERIFIED (numerically identical)")

        # 4. Step environment and verify history updates
        actions_1 = np.ones((num_envs, env.action_dim), dtype=np.float32) * 0.5
        raw_obs_1 = np.ones((num_envs, env.obs_dim), dtype=np.float32) * 1.0
        dones_1 = np.zeros(num_envs, dtype=bool)

        step_obs_1, info_1 = env.step(actions_1, raw_obs_1, dones_1)
        jit_fused_1, jit_z_1 = jitted_forward(variables, step_obs_1)

        diff = float(jnp.max(jnp.abs(jit_z_1 - jit_z_0)))
        print(f"    - Step 1 fused output shape: {jit_fused_1.shape}")
        print(f"    - Embedding shift after step 1: {diff:.6f} (> 0 confirmed)")
        assert diff > 1e-4, f"Architecture {arch} failed to reflect history change!"

    print("\n" + "=" * 70)
    print("ALL REAL ENVIRONMENT INTEGRATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_smoke_test()
