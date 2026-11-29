"""Smoke test for real UnifiedG1TerrainEnv to M4FeatureExtractor runtime integration.

Verifies:
1. Real UnifiedG1TerrainEnv.reset() output contract -> M4FeatureExtractor.
2. Real UnifiedG1TerrainEnv.step() output contract -> M4FeatureExtractor.
3. Direct passing of environment output without manual shape manipulation or unpacking.
4. Support for MLP, Temporal CNN, and GRU encoders on real environment outputs.
5. Verification of observation and action history shapes and tuple ordering.
6. History update reflection (embeddings change as history rolls forward).
7. Episode done boundary masking and per-environment history resets.
8. JAX JIT compilation compatibility at the environment/model boundary.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig
from src.models.m4_feature_extractor import create_m4_feature_extractor


class TestRealEnvToM4Smoke:
    """Verifies end-to-end data path using real UnifiedG1TerrainEnv outputs."""

    @pytest.fixture
    def real_m4_env(self):
        """Creates an instance of the custom UnifiedG1TerrainEnv configured for M4."""
        cfg = G1EnvConfig(
            model_id="M4",
            num_envs=4,
            history_length=5,
        )
        return UnifiedG1TerrainEnv(cfg)

    def test_environment_m4_output_structure_and_dimensions(self, real_m4_env):
        """Verifies exact tuple structure and array shapes from real environment reset."""
        env = real_m4_env
        policy_obs = env.reset()

        # Contract 1: Outer tuple is (current_obs, structured_history)
        assert isinstance(policy_obs, tuple), f"Expected tuple, got {type(policy_obs)}"
        assert len(policy_obs) == 2, f"Expected 2-tuple, got length {len(policy_obs)}"

        current_obs, structured_history = policy_obs

        # Contract 2: current_obs shape is (num_envs, obs_dim = 58)
        assert isinstance(current_obs, np.ndarray), f"Expected ndarray, got {type(current_obs)}"
        assert current_obs.shape == (4, 58), f"Expected shape (4, 58), got {current_obs.shape}"

        # Contract 3: structured_history is (obs_history, act_history)
        assert isinstance(structured_history, tuple), f"Expected tuple, got {type(structured_history)}"
        assert len(structured_history) == 2, f"Expected 2-tuple, got length {len(structured_history)}"

        obs_h, act_h = structured_history
        assert isinstance(obs_h, np.ndarray), f"Expected ndarray for obs_h, got {type(obs_h)}"
        assert isinstance(act_h, np.ndarray), f"Expected ndarray for act_h, got {type(act_h)}"

        # Contract 4: History dimensions: (num_envs, K=5, D)
        assert obs_h.shape == (4, 5, 58), f"Expected obs_h (4, 5, 58), got {obs_h.shape}"
        assert act_h.shape == (4, 5, 23), f"Expected act_h (4, 5, 23), got {act_h.shape}"

        # On reset, history buffer must be all zeros
        np.testing.assert_array_equal(obs_h, 0.0)
        np.testing.assert_array_equal(act_h, 0.0)

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_direct_reset_application_all_architectures(self, real_m4_env, arch):
        """Verifies M4FeatureExtractor accepts real env.reset() directly without unpacking."""
        env = real_m4_env
        policy_obs = env.reset()

        extractor = create_m4_feature_extractor(
            architecture=arch,
            history_config=env.history_config,
        )
        rng = jax.random.PRNGKey(42)

        # 1. Direct init with env output
        variables = extractor.init(rng, policy_obs)

        # 2. Direct apply with env output
        fused_features = extractor.apply(variables, policy_obs)

        expected_dim = 58 + 64  # obs_dim + default embedding_dim = 122
        assert fused_features.shape == (4, expected_dim)
        assert jnp.all(jnp.isfinite(fused_features)), "NaN or Inf detected in fused features"

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_step_updates_reflected_in_embedding(self, real_m4_env, arch):
        """Verifies that stepping the environment updates history and produces changing embeddings."""
        env = real_m4_env
        extractor = create_m4_feature_extractor(
            architecture=arch,
            history_config=env.history_config,
        )
        rng = jax.random.PRNGKey(101)

        # Reset (Step 0)
        reset_obs = env.reset()
        variables = extractor.init(rng, reset_obs)

        fused_0, z_0 = extractor.apply(variables, reset_obs, return_embedding=True)
        assert fused_0.shape == (4, 122)
        assert z_0.shape == (4, 64)

        # Step 1: non-zero action and observation
        actions_1 = np.ones((4, env.action_dim), dtype=np.float32) * 0.75
        raw_obs_1 = np.ones((4, env.obs_dim), dtype=np.float32) * 1.25
        dones_1 = np.zeros(4, dtype=bool)

        step_obs_1, info_1 = env.step(actions_1, raw_obs_1, dones_1)
        fused_1, z_1 = extractor.apply(variables, step_obs_1, return_embedding=True)

        assert fused_1.shape == (4, 122)
        assert z_1.shape == (4, 64)
        assert jnp.all(jnp.isfinite(fused_1))
        assert jnp.all(jnp.isfinite(z_1))

        # Crucial check: embedding z must change from initial zero-history embedding
        diff_z = jnp.max(jnp.abs(z_1 - z_0))
        assert diff_z > 1e-4, f"Architecture {arch}: embedding z did not change after step! diff={diff_z}"

        # Step 2: verify temporal shift
        actions_2 = np.ones((4, env.action_dim), dtype=np.float32) * -0.5
        raw_obs_2 = np.ones((4, env.obs_dim), dtype=np.float32) * 0.3
        dones_2 = np.zeros(4, dtype=bool)

        step_obs_2, info_2 = env.step(actions_2, raw_obs_2, dones_2)
        fused_2, z_2 = extractor.apply(variables, step_obs_2, return_embedding=True)

        # Verify history array shifted
        obs_h_2, act_h_2 = step_obs_2[1]
        np.testing.assert_allclose(obs_h_2[:, -2, :], 1.25, atol=1e-5)
        np.testing.assert_allclose(obs_h_2[:, -1, :], 0.3, atol=1e-5)
        np.testing.assert_allclose(act_h_2[:, -2, :], 0.75, atol=1e-5)
        np.testing.assert_allclose(act_h_2[:, -1, :], -0.5, atol=1e-5)

        diff_z2 = jnp.max(jnp.abs(z_2 - z_1))
        assert diff_z2 > 1e-4, f"Architecture {arch}: embedding z did not change on step 2! diff={diff_z2}"

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_jax_jit_compatibility_with_real_env(self, real_m4_env, arch):
        """Verifies jax.jit works directly on the policy_obs structure returned by real env."""
        env = real_m4_env
        policy_obs = env.reset()

        extractor = create_m4_feature_extractor(
            architecture=arch,
            history_config=env.history_config,
        )
        rng = jax.random.PRNGKey(77)
        variables = extractor.init(rng, policy_obs)

        # JIT-compiled function receiving environment output tuple
        @jax.jit
        def jitted_extract(vars_dict, obs_tuple):
            return extractor.apply(vars_dict, obs_tuple)

        # Execute JIT forward pass
        jit_fused_reset = jitted_extract(variables, policy_obs)
        assert jit_fused_reset.shape == (4, 122)
        assert jnp.all(jnp.isfinite(jit_fused_reset))

        # Compare with non-jitted forward pass
        eager_fused_reset = extractor.apply(variables, policy_obs)
        np.testing.assert_allclose(jit_fused_reset, eager_fused_reset, atol=1e-5)

        # Step environment and evaluate under JIT
        actions = np.ones((4, env.action_dim), dtype=np.float32) * 0.4
        raw_obs = np.ones((4, env.obs_dim), dtype=np.float32) * 0.8
        dones = np.zeros(4, dtype=bool)

        step_obs, _ = env.step(actions, raw_obs, dones)
        jit_fused_step = jitted_extract(variables, step_obs)
        assert jit_fused_step.shape == (4, 122)
        assert jnp.all(jnp.isfinite(jit_fused_step))

    def test_done_masking_resets_history_for_finished_env(self, real_m4_env):
        """Verifies episode termination masks out boundary crossing and resets history for done envs."""
        env = real_m4_env
        extractor = create_m4_feature_extractor(
            architecture="mlp",
            history_config=env.history_config,
        )
        rng = jax.random.PRNGKey(99)

        # Step 1: all envs accumulate history
        env.reset()
        actions = np.ones((4, env.action_dim), dtype=np.float32) * 0.5
        raw_obs = np.ones((4, env.obs_dim), dtype=np.float32) * 1.0
        dones = np.zeros(4, dtype=bool)
        step_1, _ = env.step(actions, raw_obs, dones)

        # Step 2: env 0 terminates (done = True), envs 1-3 continue (done = False)
        dones_2 = np.array([True, False, False, False], dtype=bool)
        step_2, _ = env.step(actions, raw_obs, dones_2)

        obs_h_2, act_h_2 = step_2[1]

        # Env 0 was reset due to done: history buffer cleared to zeros
        np.testing.assert_array_equal(obs_h_2[0], 0.0)
        np.testing.assert_array_equal(act_h_2[0], 0.0)

        # Envs 1-3 retained and updated their history
        assert np.any(obs_h_2[1:] != 0.0)
        assert np.any(act_h_2[1:] != 0.0)

        # Forward pass through extractor works cleanly for the heterogeneous batch
        variables = extractor.init(rng, step_2)
        fused = extractor.apply(variables, step_2)
        assert fused.shape == (4, 122)
        assert jnp.all(jnp.isfinite(fused))
