"""Unit tests for M4 Feature Extractor module.

Tests cover:
- Dimension inference and dynamic derivation (custom env 58/23/5 and upstream 103/29/8).
- Multiple input call signatures (packed tuple from env, unpacked tuple, explicit 3-arg).
- All three architectures (MLP, Temporal CNN, GRU).
- Observation-only and observation-action modes.
- JIT compilation and VMAP vectorization.
- End-to-end gradient backpropagation through encoder weights.
- Real integration with UnifiedG1TerrainEnv output.
- Input validation and shape mismatch error handling.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from src.models.m4_feature_extractor import (
    M4FeatureExtractor,
    create_m4_feature_extractor,
)
from src.models.history_encoders.config import HistoryEncoderConfig
from src.envs.history_wrapper import HistoryConfig, HistoryBuffer, format_policy_input
from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig


# ==============================================================================
# 1. Custom Environment Dimension & Call Signature Tests
# ==============================================================================

class TestCustomEnvDimensionsAndSignatures:
    """Tests using the repository's custom environment contract (obs=58, act=23, K=5)."""

    @pytest.fixture
    def custom_env_data(self):
        obs_dim = 58
        action_dim = 23
        k = 5
        rng = np.random.default_rng(42)
        single_obs = rng.standard_normal(obs_dim).astype(np.float32)
        single_obs_h = rng.standard_normal((k, obs_dim)).astype(np.float32)
        single_act_h = rng.standard_normal((k, action_dim)).astype(np.float32)

        batch_size = 16
        batch_obs = rng.standard_normal((batch_size, obs_dim)).astype(np.float32)
        batch_obs_h = rng.standard_normal((batch_size, k, obs_dim)).astype(np.float32)
        batch_act_h = rng.standard_normal((batch_size, k, action_dim)).astype(np.float32)

        return {
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "k": k,
            "single_obs": single_obs,
            "single_h": (single_obs_h, single_act_h),
            "single_obs_h": single_obs_h,
            "single_act_h": single_act_h,
            "batch_obs": batch_obs,
            "batch_h": (batch_obs_h, batch_act_h),
            "batch_obs_h": batch_obs_h,
            "batch_act_h": batch_act_h,
        }

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_single_step_unbatched_forward(self, custom_env_data, arch):
        """Tests unbatched forward pass producing (obs_dim + embedding_dim,) = (122,)."""
        extractor = create_m4_feature_extractor(architecture=arch)
        rng = jax.random.PRNGKey(0)

        obs = custom_env_data["single_obs"]
        h = custom_env_data["single_h"]

        variables = extractor.init(rng, obs, h)
        out = extractor.apply(variables, obs, h)

        expected_dim = custom_env_data["obs_dim"] + 64  # 58 + 64 = 122
        assert out.shape == (expected_dim,)
        assert jnp.all(jnp.isfinite(out))

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_batched_forward(self, custom_env_data, arch):
        """Tests batched forward pass producing (B, 122)."""
        extractor = create_m4_feature_extractor(architecture=arch)
        rng = jax.random.PRNGKey(0)

        b_obs = custom_env_data["batch_obs"]
        b_h = custom_env_data["batch_h"]

        variables = extractor.init(rng, b_obs, b_h)
        out = extractor.apply(variables, b_obs, b_h)

        batch_size = b_obs.shape[0]
        expected_dim = custom_env_data["obs_dim"] + 64  # 122
        assert out.shape == (batch_size, expected_dim)
        assert jnp.all(jnp.isfinite(out))

    def test_packed_environment_tuple_signature(self, custom_env_data):
        """Tests calling extractor with packed (current_obs, structured_history) from format_policy_input."""
        extractor = create_m4_feature_extractor(architecture="mlp")
        rng = jax.random.PRNGKey(0)

        packed_input = (custom_env_data["batch_obs"], custom_env_data["batch_h"])
        variables = extractor.init(rng, packed_input)
        out = extractor.apply(variables, packed_input)

        assert out.shape == (16, 122)

    def test_explicit_3arg_signature(self, custom_env_data):
        """Tests calling extractor with (current_obs, obs_history, act_history)."""
        extractor = create_m4_feature_extractor(architecture="mlp")
        rng = jax.random.PRNGKey(0)

        obs = custom_env_data["single_obs"]
        obs_h = custom_env_data["single_obs_h"]
        act_h = custom_env_data["single_act_h"]

        variables = extractor.init(rng, obs, obs_h, act_h)
        out = extractor.apply(variables, obs, obs_h, act_h)

        assert out.shape == (122,)

    def test_return_embedding_and_encode_history(self, custom_env_data):
        """Tests return_embedding=True and encode_history method."""
        extractor = create_m4_feature_extractor(architecture="mlp")
        rng = jax.random.PRNGKey(0)

        obs = custom_env_data["batch_obs"]
        h = custom_env_data["batch_h"]

        variables = extractor.init(rng, obs, h)

        # 1. return_embedding=True
        fused, z = extractor.apply(variables, obs, h, return_embedding=True)
        assert fused.shape == (16, 122)
        assert z.shape == (16, 64)

        # 2. direct encode_history method call
        z_direct = extractor.apply(variables, h[0], h[1], method=extractor.encode_history)
        np.testing.assert_allclose(z, z_direct, atol=1e-6)

        # 3. direct fuse method call
        fused_direct = extractor.apply(variables, obs, z, method=extractor.fuse)
        np.testing.assert_allclose(fused, fused_direct, atol=1e-6)


# ==============================================================================
# 2. Dynamic Derivation with Different Dimensions (Upstream 103/29 & Custom)
# ==============================================================================

class TestDynamicDimensions:
    """Verifies that the extractor does NOT hardcode dimensions and adapts dynamically."""

    def test_upstream_g1_dimensions(self):
        """Upstream G1: obs_dim=103, act_dim=29, K=8, custom embedding_dim=128."""
        obs_dim = 103
        act_dim = 29
        k = 8
        emb_dim = 128

        cfg = HistoryEncoderConfig(embedding_dim=emb_dim)
        extractor = create_m4_feature_extractor(architecture="temporal_cnn", config=cfg)

        rng = jax.random.PRNGKey(1)
        obs = jnp.zeros((4, obs_dim))
        h = (jnp.zeros((4, k, obs_dim)), jnp.zeros((4, k, act_dim)))

        variables = extractor.init(rng, obs, h)
        out = extractor.apply(variables, obs, h)

        assert out.shape == (4, obs_dim + emb_dim)  # 103 + 128 = 231

    def test_custom_embedding_dim(self):
        """Custom embedding_dim=32 with custom env dimensions 58/23."""
        cfg = HistoryEncoderConfig(embedding_dim=32)
        extractor = create_m4_feature_extractor(architecture="gru", config=cfg)

        rng = jax.random.PRNGKey(2)
        obs = jnp.zeros((58,))
        h = (jnp.zeros((5, 58)), jnp.zeros((5, 23)))

        variables = extractor.init(rng, obs, h)
        out = extractor.apply(variables, obs, h)

        assert out.shape == (58 + 32,)  # 90


# ==============================================================================
# 3. Observation-Only vs Observation-Action Modes
# ==============================================================================

class TestObservationModes:
    """Verifies observation-only (include_actions=False) and observation-action modes."""

    def test_observation_only_with_history_config(self):
        """When HistoryConfig has include_actions=False, action history is not required."""
        h_cfg = HistoryConfig(history_length=5, obs_dim=58, action_dim=23, include_actions=False)
        extractor = create_m4_feature_extractor(architecture="mlp", history_config=h_cfg)

        rng = jax.random.PRNGKey(3)
        obs = jnp.zeros((58,))
        obs_h = jnp.zeros((5, 58))

        # Pass obs and obs_h without action history
        variables = extractor.init(rng, obs, obs_h)
        out = extractor.apply(variables, obs, obs_h)

        assert out.shape == (58 + 64,)  # 122

    def test_observation_action_requires_actions_if_configured(self):
        """When HistoryConfig has include_actions=True, missing actions raises ValueError."""
        h_cfg = HistoryConfig(history_length=5, obs_dim=58, action_dim=23, include_actions=True)
        extractor = create_m4_feature_extractor(architecture="mlp", history_config=h_cfg)

        rng = jax.random.PRNGKey(4)
        obs = jnp.zeros((58,))
        obs_h = jnp.zeros((5, 58))

        with pytest.raises(ValueError, match="include_actions is True.*action_history was not provided"):
            extractor.init(rng, obs, obs_h)


# ==============================================================================
# 4. JIT, VMAP, and Gradient Backpropagation Tests
# ==============================================================================

class TestJITVmapAndGradients:
    """Verifies JAX transformations and reverse-mode automatic differentiation."""

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_jit_compilation(self, arch):
        """Verifies that forward pass compiles and executes under jax.jit."""
        extractor = create_m4_feature_extractor(architecture=arch)
        rng = jax.random.PRNGKey(5)

        obs = jnp.ones((8, 58))
        h = (jnp.ones((8, 5, 58)), jnp.ones((8, 5, 23)))

        variables = extractor.init(rng, obs, h)

        @jax.jit
        def jitted_forward(p, o, hist):
            return extractor.apply(p, o, hist)

        out1 = jitted_forward(variables, obs, h)
        out2 = jitted_forward(variables, obs, h)

        assert out1.shape == (8, 122)
        np.testing.assert_allclose(out1, out2, atol=1e-6)

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_vmap_vectorization(self, arch):
        """Verifies jax.vmap maps an unbatched forward function over leading batch axis."""
        extractor = create_m4_feature_extractor(architecture=arch)
        rng = jax.random.PRNGKey(6)

        obs = jnp.zeros((58,))
        h = (jnp.zeros((5, 58)), jnp.zeros((5, 23)))

        variables = extractor.init(rng, obs, h)

        b_obs = jnp.ones((10, 58))
        b_h = (jnp.ones((10, 5, 58)), jnp.ones((10, 5, 23)))

        # Define unbatched forward and vmap it
        def single_step(o, oh, ah):
            return extractor.apply(variables, o, (oh, ah))

        vmapped_fn = jax.vmap(single_step)
        vmapped_out = vmapped_fn(b_obs, b_h[0], b_h[1])

        assert vmapped_out.shape == (10, 122)

    @pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
    def test_joint_gradient_backpropagation(self, arch):
        """Verifies that gradients from a loss on fused features propagate into all encoder parameters."""
        extractor = create_m4_feature_extractor(architecture=arch)
        rng = jax.random.PRNGKey(7)

        batch_size = 4
        obs = jax.random.normal(rng, (batch_size, 58))
        obs_h = jax.random.normal(rng, (batch_size, 5, 58))
        act_h = jax.random.normal(rng, (batch_size, 5, 23))
        h = (obs_h, act_h)

        variables = extractor.init(rng, obs, h)

        def loss_fn(params, o, hist):
            fused = extractor.apply(params, o, hist)
            # Scalar loss depending on all fused dimensions
            return jnp.sum(fused ** 2)

        grad_fn = jax.jit(jax.grad(loss_fn))
        grads = grad_fn(variables, obs, h)

        # Ensure grads dict is non-empty and every leaf tensor has non-zero, finite gradients
        leaves = jax.tree_util.tree_leaves(grads)
        assert len(leaves) > 0, "No parameter leaves found in gradients"

        for idx, g in enumerate(leaves):
            assert not jnp.isnan(g).any(), f"NaN in gradient leaf {idx}"
            assert not jnp.isinf(g).any(), f"Inf in gradient leaf {idx}"
            assert jnp.any(g != 0.0), f"Gradient leaf {idx} is entirely zero"


# ==============================================================================
# 5. Integration with UnifiedG1TerrainEnv
# ==============================================================================

class TestUnifiedG1TerrainEnvIntegration:
    """Verifies end-to-end integration with the actual UnifiedG1TerrainEnv outputs."""

    def test_env_reset_and_step_compatibility(self):
        """Connects UnifiedG1TerrainEnv configured for M4 directly to M4FeatureExtractor."""
        # 1. Initialize custom environment for M4
        cfg = G1EnvConfig(
            model_id="M4",
            num_envs=8,
            history_length=5,
        )
        env = UnifiedG1TerrainEnv(config=cfg)

        # 2. Reset environment -> policy_obs is (initial_obs, (obs_history, act_history))
        policy_obs = env.reset()
        assert isinstance(policy_obs, tuple)
        assert len(policy_obs) == 2
        current_obs, structured_history = policy_obs
        assert current_obs.shape == (8, 58)
        assert structured_history[0].shape == (8, 5, 58)
        assert structured_history[1].shape == (8, 5, 23)

        # 3. Create feature extractor matching env history config
        extractor = create_m4_feature_extractor(
            architecture="mlp",
            history_config=env.history_config,
        )
        rng = jax.random.PRNGKey(42)
        variables = extractor.init(rng, policy_obs)

        # 4. Extract features from reset observation
        fused_reset = extractor.apply(variables, policy_obs)
        assert fused_reset.shape == (8, 58 + 64)

        # 5. Simulate environment step
        dummy_actions = np.zeros((8, 23), dtype=np.float32)
        dummy_raw_obs = np.ones((8, 58), dtype=np.float32)
        dones = np.zeros(8, dtype=bool)

        step_policy_obs, info = env.step(dummy_actions, dummy_raw_obs, dones)
        fused_step = extractor.apply(variables, step_policy_obs)
        assert fused_step.shape == (8, 122)
        assert jnp.all(jnp.isfinite(fused_step))


# ==============================================================================
# 6. Error Handling and Validation Tests
# ==============================================================================

class TestErrorHandling:
    """Verifies that invalid shapes and configurations produce clear error messages."""

    def test_batch_dimension_mismatch(self):
        """Mismatch between current_obs batch and history batch raises ValueError."""
        extractor = create_m4_feature_extractor(architecture="mlp")
        rng = jax.random.PRNGKey(0)

        obs = jnp.zeros((8, 58))
        h = (jnp.zeros((4, 5, 58)), jnp.zeros((4, 5, 23)))  # 4 != 8

        variables = extractor.init(rng, jnp.zeros((4, 58)), h)

        with pytest.raises(ValueError, match="Batch"):
            extractor.apply(variables, obs, h)

    def test_missing_observation_history(self):
        """Passing None for observation history raises ValueError."""
        extractor = create_m4_feature_extractor(architecture="mlp")
        rng = jax.random.PRNGKey(0)

        obs = jnp.zeros((58,))
        variables = extractor.init(rng, obs, (jnp.zeros((5, 58)), jnp.zeros((5, 23))))

        with pytest.raises(ValueError, match="observation_history must be provided"):
            extractor.apply(variables, obs, None)
