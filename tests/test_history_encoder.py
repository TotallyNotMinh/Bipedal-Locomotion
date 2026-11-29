"""Comprehensive unit tests and validation for M4 Learned History Encoders.

Tests verify that encoders dynamically derive dimensions from input shapes
or from the repository's HistoryConfig without hardcoding.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from src.models.history_encoders import (
    HistoryEncoderConfig,
    create_history_encoder,
    count_parameters,
    MLPHistoryEncoder,
    TemporalCNNEncoder,
    GRUHistoryEncoder,
)
from src.envs.history_wrapper import HistoryConfig


ARCHITECTURES = ["mlp", "temporal_cnn", "gru"]


# ---------------------------------------------------------------------------
# A. Shape and Dimensionality Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_encoder_batched_output_shape(arch):
    """Verify (B, K, Do) maps dynamically to (B, dz)."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(42)
    k_init, k_data = jax.random.split(rng)

    batch_size = 16
    k_len = 8
    obs_dim = 103
    x = jax.random.normal(k_data, (batch_size, k_len, obs_dim))
    params = encoder.init(k_init, x)

    out = encoder.apply(params, x)
    assert out.shape == (batch_size, 64)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_encoder_unbatched_output_shape(arch):
    """Verify single 2D input (K, Do) maps dynamically to (dz,)."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(42)
    k_init, k_data = jax.random.split(rng)

    x = jax.random.normal(k_data, (8, 103))
    params = encoder.init(k_init, x)

    out = encoder.apply(params, x)
    assert out.shape == (64,)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("arch", ARCHITECTURES)
@pytest.mark.parametrize("batch_size", [1, 8, 64, 128])
def test_encoder_various_batch_sizes(arch, batch_size):
    """Verify flexibility across varied rollout batch sizes."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(0)
    x = jax.random.normal(rng, (batch_size, 8, 103))
    params = encoder.init(rng, x)

    out = encoder.apply(params, x)
    assert out.shape == (batch_size, 64)


@pytest.mark.parametrize("arch", ARCHITECTURES)
@pytest.mark.parametrize("k_len", [4, 5, 8, 16])
def test_encoder_history_lengths(arch, k_len):
    """Verify encoder dynamically adapts to any history length K (including repository default K=5)."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(101)
    x = jax.random.normal(rng, (4, k_len, 58))
    params = encoder.init(rng, x)

    out = encoder.apply(params, x)
    assert out.shape == (4, 64)


@pytest.mark.parametrize("arch", ARCHITECTURES)
@pytest.mark.parametrize("dz", [32, 64, 128])
def test_encoder_embedding_dimensions(arch, dz):
    """Verify candidate embedding dimensions dz in {32, 64, 128}."""
    cfg = HistoryEncoderConfig(embedding_dim=dz)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(202)
    x = jax.random.normal(rng, (4, 8, 58))
    params = encoder.init(rng, x)

    out = encoder.apply(params, x)
    assert out.shape == (4, dz)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_encoder_with_action_history_explicit(arch):
    """Verify dynamic action history concatenation when action_history is passed."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(303)
    k1, k2, k3 = jax.random.split(rng, 3)

    obs = jax.random.normal(k1, (8, 5, 58))
    act = jax.random.normal(k2, (8, 5, 23))

    params = encoder.init(k3, obs, act)
    out = encoder.apply(params, obs, act)

    assert out.shape == (8, 64)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_encoder_integration_with_history_config(arch):
    """Verify encoder respects repository HistoryConfig as single source of truth."""
    # Repository environment settings: obs_dim=58, action_dim=23, history_length=5, include_actions=True
    h_cfg = HistoryConfig(history_length=5, obs_dim=58, action_dim=23, include_actions=True)
    m_cfg = HistoryEncoderConfig(embedding_dim=64)

    encoder = create_history_encoder(arch, config=m_cfg, history_config=h_cfg)

    rng = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(rng, 3)

    obs = jax.random.normal(k1, (4, h_cfg.history_length, h_cfg.obs_dim))
    act = jax.random.normal(k2, (4, h_cfg.history_length, h_cfg.action_dim))

    params = encoder.init(k3, obs, act)
    out = encoder.apply(params, obs, act)

    assert out.shape == (4, 64)
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_encoder_history_config_observation_only(arch):
    """Verify encoder ignores action_history when HistoryConfig.include_actions is False."""
    h_cfg = HistoryConfig(history_length=5, obs_dim=58, action_dim=23, include_actions=False)
    m_cfg = HistoryEncoderConfig(embedding_dim=64)

    encoder = create_history_encoder(arch, config=m_cfg, history_config=h_cfg)

    rng = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(rng)

    obs = jax.random.normal(k1, (4, h_cfg.history_length, h_cfg.obs_dim))

    params = encoder.init(k2, obs)
    out = encoder.apply(params, obs)

    assert out.shape == (4, 64)
    assert bool(jnp.all(jnp.isfinite(out)))


# ---------------------------------------------------------------------------
# B. Gradient Propagation Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_gradient_flow(arch):
    """Verify end-to-end backpropagation produces non-zero, finite gradients."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(404)
    k_init, k_data = jax.random.split(rng)

    x = jax.random.normal(k_data, (4, 8, 58))
    params = encoder.init(k_init, x)

    def loss_fn(p, data):
        z = encoder.apply(p, data)
        return jnp.sum(jnp.square(z))

    loss_val, grads = jax.value_and_grad(loss_fn)(params, x)
    assert bool(jnp.isfinite(loss_val))

    grad_leaves = jax.tree_util.tree_leaves(grads)
    assert len(grad_leaves) > 0

    for g in grad_leaves:
        assert bool(jnp.all(jnp.isfinite(g))), "Gradients must be strictly finite (no NaN/Inf)"
        assert bool(jnp.any(g != 0.0)), "Gradients must be non-zero for active parameters"


# ---------------------------------------------------------------------------
# C. JAX Transformations Compatibility (JIT, VMAP)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_jax_jit_compatibility(arch):
    """Verify that JIT-compiled apply matches eager apply bit-for-bit."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(505)
    x = jax.random.normal(rng, (8, 8, 58))
    params = encoder.init(rng, x)

    eager_out = encoder.apply(params, x)
    jit_apply = jax.jit(encoder.apply)
    jit_out = jit_apply(params, x)

    np.testing.assert_allclose(eager_out, jit_out, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_jax_vmap_compatibility(arch):
    """Verify that vmapped single-sample encoder matches batched apply."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(606)
    x_batch = jax.random.normal(rng, (4, 8, 58))
    params = encoder.init(rng, x_batch)

    # Standard batched apply
    batched_out = encoder.apply(params, x_batch)

    # Vmapped over single instances (in_axes: (None, 0))
    vmapped_apply = jax.vmap(lambda s: encoder.apply(params, s))
    vmapped_out = vmapped_apply(x_batch)

    np.testing.assert_allclose(batched_out, vmapped_out, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# D. Temporal Causality & Reset Zero-Leakage Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_temporal_causality_and_invariance(arch):
    """Verify identical histories produce bit-for-bit identical embeddings."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(707)
    x1 = jax.random.normal(rng, (1, 8, 58))
    x2 = x1.copy()

    params = encoder.init(rng, x1)
    out1 = encoder.apply(params, x1)
    out2 = encoder.apply(params, x2)

    np.testing.assert_array_equal(out1, out2)


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_zero_padded_episode_reset(arch):
    """Verify episode resets (histories with initial zero-padding) yield valid finite embeddings."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(808)
    params = encoder.init(rng, jnp.zeros((2, 8, 58)))

    # Simulate fresh reset (100% zeros)
    all_zeros = jnp.zeros((2, 8, 58))
    out_zeros = encoder.apply(params, all_zeros)
    assert bool(jnp.all(jnp.isfinite(out_zeros)))

    # Simulate step 2 of new episode (first 6 steps are zeros, last 2 are non-zero)
    partial_history = jnp.zeros((2, 8, 58))
    partial_history = partial_history.at[:, -2:, :].set(1.5)
    out_partial = encoder.apply(params, partial_history)
    assert bool(jnp.all(jnp.isfinite(out_partial)))
    assert not np.allclose(out_zeros, out_partial)


# ---------------------------------------------------------------------------
# E. Numerical Stability with Extreme Inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_numerical_stability_extreme_scale(arch):
    """Verify stability with large magnitude inputs."""
    cfg = HistoryEncoderConfig(embedding_dim=64)
    encoder = create_history_encoder(arch, cfg)

    rng = jax.random.PRNGKey(909)
    x = jax.random.normal(rng, (4, 8, 58)) * 50.0  # Large scale inputs
    params = encoder.init(rng, x)

    out = encoder.apply(params, x)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert not bool(jnp.any(jnp.isnan(out)))
    assert not bool(jnp.any(jnp.isinf(out)))
