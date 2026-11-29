"""Comprehensive unit and integration tests for M4 Actor-Critic and M4PolicyAdapter.

Verifies:
1. Output shapes for batched and unbatched policy observations.
2. Shared vs. unshared feature extractor configurations.
3. MLP, Temporal CNN, and GRU history encoders inside M4ActorCritic.
4. Analytical Gaussian log-probability and entropy correctness.
5. Deterministic sampling reproducibility with PRNGKey.
6. Gradient flow via reverse-mode autodiff through actor, critic, and history encoder trunks.
7. JIT compilation compatibility.
8. M4PolicyAdapter protocol compliance and seamless integration with RolloutCollector and RolloutBuffer.
"""

import pytest
import numpy as np
import jax
import jax.numpy as jnp

from src.models.history_encoders.config import HistoryEncoderConfig
from src.envs.history_wrapper import HistoryConfig
from src.models.m4_actor_critic import (
    M4Actor,
    M4Critic,
    M4ActorCritic,
    M4PolicyAdapter,
    gaussian_log_prob,
    gaussian_entropy,
    sample_gaussian,
)
from src.training.collector import PolicyAdapter, RolloutCollector
from src.training.rollout_buffer import RolloutBuffer, RolloutConfig


@pytest.fixture
def dummy_obs_shapes():
    """Environment dimensions corresponding to verified custom UnifiedG1TerrainEnv."""
    return {
        "num_envs": 4,
        "obs_dim": 58,
        "action_dim": 23,
        "history_len": 5,
    }


@pytest.fixture
def dummy_policy_obs(dummy_obs_shapes):
    """Constructs a valid policy observation tuple matching environment output."""
    B = dummy_obs_shapes["num_envs"]
    D_o = dummy_obs_shapes["obs_dim"]
    D_a = dummy_obs_shapes["action_dim"]
    K = dummy_obs_shapes["history_len"]

    current_obs = jnp.ones((B, D_o), dtype=jnp.float32)
    obs_h = jnp.ones((B, K, D_o), dtype=jnp.float32) * 0.5
    act_h = jnp.ones((B, K, D_a), dtype=jnp.float32) * 0.2
    return (current_obs, (obs_h, act_h))


# ---------------------------------------------------------------------------
# 1. Analytical Gaussian Math Tests
# ---------------------------------------------------------------------------

def test_gaussian_log_prob_analytical():
    """Verifies that gaussian_log_prob matches hand-computed analytical formula."""
    mean = jnp.array([[0.0, 1.0]], dtype=jnp.float32)
    std = jnp.array([[1.0, 2.0]], dtype=jnp.float32)
    action = jnp.array([[0.0, 1.0]], dtype=jnp.float32)

    # For dim 0 (action=0, mean=0, std=1):
    # -0.5 * (0 + 2*log(1) + log(2*pi)) = -0.5 * log(2*pi)
    term0 = -0.5 * np.log(2.0 * np.pi)

    # For dim 1 (action=1, mean=1, std=2):
    # -0.5 * (0 + 2*log(2) + log(2*pi)) = -log(2) - 0.5 * log(2*pi)
    term1 = -np.log(2.0) - 0.5 * np.log(2.0 * np.pi)

    expected = np.array([term0 + term1], dtype=np.float32)
    computed = gaussian_log_prob(action, mean, std)

    np.testing.assert_allclose(computed, expected, rtol=1e-5, atol=1e-5)
    assert computed.shape == (1,)


def test_gaussian_entropy_analytical():
    """Verifies that gaussian_entropy matches hand-computed analytical differential entropy."""
    std = jnp.array([[1.0, 2.0]], dtype=jnp.float32)

    # H(X) = log(std) + 0.5 * (1 + log(2*pi))
    ent0 = np.log(1.0) + 0.5 * (1.0 + np.log(2.0 * np.pi))
    ent1 = np.log(2.0) + 0.5 * (1.0 + np.log(2.0 * np.pi))
    expected = np.array([ent0 + ent1], dtype=np.float32)

    computed = gaussian_entropy(std)
    np.testing.assert_allclose(computed, expected, rtol=1e-5, atol=1e-5)
    assert computed.shape == (1,)


def test_sample_gaussian_reproducibility():
    """Verifies PRNG-controlled sampling reproducibility and stochasticity."""
    mean = jnp.zeros((4, 23), dtype=jnp.float32)
    std = jnp.ones((4, 23), dtype=jnp.float32)

    rng1 = jax.random.PRNGKey(42)
    rng2 = jax.random.PRNGKey(42)
    rng3 = jax.random.PRNGKey(100)

    act1, lp1 = sample_gaussian(rng1, mean, std)
    act2, lp2 = sample_gaussian(rng2, mean, std)
    act3, lp3 = sample_gaussian(rng3, mean, std)

    # Same seed -> exact same sample and log_prob
    np.testing.assert_array_equal(act1, act2)
    np.testing.assert_array_equal(lp1, lp2)

    # Different seed -> distinct samples
    assert not np.allclose(act1, act3)
    assert not np.allclose(lp1, lp3)


# ---------------------------------------------------------------------------
# 2. Output Shapes & Architectures (MLP, Temporal CNN, GRU)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["mlp", "temporal_cnn", "gru"])
@pytest.mark.parametrize("share_extractor", [True, False])
def test_actor_critic_shapes_and_forward(dummy_policy_obs, dummy_obs_shapes, arch, share_extractor):
    """Verifies output shapes across encoder architectures and sharing options."""
    B = dummy_obs_shapes["num_envs"]
    D_a = dummy_obs_shapes["action_dim"]

    model = M4ActorCritic(
        architecture=arch,
        action_dim=D_a,
        share_feature_extractor=share_extractor,
    )

    rng = jax.random.PRNGKey(0)
    init_rng, step_rng = jax.random.split(rng)
    variables = model.init(init_rng, dummy_policy_obs)

    # 1. Forward call __call__
    mean, std, value = model.apply(variables, dummy_policy_obs)
    assert mean.shape == (B, D_a)
    assert std.shape == (B, D_a)
    assert value.shape == (B,)
    assert jnp.all(jnp.isfinite(mean))
    assert jnp.all(jnp.isfinite(std))
    assert jnp.all(jnp.isfinite(value))
    assert jnp.all(std > 0.0)

    # 2. get_action_and_value
    action, log_prob, val = model.apply(
        variables, dummy_policy_obs, step_rng, method=model.get_action_and_value
    )
    assert action.shape == (B, D_a)
    assert log_prob.shape == (B,)
    assert val.shape == (B,)
    assert jnp.all(jnp.isfinite(action))
    assert jnp.all(jnp.isfinite(log_prob))
    assert jnp.all(jnp.isfinite(val))

    # 3. evaluate_action
    eval_lp, eval_ent, eval_val = model.apply(
        variables, dummy_policy_obs, action, method=model.evaluate_action
    )
    assert eval_lp.shape == (B,)
    assert eval_ent.shape == (B,)
    assert eval_val.shape == (B,)
    np.testing.assert_allclose(eval_lp, log_prob, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(eval_val, val, rtol=1e-5, atol=1e-5)

    # 4. evaluate_value
    only_val = model.apply(variables, dummy_policy_obs, method=model.evaluate_value)
    assert only_val.shape == (B,)
    np.testing.assert_allclose(only_val, val, rtol=1e-5, atol=1e-5)


def test_actor_critic_unbatched_support():
    """Verifies that M4ActorCritic functions seamlessly on unbatched (single-instance) observations."""
    current_obs = jnp.ones((58,), dtype=jnp.float32)
    obs_h = jnp.ones((5, 58), dtype=jnp.float32)
    act_h = jnp.ones((5, 23), dtype=jnp.float32)
    unbatched_obs = (current_obs, (obs_h, act_h))

    model = M4ActorCritic(action_dim=23)
    variables = model.init(jax.random.PRNGKey(0), unbatched_obs)

    mean, std, value = model.apply(variables, unbatched_obs)
    assert mean.shape == (23,)
    assert std.shape == (23,)
    assert value.shape == ()


# ---------------------------------------------------------------------------
# 3. Standalone M4Actor and M4Critic Modules
# ---------------------------------------------------------------------------

def test_standalone_actor_and_critic(dummy_policy_obs, dummy_obs_shapes):
    """Verifies standalone M4Actor and M4Critic operate independently."""
    B = dummy_obs_shapes["num_envs"]
    D_a = dummy_obs_shapes["action_dim"]

    actor = M4Actor(action_dim=D_a)
    critic = M4Critic()

    rng = jax.random.PRNGKey(123)
    rng_a, rng_c, rng_sample = jax.random.split(rng, 3)

    actor_vars = actor.init(rng_a, dummy_policy_obs)
    critic_vars = critic.init(rng_c, dummy_policy_obs)

    # Actor test
    mean, std = actor.apply(actor_vars, dummy_policy_obs)
    assert mean.shape == (B, D_a)
    assert std.shape == (B, D_a)

    act, lp = actor.apply(actor_vars, dummy_policy_obs, rng_sample, method=actor.sample_action)
    assert act.shape == (B, D_a)
    assert lp.shape == (B,)

    # Critic test
    val = critic.apply(critic_vars, dummy_policy_obs)
    assert val.shape == (B,)


# ---------------------------------------------------------------------------
# 4. Reverse-Mode Autodiff and Gradient Flow
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("share_extractor", [True, False])
def test_gradient_flow_to_feature_extractor(dummy_policy_obs, dummy_obs_shapes, share_extractor):
    """Verifies that policy and value loss gradients propagate into M4 encoder parameters."""
    model = M4ActorCritic(
        architecture="mlp",
        action_dim=dummy_obs_shapes["action_dim"],
        share_feature_extractor=share_extractor,
    )
    rng = jax.random.PRNGKey(7)
    variables = model.init(rng, dummy_policy_obs)

    dummy_actions = jnp.zeros((dummy_obs_shapes["num_envs"], dummy_obs_shapes["action_dim"]))

    def loss_fn(params):
        log_prob, entropy, value = model.apply(
            {"params": params},
            dummy_policy_obs,
            dummy_actions,
            method=model.evaluate_action,
        )
        # Combined actor-critic loss surrogate
        policy_loss = -jnp.mean(log_prob) - 0.01 * jnp.mean(entropy)
        value_loss = 0.5 * jnp.mean(jnp.square(value - 1.0))
        return policy_loss + value_loss

    grads = jax.grad(loss_fn)(variables["params"])

    # Traverse gradient PyTree and verify non-zero gradients in encoder
    grad_leaves = jax.tree_util.tree_leaves(grads)
    assert len(grad_leaves) > 0
    for g in grad_leaves:
        assert jnp.all(jnp.isfinite(g))

    if share_extractor:
        # Encoder params are under params['feature_extractor']['encoder']
        encoder_grads = grads["feature_extractor"]["encoder"]
        encoder_leaves = jax.tree_util.tree_leaves(encoder_grads)
        assert any(jnp.any(jnp.abs(g) > 1e-7) for g in encoder_leaves)
    else:
        # Separate actor and critic encoders
        actor_enc_grads = grads["actor"]["feature_extractor"]["encoder"]
        critic_enc_grads = grads["critic"]["feature_extractor"]["encoder"]
        assert any(jnp.any(jnp.abs(g) > 1e-7) for g in jax.tree_util.tree_leaves(actor_enc_grads))
        assert any(jnp.any(jnp.abs(g) > 1e-7) for g in jax.tree_util.tree_leaves(critic_enc_grads))


# ---------------------------------------------------------------------------
# 5. JIT Compilation
# ---------------------------------------------------------------------------

def test_jit_compilation(dummy_policy_obs, dummy_obs_shapes):
    """Verifies that M4ActorCritic methods can be compiled via jax.jit."""
    model = M4ActorCritic(action_dim=dummy_obs_shapes["action_dim"])
    rng = jax.random.PRNGKey(99)
    init_rng, step_rng = jax.random.split(rng)
    variables = model.init(init_rng, dummy_policy_obs)

    @jax.jit
    def jitted_step(vars_dict, obs, key):
        return model.apply(vars_dict, obs, key, method=model.get_action_and_value)

    @jax.jit
    def jitted_eval(vars_dict, obs):
        return model.apply(vars_dict, obs, method=model.evaluate_value)

    # First run (compiles)
    act1, lp1, val1 = jitted_step(variables, dummy_policy_obs, step_rng)
    eval_val1 = jitted_eval(variables, dummy_policy_obs)

    # Second run (cached)
    act2, lp2, val2 = jitted_step(variables, dummy_policy_obs, step_rng)
    eval_val2 = jitted_eval(variables, dummy_policy_obs)

    np.testing.assert_array_equal(act1, act2)
    np.testing.assert_array_equal(lp1, lp2)
    np.testing.assert_array_equal(val1, val2)
    np.testing.assert_array_equal(val1, eval_val1)


# ---------------------------------------------------------------------------
# 6. M4PolicyAdapter Protocol Compliance & Rollout Collector Integration
# ---------------------------------------------------------------------------

def test_m4_policy_adapter_protocol_compliance(dummy_policy_obs, dummy_obs_shapes):
    """Verifies that M4PolicyAdapter satisfies the PolicyAdapter protocol."""
    B = dummy_obs_shapes["num_envs"]
    D_a = dummy_obs_shapes["action_dim"]

    model = M4ActorCritic(action_dim=D_a)
    variables = model.init(jax.random.PRNGKey(0), dummy_policy_obs)
    adapter = M4PolicyAdapter(model=model, variables=variables, jit_compile=True)

    assert isinstance(adapter, PolicyAdapter)

    # Test step output types and shapes
    actions, log_probs, values = adapter.step(dummy_policy_obs)
    assert isinstance(actions, np.ndarray)
    assert isinstance(log_probs, np.ndarray)
    assert isinstance(values, np.ndarray)
    assert actions.dtype == np.float32
    assert log_probs.dtype == np.float32
    assert values.dtype == np.float32
    assert actions.shape == (B, D_a)
    assert log_probs.shape == (B,)
    assert values.shape == (B,)

    # Test evaluate_value output
    bootstrap_vals = adapter.evaluate_value(dummy_policy_obs)
    assert isinstance(bootstrap_vals, np.ndarray)
    assert bootstrap_vals.shape == (B,)
    assert bootstrap_vals.dtype == np.float32


def test_m4_policy_adapter_rollout_collector_integration():
    """End-to-end integration test: M4PolicyAdapter + RolloutCollector + RolloutBuffer.

    Executes a complete multi-step trajectory collection using a vectorized mock environment,
    records full transitions into RolloutBuffer, computes GAE advantages, and validates the batch.
    """
    from tests.test_rollout_collector import DeterministicMockEnv

    num_envs = 4
    rollout_len = 8
    obs_dim = 58
    action_dim = 23
    history_len = 5

    env = DeterministicMockEnv(
        num_envs=num_envs,
        obs_dim=obs_dim,
        action_dim=action_dim,
        history_length=history_len,
    )

    rollout_cfg = RolloutConfig(
        num_envs=num_envs,
        rollout_length=rollout_len,
        obs_dim=obs_dim,
        action_dim=action_dim,
        history_length=history_len,
        gamma=0.99,
        gae_lambda=0.95,
    )
    buffer = RolloutBuffer(rollout_cfg)

    # Initialize M4ActorCritic
    init_obs = env.reset()
    model = M4ActorCritic(
        architecture="mlp",
        action_dim=action_dim,
        share_feature_extractor=True,
    )
    variables = model.init(jax.random.PRNGKey(101), init_obs)
    policy_adapter = M4PolicyAdapter(model=model, variables=variables, jit_compile=True)

    # Run RolloutCollector
    collector = RolloutCollector(
        env=env,
        policy=policy_adapter,
        buffer=buffer,
    )

    batch = collector.collect()

    # Validate output RolloutBatch
    assert batch.current_obs.shape == (rollout_len, num_envs, obs_dim)
    assert batch.obs_history.shape == (rollout_len, num_envs, history_len, obs_dim)
    assert batch.act_history.shape == (rollout_len, num_envs, history_len, action_dim)
    assert batch.actions.shape == (rollout_len, num_envs, action_dim)
    assert batch.log_probs.shape == (rollout_len, num_envs)
    assert batch.values.shape == (rollout_len, num_envs)
    assert batch.advantages.shape == (rollout_len, num_envs)
    assert batch.returns.shape == (rollout_len, num_envs)

    # Verify numerical finiteness across all tensors
    assert np.all(np.isfinite(batch.actions))
    assert np.all(np.isfinite(batch.log_probs))
    assert np.all(np.isfinite(batch.values))
    assert np.all(np.isfinite(batch.advantages))
    assert np.all(np.isfinite(batch.returns))
