"""Unit tests for the Vectorized JAX/MJX PPO Training Pipeline."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig
from src.models import HistoryEncoderConfig, M4ActorCritic
from src.training.m4_mjx_ppo import (
    MJXPPOTrainer,
    MJXTrainConfig,
    compute_gae,
    evaluate_mjx_policy,
)


def test_compute_gae():
    horizon = 16
    batch_size = 4
    rewards = jnp.ones((horizon, batch_size), dtype=jnp.float32)
    dones = jnp.zeros((horizon, batch_size), dtype=jnp.float32)
    values = jnp.ones((horizon, batch_size), dtype=jnp.float32)
    last_val = jnp.ones(batch_size, dtype=jnp.float32)

    advantages, returns = compute_gae(rewards, dones, values, last_val, gamma=0.99, gae_lambda=0.95)
    assert advantages.shape == (horizon, batch_size)
    assert returns.shape == (horizon, batch_size)
    assert not jnp.isnan(advantages).any()
    assert not jnp.isnan(returns).any()


def test_mjx_ppo_smoke():
    cfg = MJXTrainConfig(
        num_envs=4,
        rollout_length=8,
        total_timesteps=32,
        update_epochs=1,
        num_minibatches=2,
    )
    env_cfg = M4MJXConfig(obs_dim=58, action_dim=23)
    env = M4G1MJXEnv(env_cfg)

    model = M4ActorCritic(
        architecture="mlp",
        config=HistoryEncoderConfig(embedding_dim=64),
        action_dim=23,
        init_std=0.35,
        share_feature_extractor=True,
    )

    rng = jax.random.PRNGKey(42)
    rng_init, rng_reset = jax.random.split(rng)
    init_state = jax.vmap(env.reset)(jax.random.split(rng_reset, cfg.num_envs))
    policy_input = (init_state.obs, (init_state.obs_history, init_state.act_history))
    init_vars = model.init(rng_init, policy_input)

    trainer = MJXPPOTrainer(cfg, env, model, init_vars["params"])

    # Collect rollout
    state, batch, rng = trainer.collect_rollout(init_state, trainer.params, rng)
    assert batch.obs.shape == (cfg.num_envs * cfg.rollout_length, 58)
    assert batch.actions.shape == (cfg.num_envs * cfg.rollout_length, 23)

    # Train step
    metrics = trainer.train_step(batch)
    assert "total_loss" in metrics
    assert "actor_loss" in metrics
    assert "critic_loss" in metrics

    # Deterministic evaluation (1 episode, 10 steps)
    eval_res = evaluate_mjx_policy(env, model, trainer.params, num_episodes=1, max_steps=10)
    assert "mean_steps" in eval_res
    assert eval_res["mean_steps"] <= 10


def test_sampling_std_matches_log_prob_std():
    """Regression test: actions must be sampled with the SAME std used in the log-prob.

    The model returns std (already exponentiated). The legacy trainer applied exp() again,
    sampling with exp(0.35)=1.42 while computing log-probs with 0.35.
    """
    cfg = MJXTrainConfig(num_envs=4, rollout_length=8, total_timesteps=32)
    env = M4G1MJXEnv(M4MJXConfig(obs_dim=58, action_dim=23))
    model = M4ActorCritic(
        architecture="mlp",
        config=HistoryEncoderConfig(embedding_dim=16),
        action_dim=23,
        init_std=0.35,
        share_feature_extractor=False,
    )
    n = 4096
    obs = jnp.zeros((n, 58)); oh = jnp.zeros((n, 5, 58)); ah = jnp.zeros((n, 5, 23))
    params = model.init(jax.random.PRNGKey(0), (obs[:1], (oh[:1], ah[:1])))["params"]
    trainer = MJXPPOTrainer(cfg, env, model, params)
    action, logp, _ = trainer.sample_action(params, obs, oh, ah, jax.random.PRNGKey(1))
    mean, std, _ = model.apply({"params": params}, (obs, (oh, ah)))
    emp_std = float(jnp.std(action - mean))
    assert abs(emp_std - 0.35) < 0.02, emp_std
    # Freshly collected data must give ratio == 1 under the same params
    from src.models import gaussian_log_prob
    np.testing.assert_allclose(np.asarray(logp), np.asarray(gaussian_log_prob(action, mean, std)), rtol=1e-5, atol=1e-4)
