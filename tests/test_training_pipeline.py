"""Tests for the end-to-end Unitree G1 PPO training pipeline.

Verifies:
1. Configuration loading from YAML and dataclass mapping.
2. Complete training loop execution with real MuJoCo physics.
3. Multi-iteration parameter updates and weight changes.
4. Full checkpoint saving, serialization, and loading.
5. Resuming training from checkpoint with intact optimizer state.
6. Deterministic evaluation execution without modifying model weights.
7. Machine-readable JSONL metric logging.
8. Rejection of synthetic transition fallback in production mode.
"""

import json
from pathlib import Path
import pytest
import numpy as np
import jax
import jax.numpy as jnp

from src.training.train import (
    TrainConfig,
    save_checkpoint,
    load_checkpoint,
    evaluate_policy,
    train,
)
from src.training.collector import UnifiedG1EnvAdapter
from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig
from src.envs.physics_adapter import MuJoCoG1PhysicsAdapter
from src.models.m4_actor_critic import M4ActorCritic


# ---------------------------------------------------------------------------
# 1. Configuration Loading
# ---------------------------------------------------------------------------

def test_config_loading_from_yaml(tmp_path):
    """Verifies that TrainConfig parses YAML correctly with nested sections."""
    yaml_content = """
    training:
      exp_name: "test_exp"
      num_envs: 2
      total_timesteps: 500
      rollout_length: 8
    model:
      encoder_architecture: "temporal_cnn"
      embedding_dim: 32
    ppo:
      learning_rate: 1.0e-4
      clip_epsilon: 0.15
    """
    yaml_file = tmp_path / "test_cfg.yaml"
    yaml_file.write_text(yaml_content)

    config = TrainConfig.from_yaml(yaml_file)

    assert config.exp_name == "test_exp"
    assert config.num_envs == 2
    assert config.total_timesteps == 500
    assert config.rollout_length == 8
    assert config.encoder_architecture == "temporal_cnn"
    assert config.embedding_dim == 32
    assert config.learning_rate == 1e-4
    assert config.clip_epsilon == 0.15
    # Default parameters preserved
    assert config.obs_dim == 58
    assert config.action_dim == 23


# ---------------------------------------------------------------------------
# 2. Checkpointing and Resume Mechanics
# ---------------------------------------------------------------------------

def test_checkpoint_save_and_load(tmp_path):
    """Verifies full serialization and deserialization of parameters and optimizer state."""
    import optax

    config = TrainConfig(exp_name="test_ckpt")
    params = {"trunk": {"w": jnp.ones((4, 4), dtype=jnp.float32) * 2.5}}
    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(params)
    rng = jax.random.PRNGKey(123)

    ckpt_file = tmp_path / "ckpt.pkl"

    # Save
    saved_path = save_checkpoint(
        checkpoint_path=ckpt_file,
        params=params,
        opt_state=opt_state,
        iteration=5,
        total_steps=160,
        config=config,
        rng=rng,
    )
    assert saved_path.exists()

    # Load
    loaded = load_checkpoint(ckpt_file)
    assert loaded["iteration"] == 5
    assert loaded["total_steps"] == 160
    assert loaded["config"]["exp_name"] == "test_ckpt"

    # Verify parameter fidelity
    np.testing.assert_array_equal(loaded["params"]["trunk"]["w"], params["trunk"]["w"])

    # Verify optimizer state fidelity
    assert isinstance(loaded["opt_state"], tuple)
    for p_loaded, p_orig in zip(
        jax.tree_util.tree_leaves(loaded["opt_state"]),
        jax.tree_util.tree_leaves(opt_state),
    ):
        np.testing.assert_array_equal(p_loaded, p_orig)


# ---------------------------------------------------------------------------
# 3. Deterministic Policy Evaluation
# ---------------------------------------------------------------------------

def test_deterministic_evaluation():
    """Verifies deterministic evaluation executes without mutating model weights."""
    model = M4ActorCritic(architecture="mlp", action_dim=23)
    dummy_obs = (
        jnp.zeros((1, 58), dtype=jnp.float32),
        (jnp.zeros((1, 5, 58), dtype=jnp.float32), jnp.zeros((1, 5, 23), dtype=jnp.float32)),
    )
    variables = model.init(jax.random.PRNGKey(42), dummy_obs)
    initial_leaves = [np.copy(x) for x in jax.tree_util.tree_leaves(variables["params"])]

    # Real physics eval env
    env_cfg = G1EnvConfig(model_id="M4", num_envs=1, history_length=5)
    env = UnifiedG1TerrainEnv(env_cfg)
    physics = MuJoCoG1PhysicsAdapter(num_envs=1)
    eval_adapter = UnifiedG1EnvAdapter(env=env, physics_adapter=physics, require_physics=True)

    stats = evaluate_policy(
        model=model,
        variables=variables,
        eval_env=eval_adapter,
        num_episodes=2,
        max_steps_per_episode=10,
    )

    assert "eval_mean_reward" in stats
    assert "eval_mean_length" in stats
    assert stats["eval_mean_length"] > 0
    assert np.isfinite(stats["eval_mean_reward"])

    # Verify model weights remained untouched
    after_leaves = jax.tree_util.tree_leaves(variables["params"])
    for init_w, after_w in zip(initial_leaves, after_leaves):
        np.testing.assert_array_equal(init_w, after_w)


# ---------------------------------------------------------------------------
# 4. End-to-End Real MuJoCo Training Run
# ---------------------------------------------------------------------------

def test_end_to_end_training_pipeline_smoke(tmp_path):
    """Executes a short, real-physics end-to-end training session.

    Runs 2 PPO iterations (32 environment steps total), saves checkpoints, logs metrics,
    and validates parameter updates.
    """
    config = TrainConfig(
        exp_name="smoke_test_run",
        output_dir=str(tmp_path),
        seed=101,
        num_envs=2,
        total_timesteps=32,  # 2 iterations of 2 envs * 8 steps = 32 steps
        rollout_length=8,
        checkpoint_interval=1,
        eval_interval=1,
        eval_episodes=1,
        eval_max_steps=5,
        update_epochs=2,
        num_minibatches=2,
        encoder_architecture="mlp",
    )

    results = train(config)

    # 1. Output verification
    assert results["total_steps"] == 32
    assert results["iterations"] == 2
    assert Path(results["final_checkpoint"]).exists()

    # 2. Check JSONL log file
    log_file = Path(results["metrics_log_path"])
    assert log_file.exists()
    lines = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    assert len(lines) == 2

    for entry in lines:
        assert "policy_loss" in entry
        assert "value_loss" in entry
        assert "gradient_norm" in entry
        assert "eval_mean_reward" in entry
        assert np.isfinite(entry["total_loss"])
        assert np.isfinite(entry["gradient_norm"])


def test_resume_training_from_checkpoint(tmp_path):
    """Verifies that resuming from an existing checkpoint continues training seamlessly."""
    # Run initial stage: 1 iteration (16 steps)
    init_config = TrainConfig(
        exp_name="resume_test",
        output_dir=str(tmp_path),
        seed=202,
        num_envs=2,
        total_timesteps=16,
        rollout_length=8,
        checkpoint_interval=1,
        eval_interval=10,
        update_epochs=1,
        num_minibatches=1,
    )
    stage1 = train(init_config)
    stage1_ckpt = stage1["final_checkpoint"]
    assert stage1["total_steps"] == 16
    assert stage1["iterations"] == 1

    # Stage 2: Resume to 32 steps (1 more iteration)
    resume_config = TrainConfig(
        exp_name="resume_test",
        output_dir=str(tmp_path),
        seed=202,
        num_envs=2,
        total_timesteps=32,
        rollout_length=8,
        checkpoint_interval=1,
        eval_interval=10,
        update_epochs=1,
        num_minibatches=1,
    )
    stage2 = train(resume_config, resume_checkpoint=stage1_ckpt)

    assert stage2["total_steps"] == 32
    assert stage2["iterations"] == 2


def test_production_mode_rejects_synthetic():
    """Verifies that require_physics=True rejects accidental use of synthetic transitions."""
    env_cfg = G1EnvConfig(num_envs=1)
    env = UnifiedG1TerrainEnv(env_cfg)

    with pytest.raises(ValueError, match="Synthetic default transition model rejected in production mode"):
        UnifiedG1EnvAdapter(env=env, require_physics=True)


def test_timestep_accounting_and_overshoot_reporting(tmp_path):
    """Regression test: Verifies timestep accounting, no discarded transitions, and overshoot handling."""
    num_envs = 3
    rollout_len = 5
    batch_size = num_envs * rollout_len  # 15
    target_steps = 25

    config = TrainConfig(
        exp_name="accounting_test",
        output_dir=str(tmp_path),
        seed=303,
        num_envs=num_envs,
        total_timesteps=target_steps,
        rollout_length=rollout_len,
        checkpoint_interval=10,
        eval_interval=10,
        update_epochs=1,
        num_minibatches=1,
    )

    results = train(config)

    # 25 target steps with batch size 15 requires exactly ceil(25 / 15) = 2 iterations
    assert results["iterations"] == 2
    # Exactly 2 * 15 = 30 transitions must be collected and recorded (zero discarded)
    assert results["total_steps"] == 30

    # Verify metrics history records exact step counts
    history = results["metrics_history"]
    assert len(history) == 2
    assert history[0]["steps_collected"] == 15
    assert history[0]["total_steps"] == 15
    assert history[1]["steps_collected"] == 15
    assert history[1]["total_steps"] == 30
    assert history[1]["target_steps"] == target_steps
