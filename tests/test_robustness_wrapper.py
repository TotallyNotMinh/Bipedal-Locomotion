"""Unit tests for Strong Push Recovery & Slippery-Floor wrapper and domain randomizer."""

from pathlib import Path
import numpy as np
import pytest

from src.envs.g1_robustness import (
    G1RobustnessWrapper,
    RobustnessConfig,
    apply_fixed_floor_friction,
    make_robust_domain_randomizer,
)
from src.training.m1_trainer import load_ppo_config


def test_robust_domain_randomizer_samples_wide_slippery_friction():
    import jax
    from mujoco_playground import registry

    env = registry.load("G1JoystickFlatTerrain")
    cfg = RobustnessConfig(friction_range=(0.12, 1.10), torso_mass_range=(-2.0, 3.0))
    rand_fn = make_robust_domain_randomizer(cfg)

    rngs = jax.random.split(jax.random.PRNGKey(0), 64)
    rand_model, in_axes = rand_fn(env.mjx_model, rngs)

    frictions = np.asarray(rand_model.pair_friction[:, 0, 0])
    assert frictions.shape == (64,)
    assert float(frictions.min()) >= 0.12 - 1e-5
    assert float(frictions.max()) <= 1.10 + 1e-5
    # Verify slippery values (< 0.35) are genuinely sampled
    assert np.any(frictions < 0.35)
    assert in_axes.pair_friction == 0


def test_robustness_wrapper_scripted_push_and_multiskill_compatibility():
    import jax
    import jax.numpy as jp
    from mujoco_playground import registry
    from src.envs.g1_multiskill_env import G1MultiSkillFlatWrapper, MultiSkillConfig

    base_env = registry.load("G1JoystickFlatTerrain")
    apply_fixed_floor_friction(base_env, 0.18)
    assert float(base_env.mj_model.pair_friction[0, 0]) == pytest.approx(0.18, abs=1e-5)

    rob_cfg = RobustnessConfig(
        push_enabled=False,
        scripted_push_step=1,
        scripted_push_vel_xy=(0.0, 2.5),
    )
    rob_env = G1RobustnessWrapper(base_env, config=rob_cfg)
    ms_env = G1MultiSkillFlatWrapper(rob_env, config=MultiSkillConfig())

    state = jax.jit(ms_env.reset)(jax.random.PRNGKey(0))
    assert state.obs["state"].shape == (107,)
    assert "steps_since_push" in state.info

    action = jp.zeros(ms_env.action_size, dtype=jp.float32)
    next_state = jax.jit(ms_env.step)(state, action)
    assert np.isfinite(float(next_state.reward))
    assert int(next_state.info["steps_since_push"]) == 0
    assert float(next_state.metrics["reward/push_recovery"]) >= 0.0


def test_robust_yaml_loads_and_points_to_v3_checkpoint():
    cfg_path = Path("configs/ppo_m1_multiskill_robust.yaml")
    assert cfg_path.exists()
    cfg = load_ppo_config(cfg_path)
    assert cfg["robustness"]["enabled"] is True
    assert cfg["robustness"]["friction_range"] == [0.12, 1.10]
    assert cfg["robustness"]["push_magnitude_range"] == [0.5, 3.8]
    assert cfg["warm_start"]["enabled"] is True
    assert Path(cfg["warm_start"]["params_path"]).exists()
