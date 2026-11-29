"""Comprehensive tests for the MuJoCo G1 Physics Adapter and real physics integration.

Verifies:
1. Model loading from verified local menagerie XML.
2. Exact 23-joint and 29-actuator mappings (including 6 excluded wrists).
3. 58-dimensional observation construction and numerical finiteness.
4. Action shape validation and bounds checking.
5. Physics state changes after stepping (substepping, dynamics evolution).
6. Reward calculation and fall/tilt termination conditions.
7. Initial vectorized reset.
8. Selective per-environment reset.
9. Absence of state leakage across resets.
10. Convention B history alignment with HistoryBuffer.
11. End-to-end integration with RolloutCollector and RolloutBuffer.
12. Multi-step real physics rollout using M4PolicyAdapter.
"""

import pytest
import numpy as np
import jax
import mujoco

from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig
from src.envs.history_wrapper import HistoryConfig
from src.envs.physics_adapter import (
    MuJoCoG1PhysicsAdapter,
    CONTROLLED_ACTUATOR_INDICES,
    EXCLUDED_WRIST_INDICES,
    CONTROLLED_JOINT_NAMES,
    DEFAULT_SCENE_XML,
)
from src.training.collector import UnifiedG1EnvAdapter, RolloutCollector
from src.training.rollout_buffer import RolloutBuffer, RolloutConfig
from src.models.m4_actor_critic import M4ActorCritic, M4PolicyAdapter


# ---------------------------------------------------------------------------
# 1. Model Loading & Verification
# ---------------------------------------------------------------------------

def test_model_loading():
    """Verifies that the G1 model loads cleanly from verified scene.xml."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=2)
    assert adapter.model is not None
    assert adapter.model.nu == 29
    assert adapter.model.nq == 36
    assert adapter.model.nv == 35
    assert len(adapter.data_list) == 2


def test_actuator_and_joint_mapping():
    """Verifies the exact 23-controlled joint mapping and 6 excluded wrist joints."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=1)

    assert len(CONTROLLED_ACTUATOR_INDICES) == 23
    assert len(EXCLUDED_WRIST_INDICES) == 6
    assert len(CONTROLLED_JOINT_NAMES) == 23

    # Ensure mutually exclusive and exhaustive partition of 29 actuators
    all_indices = set(CONTROLLED_ACTUATOR_INDICES) | set(EXCLUDED_WRIST_INDICES)
    assert all_indices == set(range(29))
    assert len(set(CONTROLLED_ACTUATOR_INDICES) & set(EXCLUDED_WRIST_INDICES)) == 0

    # Verify wrist joint names contain 'wrist'
    from src.envs.physics_adapter import ALL_ACTUATOR_NAMES
    for idx in EXCLUDED_WRIST_INDICES:
        assert "wrist" in ALL_ACTUATOR_NAMES[idx]

    # Verify non-wrist joint names do not contain 'wrist'
    for name in CONTROLLED_JOINT_NAMES:
        assert "wrist" not in name


# ---------------------------------------------------------------------------
# 2. Observation Specification & Finiteness
# ---------------------------------------------------------------------------

def test_observation_shape_and_finiteness():
    """Verifies that initial and stepped observations are exactly 58-dimensional and finite."""
    num_envs = 3
    adapter = MuJoCoG1PhysicsAdapter(num_envs=num_envs)

    obs = adapter.reset()
    assert obs.shape == (num_envs, 58)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))

    # Check nominal standing values:
    # 0:3 base angvel near 0
    np.testing.assert_allclose(obs[:, 0:3], 0.0, atol=1e-3)
    # 3:6 projected gravity: for upright robot, z-component is ~ -1.0
    np.testing.assert_allclose(obs[:, 3:5], 0.0, atol=1e-2)
    np.testing.assert_allclose(obs[:, 5], -1.0, atol=1e-2)
    # 9:12 base linvel near 0
    np.testing.assert_allclose(obs[:, 9:12], 0.0, atol=1e-3)
    # 12:35 joint pos error near 0 (since robot is in nominal stand pose)
    np.testing.assert_allclose(obs[:, 12:35], 0.0, atol=1e-3)
    # 35:58 joint velocity near 0
    np.testing.assert_allclose(obs[:, 35:58], 0.0, atol=1e-3)


# ---------------------------------------------------------------------------
# 3. Action Shape & Bound Validation
# ---------------------------------------------------------------------------

def test_action_shape_validation():
    """Verifies that the physics adapter validates action shapes strictly."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=2)

    # Valid shape (2, 23)
    valid_actions = np.zeros((2, 23), dtype=np.float32)
    raw_obs, rewards, dones, info = adapter.step(valid_actions)
    assert raw_obs.shape == (2, 58)

    # Invalid action shape raises ValueError
    with pytest.raises(ValueError, match="Expected actions of shape"):
        adapter.step(np.zeros((2, 29), dtype=np.float32))

    with pytest.raises(ValueError, match="Expected actions of shape"):
        adapter.step(np.zeros((1, 23), dtype=np.float32))


# ---------------------------------------------------------------------------
# 4. Real Physics Dynamics Evolution
# ---------------------------------------------------------------------------

def test_physics_state_changes_after_stepping():
    """Verifies that stepping executes real physics dynamics (qpos/qvel evolve)."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=1)
    adapter.reset()

    initial_qpos = adapter.data_list[0].qpos.copy()
    initial_qvel = adapter.data_list[0].qvel.copy()

    # Apply small non-zero action offsets to leg joints
    actions = np.zeros((1, 23), dtype=np.float32)
    actions[0, 0] = 0.5   # left hip pitch
    actions[0, 3] = 0.5   # left knee

    raw_obs, rewards, dones, info = adapter.step(actions)

    stepped_qpos = adapter.data_list[0].qpos.copy()
    stepped_qvel = adapter.data_list[0].qvel.copy()

    # Physics state must change due to applied actuator torques
    assert not np.allclose(stepped_qpos, initial_qpos)
    assert not np.allclose(stepped_qvel, initial_qvel)
    assert np.all(np.isfinite(raw_obs))


def test_excluded_wrists_remain_at_nominal_zero():
    """Verifies that the 6 excluded wrist actuators are maintained at 0.0 control."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=1)
    adapter.reset()

    # Step with arbitrary actions on controlled joints
    actions = np.ones((1, 23), dtype=np.float32) * 0.2
    adapter.step(actions)

    ctrl = adapter.data_list[0].ctrl
    for wrist_idx in EXCLUDED_WRIST_INDICES:
        assert ctrl[wrist_idx] == 0.0


# ---------------------------------------------------------------------------
# 5. Rewards and Termination Conditions
# ---------------------------------------------------------------------------

def test_reward_and_termination_outputs():
    """Verifies output shapes and values for rewards and terminations."""
    num_envs = 4
    adapter = MuJoCoG1PhysicsAdapter(num_envs=num_envs)
    adapter.reset()

    actions = np.zeros((num_envs, 23), dtype=np.float32)
    raw_obs, rewards, dones, info = adapter.step(actions)

    assert rewards.shape == (num_envs,)
    assert dones.shape == (num_envs,)
    assert rewards.dtype == np.float32
    assert dones.dtype == bool
    assert np.all(np.isfinite(rewards))

    # An upright standing robot with zero actions should not be terminated initially
    assert not np.any(dones)
    # Rewards should be positive (alive + upright + tracking)
    assert np.all(rewards > 0.0)


def test_fall_termination_trigger():
    """Verifies that falling below height threshold triggers done=True."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=1, fall_height_threshold=0.5)
    adapter.reset()

    # Force pelvis position down to 0.2m (below 0.5m threshold)
    adapter.data_list[0].qpos[2] = 0.2
    mujoco.mj_forward(adapter.model, adapter.data_list[0])

    actions = np.zeros((1, 23), dtype=np.float32)
    raw_obs, rewards, dones, info = adapter.step(actions)

    assert dones[0] == True


# ---------------------------------------------------------------------------
# 6. Initial and Selective Reset Lifecycle
# ---------------------------------------------------------------------------

def test_initial_and_selective_reset():
    """Verifies independent, selective reset across vectorized environments."""
    num_envs = 3
    adapter = MuJoCoG1PhysicsAdapter(num_envs=num_envs)
    adapter.reset()

    # Advance environment 1 with actions so its state changes
    actions = np.zeros((num_envs, 23), dtype=np.float32)
    actions[1, 0] = 0.8
    adapter.step(actions)

    # State of env 1 should differ from initial
    qpos_env1_before = adapter.data_list[1].qpos.copy()
    qpos_env0_before = adapter.data_list[0].qpos.copy()

    # Selectively reset only environment 1
    obs_reset = adapter.reset(env_ids=[1])
    assert obs_reset.shape == (1, 58)

    qpos_env1_after = adapter.data_list[1].qpos.copy()
    qpos_env0_after = adapter.data_list[0].qpos.copy()

    # Env 1 must be reset back to nominal standing qpos
    np.testing.assert_allclose(qpos_env1_after, adapter.qpos_stand, atol=1e-3)
    # Env 0 must NOT have changed during selective reset of env 1
    np.testing.assert_array_equal(qpos_env0_after, qpos_env0_before)


def test_no_state_leakage_between_episodes():
    """Verifies that a reset completely purges velocities, controls, and position offsets."""
    adapter = MuJoCoG1PhysicsAdapter(num_envs=1)
    adapter.reset()

    # Disrupt physics violently
    adapter.data_list[0].qvel[:] = 5.0
    adapter.data_list[0].qpos[7:] += 0.5
    mujoco.mj_forward(adapter.model, adapter.data_list[0])

    # Reset
    obs = adapter.reset(env_ids=[0])

    # Check that qvel is zero and qpos is nominal
    assert np.all(adapter.data_list[0].qvel == 0.0)
    np.testing.assert_allclose(adapter.data_list[0].qpos, adapter.qpos_stand, atol=1e-3)
    # Observation joint errors and velocities must be zero
    np.testing.assert_allclose(obs[0, 12:35], 0.0, atol=1e-3)
    np.testing.assert_allclose(obs[0, 35:58], 0.0, atol=1e-3)


# ---------------------------------------------------------------------------
# 7. UnifiedG1EnvAdapter & Convention B History Alignment
# ---------------------------------------------------------------------------

def test_unified_env_adapter_with_physics():
    """Verifies integration of MuJoCoG1PhysicsAdapter into UnifiedG1EnvAdapter."""
    num_envs = 2
    env_cfg = G1EnvConfig(
        model_id="M4",
        num_envs=num_envs,
        history_length=5,
    )
    env = UnifiedG1TerrainEnv(env_cfg)
    physics = MuJoCoG1PhysicsAdapter(num_envs=num_envs)

    env_adapter = UnifiedG1EnvAdapter(env=env, physics_adapter=physics, require_physics=True)

    # Initial reset
    policy_obs = env_adapter.reset()
    current_obs, (obs_h, act_h) = policy_obs

    assert current_obs.shape == (num_envs, 58)
    assert obs_h.shape == (num_envs, 5, 58)
    assert act_h.shape == (num_envs, 5, 23)
    assert np.all(np.isfinite(current_obs))

    # Initial history is zero-padded
    assert np.all(obs_h == 0.0)
    assert np.all(act_h == 0.0)

    # Step 1: Real physics execution
    actions = np.zeros((num_envs, 23), dtype=np.float32)
    next_policy_obs, rewards, dones, info = env_adapter.step(actions)
    next_obs, (next_obs_h, next_act_h) = next_policy_obs

    assert next_obs.shape == (num_envs, 58)
    assert rewards.shape == (num_envs,)
    assert dones.shape == (num_envs,)

    # Verify Convention B alignment: newest transition is stored at index -1
    np.testing.assert_allclose(next_obs_h[:, -1, :], next_obs, atol=1e-5)
    np.testing.assert_allclose(next_act_h[:, -1, :], actions, atol=1e-5)


def test_production_mode_rejects_synthetic():
    """Verifies that require_physics=True rejects accidental use of synthetic transitions."""
    env_cfg = G1EnvConfig(num_envs=1)
    env = UnifiedG1TerrainEnv(env_cfg)

    with pytest.raises(ValueError, match="Synthetic default transition model rejected in production mode"):
        UnifiedG1EnvAdapter(env=env, require_physics=True)


# ---------------------------------------------------------------------------
# 8. End-to-End Rollout with Real Physics and M4 Actor-Critic
# ---------------------------------------------------------------------------

def test_real_physics_rollout_with_m4_policy():
    """Executes a complete trajectory rollout collecting real MuJoCo physics transitions."""
    num_envs = 2
    rollout_len = 6
    obs_dim = 58
    action_dim = 23
    history_len = 5

    # 1. Environment & Physics
    env_cfg = G1EnvConfig(
        model_id="M4",
        num_envs=num_envs,
        history_length=history_len,
    )
    env = UnifiedG1TerrainEnv(env_cfg)
    physics = MuJoCoG1PhysicsAdapter(num_envs=num_envs)
    env_adapter = UnifiedG1EnvAdapter(env=env, physics_adapter=physics, require_physics=True)

    # 2. Rollout Buffer
    rollout_cfg = RolloutConfig(
        num_envs=num_envs,
        rollout_length=rollout_len,
        obs_dim=obs_dim,
        action_dim=action_dim,
        history_length=history_len,
    )
    buffer = RolloutBuffer(rollout_cfg)

    # 3. M4 Actor-Critic Policy Adapter
    init_policy_obs = env_adapter.reset()
    model = M4ActorCritic(
        architecture="mlp",
        action_dim=action_dim,
        share_feature_extractor=True,
    )
    variables = model.init(jax.random.PRNGKey(42), init_policy_obs)
    policy_adapter = M4PolicyAdapter(model=model, variables=variables, jit_compile=True)

    # 4. Rollout Collector
    collector = RolloutCollector(
        env=env_adapter,
        policy=policy_adapter,
        buffer=buffer,
    )

    batch = collector.collect()

    # Validate collected RolloutBatch
    assert batch.current_obs.shape == (rollout_len, num_envs, obs_dim)
    assert batch.obs_history.shape == (rollout_len, num_envs, history_len, obs_dim)
    assert batch.act_history.shape == (rollout_len, num_envs, history_len, action_dim)
    assert batch.actions.shape == (rollout_len, num_envs, action_dim)
    assert batch.rewards.shape == (rollout_len, num_envs)
    assert batch.dones.shape == (rollout_len, num_envs)
    assert batch.values.shape == (rollout_len, num_envs)
    assert batch.log_probs.shape == (rollout_len, num_envs)
    assert batch.advantages.shape == (rollout_len, num_envs)
    assert batch.returns.shape == (rollout_len, num_envs)

    # Check finite values across all collected real physics tensors
    assert np.all(np.isfinite(batch.current_obs))
    assert np.all(np.isfinite(batch.actions))
    assert np.all(np.isfinite(batch.rewards))
    assert np.all(np.isfinite(batch.values))
    assert np.all(np.isfinite(batch.advantages))
    assert np.all(np.isfinite(batch.returns))
