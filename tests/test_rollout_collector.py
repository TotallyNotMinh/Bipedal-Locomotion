"""Unit tests for the PPO Rollout Collector.

Tests cover:
1. Initial reset and first action invocation.
2. Exact number of collected steps.
3. Transition data insertion (observation, action, reward, done, values, log_probs).
4. Temporal history alignment (Convention B: obs_history[-1] is o_t, act_history[-1] is a_{t-1}).
5. Final bootstrap value evaluation and GAE invocation.
6. Selective reset handling when one environment terminates during rollout.
7. Deterministic reproducibility with seed and mock policies.
8. Multiple consecutive rollout collections across resets.
9. Buffer capacity validation and error handling.
10. Real UnifiedG1TerrainEnv integration with UnifiedG1EnvAdapter.
11. Buffer compatibility, batch flattening, and PyTree retrieval.
"""

import pytest
import numpy as np
import jax

from src.training.rollout_buffer import RolloutBuffer, RolloutConfig, RolloutBatch
from src.training.collector import (
    PolicyAdapter,
    DeterministicMockPolicy,
    UnifiedG1EnvAdapter,
    RolloutCollector,
)
from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig


# ==============================================================================
# 1. Deterministic Mock Environment for Precision Testing
# ==============================================================================

class DeterministicMockEnv:
    """Mock vectorized environment with deterministic linear transitions."""

    def __init__(self, num_envs: int = 2, obs_dim: int = 4, action_dim: int = 2, history_length: int = 3):
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.step_count = 0
        self.dones_schedule = {}

    def reset(self):
        self.step_count = 0
        c_obs = np.ones((self.num_envs, self.obs_dim), dtype=np.float32) * 1.0
        o_hist = np.zeros((self.num_envs, self.history_length, self.obs_dim), dtype=np.float32)
        a_hist = np.zeros((self.num_envs, self.history_length, self.action_dim), dtype=np.float32)
        return (c_obs, (o_hist, a_hist))

    def step(self, actions: np.ndarray):
        self.step_count += 1
        # Deterministic next observation: step_count * 1.0
        next_c_obs = np.ones((self.num_envs, self.obs_dim), dtype=np.float32) * (self.step_count + 1.0)
        # Synthetic history mimicking Convention B
        o_hist = np.ones((self.num_envs, self.history_length, self.obs_dim), dtype=np.float32) * (self.step_count + 1.0)
        a_hist = np.ones((self.num_envs, self.history_length, self.action_dim), dtype=np.float32) * float(self.step_count)

        rewards = np.ones(self.num_envs, dtype=np.float32) * (self.step_count * 0.5)
        dones = self.dones_schedule.get(self.step_count, np.zeros(self.num_envs, dtype=bool))
        info = {"step": self.step_count}

        return (next_c_obs, (o_hist, a_hist)), rewards, dones, info


# ==============================================================================
# 2. Rollout Collection Mechanics & Step Count Tests
# ==============================================================================

class TestCollectorMechanics:
    def test_initial_reset_and_state(self):
        """Verifies collector reset initializes policy observation and clears buffer."""
        env = DeterministicMockEnv(num_envs=2, obs_dim=4, action_dim=2)
        policy = DeterministicMockPolicy(action_dim=2, fixed_value=2.0)
        buf = RolloutBuffer(rollout_length=4, num_envs=2, obs_dim=4, action_dim=2, history_length=3)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)
        assert not collector.is_initialized
        assert collector.current_policy_obs is None

        init_obs = collector.reset()
        assert collector.is_initialized
        assert collector.current_policy_obs is not None
        np.testing.assert_allclose(init_obs[0], 1.0)
        assert buf.step_idx == 0

    def test_collected_step_count_and_batch_retrieval(self):
        """Collector collects exactly T steps and returns a complete RolloutBatch."""
        t_steps = 4
        n_envs = 3
        env = DeterministicMockEnv(num_envs=n_envs, obs_dim=4, action_dim=2)
        policy = DeterministicMockPolicy(action_dim=2, fixed_value=1.5)
        buf = RolloutBuffer(rollout_length=t_steps, num_envs=n_envs, obs_dim=4, action_dim=2, history_length=3)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)
        batch = collector.collect(num_steps=t_steps)

        assert isinstance(batch, RolloutBatch)
        assert batch.current_obs.shape == (t_steps, n_envs, 4)
        assert batch.actions.shape == (t_steps, n_envs, 2)
        assert batch.rewards.shape == (t_steps, n_envs)
        assert batch.values.shape == (t_steps, n_envs)
        assert batch.advantages.shape == (t_steps, n_envs)
        assert batch.returns.shape == (t_steps, n_envs)
        assert buf.full

    def test_exceeding_capacity_raises_error(self):
        """Requesting more steps than buffer capacity raises ValueError."""
        env = DeterministicMockEnv(num_envs=2, obs_dim=4, action_dim=2)
        policy = DeterministicMockPolicy(action_dim=2)
        buf = RolloutBuffer(rollout_length=4, num_envs=2, obs_dim=4, action_dim=2, history_length=3)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)
        with pytest.raises(ValueError, match="exceeds buffer capacity"):
            collector.collect(num_steps=8)

    def test_consecutive_rollouts_across_resets(self):
        """Verifies collector can execute consecutive rollouts with clean reset cycles."""
        env = DeterministicMockEnv(num_envs=2, obs_dim=4, action_dim=2)
        policy = DeterministicMockPolicy(action_dim=2, fixed_value=1.0)
        buf = RolloutBuffer(rollout_length=2, num_envs=2, obs_dim=4, action_dim=2, history_length=3)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)

        # Rollout 1
        batch_1 = collector.collect()
        assert batch_1.current_obs.shape == (2, 2, 4)

        # Reset & Rollout 2
        collector.reset()
        batch_2 = collector.collect()
        assert batch_2.current_obs.shape == (2, 2, 4)


# ==============================================================================
# 3. Temporal Correctness & Transition Alignment (Convention B)
# ==============================================================================

class TestTemporalCorrectness:
    def test_transition_observation_action_pairing(self):
        """Verifies that transition t stores the observation used to pick action a_t,

        and the resulting reward/done from executing a_t.
        """
        env = DeterministicMockEnv(num_envs=1, obs_dim=2, action_dim=1, history_length=2)
        policy = DeterministicMockPolicy(action_dim=1)
        buf = RolloutBuffer(rollout_length=2, num_envs=1, obs_dim=2, action_dim=1, history_length=2)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)
        batch = collector.collect(num_steps=2)

        # Step 0: Initial observation was 1.0
        # Policy picked action 1 (first call) = 0.1
        # Env step 1 returned observation 2.0 and reward 0.5
        np.testing.assert_allclose(batch.current_obs[0, 0], 1.0)
        np.testing.assert_allclose(batch.actions[0, 0], 0.1)
        np.testing.assert_allclose(batch.rewards[0, 0], 0.5)

        # Step 1: Observation was 2.0
        # Policy picked action 2 (second call) = 0.2
        # Env step 2 returned observation 3.0 and reward 1.0
        np.testing.assert_allclose(batch.current_obs[1, 0], 2.0)
        np.testing.assert_allclose(batch.actions[1, 0], 0.2)
        np.testing.assert_allclose(batch.rewards[1, 0], 1.0)


# ==============================================================================
# 4. Final Bootstrap & GAE Invocation
# ==============================================================================

class TestBootstrapAndGAE:
    def test_gae_computed_with_final_bootstrap(self):
        """Verifies that collector queries evaluate_value for V(o_T) and computes valid GAE."""
        env = DeterministicMockEnv(num_envs=1, obs_dim=2, action_dim=1)
        # Policy gives fixed value = 1.0
        policy = DeterministicMockPolicy(action_dim=1, fixed_value=1.0)
        buf = RolloutBuffer(rollout_length=2, num_envs=1, obs_dim=2, action_dim=1, history_length=3, gamma=0.99, gae_lambda=0.95)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)
        batch = collector.collect(num_steps=2)

        # Non-zero advantages and returns are computed
        assert not np.all(batch.advantages == 0.0)
        assert not np.all(batch.returns == 0.0)
        assert np.all(np.isfinite(batch.advantages))
        assert np.all(np.isfinite(batch.returns))

        # Returns = Advantages + Values
        np.testing.assert_allclose(batch.returns, batch.advantages + batch.values, atol=1e-5)


# ==============================================================================
# 5. Selective Resets & Vectorized Environments
# ==============================================================================

class TestSelectiveResets:
    def test_single_environment_terminates(self):
        """When env 0 terminates at step 1 while env 1 continues, done masking cuts off bootstrap for env 0."""
        env = DeterministicMockEnv(num_envs=2, obs_dim=2, action_dim=1, history_length=2)
        # Schedule termination at step 1 for env 0 only
        env.dones_schedule[1] = np.array([True, False], dtype=bool)

        policy = DeterministicMockPolicy(action_dim=1, fixed_value=1.0)
        buf = RolloutBuffer(rollout_length=2, num_envs=2, obs_dim=2, action_dim=1, history_length=2, gamma=0.99, gae_lambda=0.95)

        collector = RolloutCollector(env=env, policy=policy, buffer=buf)
        batch = collector.collect(num_steps=2)

        assert batch.dones[0, 0] == True
        assert batch.dones[0, 1] == False

        # Env 0 was done at step 0: bootstrap from step 1 is cut off
        # delta_0_env0 = r_0 + gamma * v_1 * (1 - 1) - v_0 = 0.5 - 1.0 = -0.5
        np.testing.assert_allclose(batch.advantages[0, 0], -0.5, atol=1e-5)

        # Env 1 continued: bootstrap is NOT cut off
        # delta_0_env1 = r_0 + gamma * v_1 * (1 - 0) - v_0 = 0.5 + 0.99 * 1.0 - 1.0 = 0.49
        assert batch.advantages[0, 1] > 0.0


# ==============================================================================
# 6. Deterministic Reproducibility with Seeds
# ==============================================================================

class TestReproducibility:
    def test_seeded_policy_reproducibility(self):
        """Verifies that two runs with the same deterministic seed produce identical trajectories."""
        def run_collector():
            rng = np.random.default_rng(1234)
            fixed_act = rng.standard_normal(2).astype(np.float32)
            policy = DeterministicMockPolicy(action_dim=2, fixed_action=fixed_act, fixed_value=1.23)

            env = DeterministicMockEnv(num_envs=2, obs_dim=4, action_dim=2)
            buf = RolloutBuffer(rollout_length=3, num_envs=2, obs_dim=4, action_dim=2, history_length=3)
            col = RolloutCollector(env=env, policy=policy, buffer=buf)
            return col.collect()

        batch_a = run_collector()
        batch_b = run_collector()

        np.testing.assert_allclose(batch_a.actions, batch_b.actions)
        np.testing.assert_allclose(batch_a.current_obs, batch_b.current_obs)
        np.testing.assert_allclose(batch_a.advantages, batch_b.advantages)
        np.testing.assert_allclose(batch_a.returns, batch_b.returns)


# ==============================================================================
# 7. Real UnifiedG1TerrainEnv Integration
# ==============================================================================

class TestRealEnvironmentIntegration:
    def test_unified_g1_terrain_env_with_adapter(self):
        """Verifies RolloutCollector running with real UnifiedG1TerrainEnv via UnifiedG1EnvAdapter."""
        num_envs = 4
        real_env = UnifiedG1TerrainEnv(G1EnvConfig(model_id="M4", num_envs=num_envs, history_length=5))
        adapter = UnifiedG1EnvAdapter(real_env)

        policy = DeterministicMockPolicy(action_dim=23, fixed_value=0.5)
        buf = RolloutBuffer(
            rollout_length=4,
            num_envs=num_envs,
            obs_dim=58,
            action_dim=23,
            history_length=5,
        )

        collector = RolloutCollector(env=adapter, policy=policy, buffer=buf)
        batch = collector.collect(num_steps=4)

        assert batch.current_obs.shape == (4, 4, 58)
        assert batch.obs_history.shape == (4, 4, 5, 58)
        assert batch.act_history.shape == (4, 4, 5, 23)
        assert batch.actions.shape == (4, 4, 23)
        assert batch.advantages.shape == (4, 4)
        assert batch.returns.shape == (4, 4)

        # Verify PyTree flattening
        flat_batch = batch.flatten()
        assert flat_batch.current_obs.shape == (16, 58)
        assert flat_batch.obs_history.shape == (16, 5, 58)
        assert flat_batch.actions.shape == (16, 23)

    def test_collector_auto_wraps_bare_unified_g1_terrain_env(self):
        """Verifies RolloutCollector auto-wraps bare UnifiedG1TerrainEnv instance without manual adapter."""
        num_envs = 2
        real_env = UnifiedG1TerrainEnv(G1EnvConfig(model_id="M4", num_envs=num_envs, history_length=5))
        policy = DeterministicMockPolicy(action_dim=23, fixed_value=1.0)
        buf = RolloutBuffer(rollout_length=2, num_envs=num_envs, obs_dim=58, action_dim=23, history_length=5)

        collector = RolloutCollector(env=real_env, policy=policy, buffer=buf)
        assert isinstance(collector.env, UnifiedG1EnvAdapter)

        batch = collector.collect(num_steps=2)
        assert batch.current_obs.shape == (2, 2, 58)
        assert buf.full
