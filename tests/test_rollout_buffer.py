"""Unit tests for the JAX-Compatible PPO Rollout Buffer.

Tests cover:
1. Buffer initialization and array preallocation shapes.
2. Insertion of complete vectorized timesteps (nested policy_obs tuple vs explicit arrays).
3. Multiple consecutive insertions and step indexing.
4. Shape validation and invalid input rejection with clear errors.
5. Buffer overflow behavior when inserting beyond rollout_length.
6. Reset behavior clearing all arrays and resetting state.
7. GAE calculation against an analytically calculated small numerical example.
8. Terminal masking in GAE (cutting off bootstrap and advantage propagation).
9. Preservation of observation/action history temporal alignment.
10. Correct handling of nonzero initial reset observations.
11. Integration test with real UnifiedG1TerrainEnv outputs (58/23/5 contract).
12. Batch retrieval, flattening, and JAX device conversion.
"""

import pytest
import numpy as np
import jax
import jax.numpy as jnp

from src.training.rollout_buffer import (
    RolloutConfig,
    RolloutBatch,
    RolloutBuffer,
)
from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig


# ==============================================================================
# 1. Initialization and Shape Preallocation Tests
# ==============================================================================

class TestBufferInitialization:
    def test_default_verified_dimensions(self):
        """Buffer preallocates arrays matching verified custom G1 contract: 58/23/5."""
        buf = RolloutBuffer(rollout_length=16, num_envs=4)

        assert buf.current_obs.shape == (16, 4, 58)
        assert buf.obs_history.shape == (16, 4, 5, 58)
        assert buf.act_history.shape == (16, 4, 5, 23)
        assert buf.actions.shape == (16, 4, 23)
        assert buf.log_probs.shape == (16, 4)
        assert buf.values.shape == (16, 4)
        assert buf.rewards.shape == (16, 4)
        assert buf.dones.shape == (16, 4)
        assert buf.advantages.shape == (16, 4)
        assert buf.returns.shape == (16, 4)

        assert buf.current_obs.dtype == np.float32
        assert buf.dones.dtype == bool
        assert buf.step_idx == 0
        assert not buf.full

    def test_custom_compact_dimensions(self):
        """Buffer correctly initializes with arbitrary small dimensions for testing."""
        cfg = RolloutConfig(
            rollout_length=8,
            num_envs=2,
            obs_dim=6,
            action_dim=3,
            history_length=4,
        )
        buf = RolloutBuffer(config=cfg)

        assert buf.current_obs.shape == (8, 2, 6)
        assert buf.obs_history.shape == (8, 2, 4, 6)
        assert buf.act_history.shape == (8, 2, 4, 3)
        assert buf.actions.shape == (8, 2, 3)

    def test_invalid_dimension_rejection(self):
        """Zero or negative dimensions must raise ValueError."""
        with pytest.raises(ValueError, match="rollout_length must be positive"):
            RolloutBuffer(rollout_length=0)
        with pytest.raises(ValueError, match="num_envs must be positive"):
            RolloutBuffer(num_envs=-1)
        with pytest.raises(ValueError, match="obs_dim must be positive"):
            RolloutBuffer(obs_dim=0)
        with pytest.raises(ValueError, match="action_dim must be positive"):
            RolloutBuffer(action_dim=0)
        with pytest.raises(ValueError, match="history_length must be positive"):
            RolloutBuffer(history_length=-5)


# ==============================================================================
# 2. Insertion, Vectorization, and Step Tracking
# ==============================================================================

class TestBufferInsertion:
    @pytest.fixture
    def sample_step_data(self):
        n = 3
        d_o = 10
        d_a = 4
        k = 3
        rng = np.random.default_rng(42)

        c_obs = rng.standard_normal((n, d_o)).astype(np.float32)
        o_hist = rng.standard_normal((n, k, d_o)).astype(np.float32)
        a_hist = rng.standard_normal((n, k, d_a)).astype(np.float32)
        actions = rng.standard_normal((n, d_a)).astype(np.float32)
        log_probs = rng.standard_normal(n).astype(np.float32)
        values = rng.standard_normal(n).astype(np.float32)
        rewards = rng.standard_normal(n).astype(np.float32)
        dones = np.array([False, False, True], dtype=bool)

        return {
            "n": n, "d_o": d_o, "d_a": d_a, "k": k,
            "policy_obs": (c_obs, (o_hist, a_hist)),
            "c_obs": c_obs, "o_hist": o_hist, "a_hist": a_hist,
            "actions": actions, "log_probs": log_probs,
            "values": values, "rewards": rewards, "dones": dones,
        }

    def test_insert_nested_tuple(self, sample_step_data):
        """Inserts a single timestep using the nested policy_obs tuple format."""
        d = sample_step_data
        buf = RolloutBuffer(rollout_length=4, num_envs=d["n"], obs_dim=d["d_o"], action_dim=d["d_a"], history_length=d["k"])

        buf.insert(
            policy_obs=d["policy_obs"],
            actions=d["actions"],
            log_probs=d["log_probs"],
            values=d["values"],
            rewards=d["rewards"],
            dones=d["dones"],
        )

        assert buf.step_idx == 1
        assert not buf.full
        np.testing.assert_allclose(buf.current_obs[0], d["c_obs"])
        np.testing.assert_allclose(buf.obs_history[0], d["o_hist"])
        np.testing.assert_allclose(buf.act_history[0], d["a_hist"])
        np.testing.assert_allclose(buf.actions[0], d["actions"])
        np.testing.assert_allclose(buf.log_probs[0], d["log_probs"])
        np.testing.assert_allclose(buf.values[0], d["values"])
        np.testing.assert_allclose(buf.rewards[0], d["rewards"])
        np.testing.assert_array_equal(buf.dones[0], d["dones"])

    def test_insert_explicit_arrays(self, sample_step_data):
        """Inserts using explicit obs_history and act_history keyword arguments."""
        d = sample_step_data
        buf = RolloutBuffer(rollout_length=4, num_envs=d["n"], obs_dim=d["d_o"], action_dim=d["d_a"], history_length=d["k"])

        buf.insert(
            policy_obs=d["c_obs"],
            obs_history=d["o_hist"],
            act_history=d["a_hist"],
            actions=d["actions"],
            log_probs=d["log_probs"],
            values=d["values"],
            rewards=d["rewards"],
            dones=d["dones"],
        )

        assert buf.step_idx == 1
        np.testing.assert_allclose(buf.current_obs[0], d["c_obs"])
        np.testing.assert_allclose(buf.obs_history[0], d["o_hist"])
        np.testing.assert_allclose(buf.act_history[0], d["a_hist"])

    def test_multiple_consecutive_insertions(self, sample_step_data):
        """Inserts T timesteps sequentially and verifies full status."""
        d = sample_step_data
        t_len = 3
        buf = RolloutBuffer(rollout_length=t_len, num_envs=d["n"], obs_dim=d["d_o"], action_dim=d["d_a"], history_length=d["k"])

        for t in range(t_len):
            assert buf.step_idx == t
            assert not buf.full
            buf.insert(
                policy_obs=d["policy_obs"],
                actions=d["actions"] * (t + 1),
                log_probs=d["log_probs"],
                values=d["values"],
                rewards=d["rewards"],
                dones=d["dones"],
            )

        assert buf.step_idx == t_len
        assert buf.full
        np.testing.assert_allclose(buf.actions[2], d["actions"] * 3)

    def test_buffer_overflow_rejection(self, sample_step_data):
        """Inserting past rollout_length raises IndexError."""
        d = sample_step_data
        buf = RolloutBuffer(rollout_length=2, num_envs=d["n"], obs_dim=d["d_o"], action_dim=d["d_a"], history_length=d["k"])

        buf.insert(policy_obs=d["policy_obs"], actions=d["actions"], log_probs=d["log_probs"], values=d["values"], rewards=d["rewards"], dones=d["dones"])
        buf.insert(policy_obs=d["policy_obs"], actions=d["actions"], log_probs=d["log_probs"], values=d["values"], rewards=d["rewards"], dones=d["dones"])
        assert buf.full

        with pytest.raises(IndexError, match="RolloutBuffer overflow"):
            buf.insert(policy_obs=d["policy_obs"], actions=d["actions"], log_probs=d["log_probs"], values=d["values"], rewards=d["rewards"], dones=d["dones"])


# ==============================================================================
# 3. Shape Validation & Error Handling
# ==============================================================================

class TestShapeValidation:
    def test_mismatched_current_obs_shape(self):
        buf = RolloutBuffer(rollout_length=4, num_envs=2, obs_dim=5, action_dim=3, history_length=2)
        bad_obs = np.zeros((2, 99))  # Wrong obs_dim
        o_h = np.zeros((2, 2, 5))
        a_h = np.zeros((2, 2, 3))
        act = np.zeros((2, 3))
        scalar = np.zeros(2)

        with pytest.raises(ValueError, match="current_obs shape mismatch"):
            buf.insert((bad_obs, (o_h, a_h)), act, scalar, scalar, scalar, scalar)

    def test_mismatched_actions_shape(self):
        buf = RolloutBuffer(rollout_length=4, num_envs=2, obs_dim=5, action_dim=3, history_length=2)
        obs = np.zeros((2, 5))
        o_h = np.zeros((2, 2, 5))
        a_h = np.zeros((2, 2, 3))
        bad_act = np.zeros((2, 77))  # Wrong action_dim
        scalar = np.zeros(2)

        with pytest.raises(ValueError, match="actions shape mismatch"):
            buf.insert((obs, (o_h, a_h)), bad_act, scalar, scalar, scalar, scalar)

    def test_mismatched_num_envs(self):
        buf = RolloutBuffer(rollout_length=4, num_envs=4, obs_dim=5, action_dim=3, history_length=2)
        bad_obs = np.zeros((2, 5))  # N=2 != N=4
        o_h = np.zeros((2, 2, 5))
        a_h = np.zeros((2, 2, 3))
        act = np.zeros((2, 3))
        scalar = np.zeros(2)

        with pytest.raises(ValueError, match="current_obs shape mismatch"):
            buf.insert((bad_obs, (o_h, a_h)), act, scalar, scalar, scalar, scalar)

    def test_reset_clears_state(self):
        buf = RolloutBuffer(rollout_length=2, num_envs=2, obs_dim=3, action_dim=2, history_length=2)
        buf.insert(
            (np.ones((2, 3)), (np.ones((2, 2, 3)), np.ones((2, 2, 2)))),
            np.ones((2, 2)), np.ones(2), np.ones(2), np.ones(2), np.zeros(2, dtype=bool)
        )
        assert buf.step_idx == 1
        assert np.any(buf.current_obs != 0.0)

        buf.reset()
        assert buf.step_idx == 0
        assert not buf.full
        assert np.all(buf.current_obs == 0.0)
        assert np.all(buf.rewards == 0.0)
        assert np.all(~buf.dones)


# ==============================================================================
# 4. GAE Calculation and Terminal Masking
# ==============================================================================

class TestGAECalculation:
    def test_analytical_small_example(self):
        """Verifies GAE calculation against an exact manual analytical derivation.

        Setup:
            T = 2, N = 1
            gamma = 0.99, lambda = 0.95
            rewards = [1.0, 2.0]
            values  = [0.5, 1.5]
            next_value = 2.5
            dones   = [0, 0]

        Analytical derivation:
            delta_1 = r_1 + gamma * next_val * (1 - d_1) - v_1
                    = 2.0 + 0.99 * 2.5 * 1.0 - 1.5 = 2.975
            adv_1   = delta_1 + gamma * lambda * (1 - d_1) * 0 = 2.975
            ret_1   = adv_1 + v_1 = 2.975 + 1.5 = 4.475

            delta_0 = r_0 + gamma * v_1 * (1 - d_0) - v_0
                    = 1.0 + 0.99 * 1.5 * 1.0 - 0.5 = 1.985
            adv_0   = delta_0 + gamma * lambda * (1 - d_0) * adv_1
                    = 1.985 + 0.99 * 0.95 * 1.0 * 2.975
                    = 1.985 + 0.9405 * 2.975 = 1.985 + 2.7979875 = 4.7829875
            ret_0   = adv_0 + v_0 = 4.7829875 + 0.5 = 5.2829875
        """
        buf = RolloutBuffer(rollout_length=2, num_envs=1, obs_dim=2, action_dim=1, history_length=2, gamma=0.99, gae_lambda=0.95)

        dummy_obs = (np.zeros((1, 2)), (np.zeros((1, 2, 2)), np.zeros((1, 2, 1))))
        dummy_act = np.zeros((1, 1))
        dummy_lp = np.zeros(1)

        # Step 0
        buf.insert(dummy_obs, dummy_act, dummy_lp, values=np.array([0.5]), rewards=np.array([1.0]), dones=np.array([False]))
        # Step 1
        buf.insert(dummy_obs, dummy_act, dummy_lp, values=np.array([1.5]), rewards=np.array([2.0]), dones=np.array([False]))

        advs, rets = buf.compute_gae(next_value=np.array([2.5]))

        expected_adv_1 = 2.975
        expected_ret_1 = 4.475
        expected_adv_0 = 4.7829875
        expected_ret_0 = 5.2829875

        np.testing.assert_allclose(advs[1, 0], expected_adv_1, atol=1e-5)
        np.testing.assert_allclose(rets[1, 0], expected_ret_1, atol=1e-5)
        np.testing.assert_allclose(advs[0, 0], expected_adv_0, atol=1e-5)
        np.testing.assert_allclose(rets[0, 0], expected_ret_0, atol=1e-5)

    def test_terminal_masking_stops_bootstrap_and_advantage_propagation(self):
        """When done is True at step 0, GAE cuts off value bootstrap and future advantage propagation.

        Same setup as analytical example, but with dones = [True, False]:
            At step 0:
            next_non_terminal = 1 - 1 = 0
            delta_0 = r_0 + gamma * v_1 * 0 - v_0 = 1.0 - 0.5 = 0.5
            adv_0 = delta_0 + gamma * lambda * 0 * adv_1 = 0.5
            ret_0 = adv_0 + v_0 = 0.5 + 0.5 = 1.0
        """
        buf = RolloutBuffer(rollout_length=2, num_envs=1, obs_dim=2, action_dim=1, history_length=2, gamma=0.99, gae_lambda=0.95)

        dummy_obs = (np.zeros((1, 2)), (np.zeros((1, 2, 2)), np.zeros((1, 2, 1))))
        dummy_act = np.zeros((1, 1))
        dummy_lp = np.zeros(1)

        # Step 0: TERMINATES (done = True)
        buf.insert(dummy_obs, dummy_act, dummy_lp, values=np.array([0.5]), rewards=np.array([1.0]), dones=np.array([True]))
        # Step 1: Continues
        buf.insert(dummy_obs, dummy_act, dummy_lp, values=np.array([1.5]), rewards=np.array([2.0]), dones=np.array([False]))

        advs, rets = buf.compute_gae(next_value=np.array([2.5]))

        # Step 1 is unaffected by step 0
        np.testing.assert_allclose(advs[1, 0], 2.975, atol=1e-5)
        np.testing.assert_allclose(rets[1, 0], 4.475, atol=1e-5)

        # Step 0 is masked: value bootstrap from step 1 is cut off, advantage from step 1 is cut off
        np.testing.assert_allclose(advs[0, 0], 0.5, atol=1e-5)
        np.testing.assert_allclose(rets[0, 0], 1.0, atol=1e-5)


# ==============================================================================
# 5. Temporal Alignment, Non-zero Resets, and Environment Integration
# ==============================================================================

class TestTemporalAlignmentAndEnvIntegration:
    def test_nonzero_reset_preservation(self):
        """Verifies buffer faithfully stores non-zero reset observations with zero-padded history."""
        buf = RolloutBuffer(rollout_length=3, num_envs=2, obs_dim=4, action_dim=2, history_length=3)

        # Nonzero reset observation
        reset_obs = np.array([[1.5, -2.0, 0.5, 3.2], [0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
        zero_obs_h = np.zeros((2, 3, 4), dtype=np.float32)
        zero_act_h = np.zeros((2, 3, 2), dtype=np.float32)

        buf.insert(
            policy_obs=(reset_obs, (zero_obs_h, zero_act_h)),
            actions=np.ones((2, 2)),
            log_probs=np.zeros(2),
            values=np.zeros(2),
            rewards=np.zeros(2),
            dones=np.zeros(2, dtype=bool),
        )

        np.testing.assert_allclose(buf.current_obs[0], reset_obs)
        np.testing.assert_array_equal(buf.obs_history[0], 0.0)
        np.testing.assert_array_equal(buf.act_history[0], 0.0)

    def test_real_unified_g1_terrain_env_integration(self):
        """End-to-end integration test with real UnifiedG1TerrainEnv outputs (58/23/5 contract)."""
        num_envs = 4
        env = UnifiedG1TerrainEnv(G1EnvConfig(model_id="M4", num_envs=num_envs, history_length=5))
        buf = RolloutBuffer(
            rollout_length=4,
            num_envs=num_envs,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            history_length=env.history_config.history_length,
        )

        # 1. Reset env
        policy_obs_0 = env.reset()
        c_obs_0, (o_h_0, a_h_0) = policy_obs_0
        assert c_obs_0.shape == (4, 58)
        assert o_h_0.shape == (4, 5, 58)
        assert a_h_0.shape == (4, 5, 23)

        # 2. Step 0 insert
        actions_0 = np.ones((num_envs, 23), dtype=np.float32) * 0.2
        buf.insert(
            policy_obs=policy_obs_0,
            actions=actions_0,
            log_probs=np.zeros(num_envs),
            values=np.zeros(num_envs),
            rewards=np.ones(num_envs),
            dones=np.zeros(num_envs, dtype=bool),
        )

        # 3. Environment step
        raw_obs_1 = np.ones((num_envs, 58), dtype=np.float32) * 1.5
        policy_obs_1, info_1 = env.step(actions_0, raw_obs_1, np.zeros(num_envs, dtype=bool))

        # 4. Step 1 insert
        actions_1 = np.ones((num_envs, 23), dtype=np.float32) * 0.4
        buf.insert(
            policy_obs=policy_obs_1,
            actions=actions_1,
            log_probs=np.zeros(num_envs),
            values=np.ones(num_envs) * 0.5,
            rewards=np.ones(num_envs),
            dones=np.zeros(num_envs, dtype=bool),
        )

        # 5. Complete rollout to T=4
        for step in range(2, 4):
            buf.insert(
                policy_obs=policy_obs_1,
                actions=actions_1,
                log_probs=np.zeros(num_envs),
                values=np.ones(num_envs) * 0.5,
                rewards=np.ones(num_envs),
                dones=np.zeros(num_envs, dtype=bool),
            )

        assert buf.full
        advs, rets = buf.compute_gae(next_value=np.zeros(num_envs))
        assert advs.shape == (4, 4)
        assert rets.shape == (4, 4)

        # 6. Retrieve batch and verify PyTree structure
        batch = buf.get()
        assert isinstance(batch, RolloutBatch)
        assert batch.current_obs.shape == (4, 4, 58)
        assert batch.obs_history.shape == (4, 4, 5, 58)
        assert batch.act_history.shape == (4, 4, 5, 23)

        # Test flatten()
        flat_batch = batch.flatten()
        assert flat_batch.current_obs.shape == (16, 58)
        assert flat_batch.obs_history.shape == (16, 5, 58)
        assert flat_batch.act_history.shape == (16, 5, 23)
        assert flat_batch.actions.shape == (16, 23)
        assert flat_batch.advantages.shape == (16,)

        # Test to_jax()
        jax_batch = flat_batch.to_jax()
        assert isinstance(jax_batch.current_obs, jax.Array)
        assert isinstance(jax_batch.obs_history, jax.Array)
        assert isinstance(jax_batch.actions, jax.Array)
        assert isinstance(jax_batch.advantages, jax.Array)
