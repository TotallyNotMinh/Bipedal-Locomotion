"""PPO Rollout Collector for Unitree G1 Locomotion.

This module implements the trajectory collection engine connecting vectorized environments
to the RolloutBuffer:
    1. Obtains policy observations from the environment.
    2. Queries the PolicyAdapter for actions, action log-probabilities, and value predictions.
    3. Executes environment transitions.
    4. Records complete transitions into preallocated RolloutBuffer slices.
    5. Evaluates the final bootstrap value at the rollout horizon.
    6. Triggers Generalized Advantage Estimation (GAE) and returns the completed RolloutBatch.

Environment Contract Note:
    The custom UnifiedG1TerrainEnv.step(actions, current_raw_obs, dones) expects externally
    computed observations, rewards, and dones (acting as a terrain/curriculum wrapper rather
    than a standalone physics simulator). To bridge this cleanly without modifying the environment,
    this module provides `UnifiedG1EnvAdapter`, which manages physics step dispatch and presents
    the canonical RL interface:
        reset() -> policy_obs
        step(actions) -> (next_policy_obs, rewards, dones, info)
"""

from typing import Any, Callable, Dict, Optional, Protocol, Tuple, Union, runtime_checkable
import numpy as np

from src.envs.g1_terrain_env import UnifiedG1TerrainEnv
from src.training.rollout_buffer import RolloutBuffer, RolloutBatch


@runtime_checkable
class PolicyAdapter(Protocol):
    """Protocol defining the minimal policy interface required by RolloutCollector.

    Allows RolloutCollector to remain completely decoupled from specific neural network
    topologies, history encoder choices (MLP, Temporal CNN, GRU), or JAX model structures.
    """

    def step(self, policy_obs: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates policy and critic on current policy observation.

        Args:
            policy_obs: Complete policy observation from environment:
                        (current_obs, (obs_history, act_history))

        Returns:
            Tuple of:
                actions: np.ndarray of shape (N, action_dim)
                log_probs: np.ndarray of shape (N,)
                values: np.ndarray of shape (N,)
        """
        ...

    def evaluate_value(self, policy_obs: Any) -> np.ndarray:
        """Evaluates only the critic value estimate for the final bootstrap calculation.

        Args:
            policy_obs: Policy observation at the rollout boundary (T).

        Returns:
            values: np.ndarray of shape (N,)
        """
        ...


class DeterministicMockPolicy:
    """Deterministic policy adapter for unit testing, smoke tests, and verification.

    Generates reproducible actions, log-probabilities, and value estimates without
    instantiating neural networks or stochastic samplers.
    """

    def __init__(
        self,
        action_dim: int = 23,
        fixed_action: Optional[np.ndarray] = None,
        fixed_value: float = 1.0,
        fixed_log_prob: float = -0.5,
        action_fn: Optional[Callable[[Any], np.ndarray]] = None,
        value_fn: Optional[Callable[[Any], np.ndarray]] = None,
    ):
        self.action_dim = action_dim
        self.fixed_action = fixed_action
        self.fixed_value = fixed_value
        self.fixed_log_prob = fixed_log_prob
        self.action_fn = action_fn
        self.value_fn = value_fn
        self.call_count: int = 0

    def step(self, policy_obs: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.call_count += 1
        current_obs = policy_obs[0] if isinstance(policy_obs, (tuple, list)) else policy_obs
        num_envs = current_obs.shape[0]

        if self.action_fn is not None:
            actions = np.asarray(self.action_fn(policy_obs), dtype=np.float32)
        elif self.fixed_action is not None:
            actions = np.tile(self.fixed_action, (num_envs, 1)).astype(np.float32)
        else:
            actions = np.full((num_envs, self.action_dim), 0.1 * self.call_count, dtype=np.float32)

        if self.value_fn is not None:
            values = np.asarray(self.value_fn(policy_obs), dtype=np.float32)
        else:
            values = np.full(num_envs, self.fixed_value, dtype=np.float32)

        log_probs = np.full(num_envs, self.fixed_log_prob, dtype=np.float32)
        return actions, log_probs, values

    def evaluate_value(self, policy_obs: Any) -> np.ndarray:
        current_obs = policy_obs[0] if isinstance(policy_obs, (tuple, list)) else policy_obs
        num_envs = current_obs.shape[0]
        if self.value_fn is not None:
            return np.asarray(self.value_fn(policy_obs), dtype=np.float32)
        return np.full(num_envs, self.fixed_value, dtype=np.float32)


class UnifiedG1EnvAdapter:
    """Adapts UnifiedG1TerrainEnv to the canonical RL step interface:
        reset() -> policy_obs
        step(actions) -> (next_policy_obs, rewards, dones, info)

    Bridges the gap where UnifiedG1TerrainEnv.step(actions, current_raw_obs, dones)
    receives externally computed observations, rewards, and dones from a simulator.
    """

    def __init__(
        self,
        env: UnifiedG1TerrainEnv,
        transition_fn: Optional[Callable[[UnifiedG1TerrainEnv, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]]] = None,
        physics_adapter: Optional[Any] = None,
        require_physics: bool = False,
    ):
        self.env = env
        self.physics_adapter = physics_adapter

        if require_physics and physics_adapter is None and transition_fn is None:
            raise ValueError(
                "Synthetic default transition model rejected in production mode. "
                "Provide a verified physics_adapter or transition_fn."
            )

        if physics_adapter is not None and transition_fn is None:
            self.transition_fn = lambda env_inst, acts: self.physics_adapter.step(acts)
        else:
            self.transition_fn = transition_fn or self._default_transition_fn

    @property
    def obs_dim(self) -> int:
        return self.env.obs_dim

    @property
    def action_dim(self) -> int:
        return self.env.action_dim

    @property
    def num_envs(self) -> int:
        return self.env.config.num_envs

    def reset(self, env_ids: Optional[np.ndarray] = None) -> Any:
        """Resets environment and returns formatted policy input."""
        if self.physics_adapter is not None:
            from src.envs.history_wrapper import format_policy_input
            raw_obs = self.physics_adapter.reset(env_ids=env_ids, env_instance=self.env)
            self.env.reset(env_ids=env_ids)
            return format_policy_input(self.env.config.model_id, raw_obs, self.env.history_buffer)
        return self.env.reset(env_ids=env_ids)

    def _default_transition_fn(
        self,
        env: UnifiedG1TerrainEnv,
        actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Default synthetic transition model for testing and smoke verification."""
        num_envs = actions.shape[0]
        # Generates synthetic next proprioceptive observation (58-dim)
        raw_obs = np.ones((num_envs, env.obs_dim), dtype=np.float32) * 0.1
        # Default unit reward
        rewards = np.ones(num_envs, dtype=np.float32)
        # Default no termination
        dones = np.zeros(num_envs, dtype=bool)
        info: Dict[str, Any] = {}
        return raw_obs, rewards, dones, info

    def step(self, actions: np.ndarray) -> Tuple[Any, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Advances physics, updates UnifiedG1TerrainEnv history, and returns standard RL 4-tuple."""
        raw_obs, rewards, dones, sim_info = self.transition_fn(self.env, actions)

        # In vectorized physics, immediately reset terminated simulation instances
        if self.physics_adapter is not None and np.any(dones):
            done_indices = np.where(dones)[0]
            reset_obs = self.physics_adapter.reset(env_ids=done_indices, env_instance=self.env)
            raw_obs[done_indices] = reset_obs

        policy_obs, env_info = self.env.step(actions, raw_obs, dones)
        env_info.update(sim_info)
        return policy_obs, rewards, dones, env_info


class RolloutCollector:
    """Orchestrates trajectory rollout collection for PPO.

    Interacts with vectorized environments, manages the policy evaluation boundary,
    records transitions into a preallocated RolloutBuffer, and triggers GAE computation.
    """

    def __init__(
        self,
        env: Any,
        policy: PolicyAdapter,
        buffer: RolloutBuffer,
    ):
        # Auto-wrap bare UnifiedG1TerrainEnv instances if not already adapted
        if isinstance(env, UnifiedG1TerrainEnv):
            self.env = UnifiedG1EnvAdapter(env)
        else:
            self.env = env

        self.policy = policy
        self.buffer = buffer
        self._current_policy_obs: Optional[Any] = None
        self._is_initialized: bool = False

    @property
    def current_policy_obs(self) -> Optional[Any]:
        """Returns the current policy observation waiting for action selection."""
        return self._current_policy_obs

    @property
    def is_initialized(self) -> bool:
        """Returns True if the collector has been initialized via reset()."""
        return self._is_initialized

    def reset(self) -> Any:
        """Resets the environment and buffer, establishing initial policy observations."""
        self._current_policy_obs = self.env.reset()
        self.buffer.reset()
        self._is_initialized = True
        return self._current_policy_obs

    def collect(
        self,
        num_steps: Optional[int] = None,
        gamma: Optional[float] = None,
        gae_lambda: Optional[float] = None,
    ) -> RolloutBatch:
        """Collects trajectories for the configured number of steps and computes GAE.

        Steps through time t = 0 to T - 1:
        1. Query policy for action a_t, log_prob_t, value_t using current observation o_t.
        2. Advance environment with a_t, producing next_obs o_{t+1}, reward r_t, and done d_t.
        3. Insert transition (o_t, a_t, r_t, d_t, v_t, log_p_t) into RolloutBuffer.
        4. Advance state: o_t <- o_{t+1}.
        5. At rollout horizon T, evaluate bootstrap value V(o_T) and compute GAE.

        Args:
            num_steps: Steps to collect (defaults to buffer.rollout_length).
            gamma: Optional discount factor (defaults to buffer.gamma).
            gae_lambda: Optional GAE lambda (defaults to buffer.gae_lambda).

        Returns:
            RolloutBatch containing all transitions and computed GAE advantages/returns.
        """
        if not self._is_initialized or self._current_policy_obs is None:
            self.reset()

        steps_to_collect = num_steps if num_steps is not None else self.buffer.rollout_length
        if steps_to_collect > self.buffer.rollout_length:
            raise ValueError(
                f"Requested steps_to_collect ({steps_to_collect}) exceeds buffer "
                f"capacity ({self.buffer.rollout_length})."
            )

        for step in range(steps_to_collect):
            # 1. Capture observation at timestep t (used to select action a_t)
            policy_obs_t = self._current_policy_obs

            # 2. Query policy adapter
            actions_t, log_probs_t, values_t = self.policy.step(policy_obs_t)

            # 3. Environment transition
            next_policy_obs, rewards_t, dones_t, info_t = self.env.step(actions_t)

            # 4. Insert transition into buffer
            # Notice: policy_obs_t is stored alongside the action a_t chosen from it
            # and the resulting reward r_t and done flag d_t.
            self.buffer.insert(
                policy_obs=policy_obs_t,
                actions=actions_t,
                log_probs=log_probs_t,
                values=values_t,
                rewards=rewards_t,
                dones=dones_t,
            )

            # 5. Advance current observation to next_policy_obs
            self._current_policy_obs = next_policy_obs

        # 6. Final bootstrap value estimate V(o_T) for GAE
        next_value = self.policy.evaluate_value(self._current_policy_obs)

        # 7. Compute GAE and returns in buffer
        self.buffer.compute_gae(next_value=next_value, gamma=gamma, gae_lambda=gae_lambda)

        # 8. Retrieve complete RolloutBatch
        return self.buffer.get()
