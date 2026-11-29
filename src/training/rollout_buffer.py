"""JAX-Compatible PPO Rollout Buffer for Unitree G1 Locomotion.

This module implements a preallocated trajectory rollout buffer tailored for:
1. Custom UnifiedG1TerrainEnv vectorized environments (default: obs_dim=58, action_dim=23, history_length=5).
2. Direct preservation of the nested observation PyTree structure:
       policy_obs = (current_obs, (obs_history, act_history))
3. Pre-allocation of NumPy arrays on host memory to avoid GPU/TPU VRAM fragmentation during rollouts.
4. Clean zero-copy batch retrieval, GAE/return computation, and JAX PyTree conversion for PPO updates.

Limitation Notice on Truncation vs. Termination:
    The custom UnifiedG1TerrainEnv interface currently exposes only a single boolean `dones` array
    without distinguishing between true environmental failure (e.g. falling) and timeout truncation
    (max_episode_steps). Consequently, GAE calculation in this buffer masks the bootstrap value
    whenever `done` is True. If time-limit truncation signals are exposed in future environment
    revisions, a separate truncation mask should be supplied to allow bootstrapping on timeout.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import jax
import jax.numpy as jnp

from src.envs.history_wrapper import HistoryConfig


@dataclass
class RolloutConfig:
    """Configuration for RolloutBuffer dimensions and GAE parameters."""
    rollout_length: int = 256  # Timesteps T per rollout
    num_envs: int = 4          # Number of parallel environments N
    obs_dim: int = 58          # Proprioceptive observation dimension (custom G1 default: 58)
    action_dim: int = 23       # Joint actuation dimension (custom G1 default: 23)
    history_length: int = 5    # Past history timesteps K (custom G1 default: 5)
    gamma: float = 0.99        # Discount factor
    gae_lambda: float = 0.95   # GAE bias-variance trade-off parameter


@dataclass
class RolloutBatch:
    """Retrieved batch of rollout data containing all trajectory transitions.

    Maintains raw observations, action histories, and GAE targets as arrays.
    """
    current_obs: np.ndarray       # Shape: (T, N, obs_dim) or (T*N, obs_dim)
    obs_history: np.ndarray       # Shape: (T, N, K, obs_dim) or (T*N, K, obs_dim)
    act_history: np.ndarray       # Shape: (T, N, K, action_dim) or (T*N, K, action_dim)
    actions: np.ndarray           # Shape: (T, N, action_dim) or (T*N, action_dim)
    log_probs: np.ndarray         # Shape: (T, N) or (T*N,)
    values: np.ndarray            # Shape: (T, N) or (T*N,)
    rewards: np.ndarray           # Shape: (T, N) or (T*N,)
    dones: np.ndarray             # Shape: (T, N) or (T*N,), dtype bool
    advantages: np.ndarray        # Shape: (T, N) or (T*N,)
    returns: np.ndarray           # Shape: (T, N) or (T*N,)

    @property
    def policy_obs(self) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Returns the nested policy observation PyTree matching the environment contract:
            (current_obs, (obs_history, act_history))
        """
        return (self.current_obs, (self.obs_history, self.act_history))

    def flatten(self) -> "RolloutBatch":
        """Flattens the leading (T, N) dimensions into a single batch dimension (T * N, ...).

        Returns:
            A new RolloutBatch instance with flattened leading dimensions.
        """
        return RolloutBatch(
            current_obs=self.current_obs.reshape((-1, *self.current_obs.shape[2:])),
            obs_history=self.obs_history.reshape((-1, *self.obs_history.shape[2:])),
            act_history=self.act_history.reshape((-1, *self.act_history.shape[2:])),
            actions=self.actions.reshape((-1, *self.actions.shape[2:])),
            log_probs=self.log_probs.reshape(-1),
            values=self.values.reshape(-1),
            rewards=self.rewards.reshape(-1),
            dones=self.dones.reshape(-1),
            advantages=self.advantages.reshape(-1),
            returns=self.returns.reshape(-1),
        )

    def to_jax(self) -> "RolloutBatch":
        """Transfers all constituent arrays to JAX device arrays via jax.device_put.

        Returns:
            A new RolloutBatch instance containing JAX arrays.
        """
        return RolloutBatch(
            current_obs=jax.device_put(self.current_obs),
            obs_history=jax.device_put(self.obs_history),
            act_history=jax.device_put(self.act_history),
            actions=jax.device_put(self.actions),
            log_probs=jax.device_put(self.log_probs),
            values=jax.device_put(self.values),
            rewards=jax.device_put(self.rewards),
            dones=jax.device_put(self.dones),
            advantages=jax.device_put(self.advantages),
            returns=jax.device_put(self.returns),
        )


class RolloutBuffer:
    """Preallocated trajectory rollout buffer for vectorized environments.

    Stores complete trajectory rollouts across T timesteps and N parallel environments.
    Designed to hold raw observation and action histories for end-to-end PPO training
    with learned history encoders (e.g. M4FeatureExtractor).
    """

    def __init__(
        self,
        config: Optional[RolloutConfig] = None,
        rollout_length: Optional[int] = None,
        num_envs: Optional[int] = None,
        obs_dim: Optional[int] = None,
        action_dim: Optional[int] = None,
        history_length: Optional[int] = None,
        gamma: Optional[float] = None,
        gae_lambda: Optional[float] = None,
    ):
        base_cfg = config or RolloutConfig()
        self.rollout_length = rollout_length if rollout_length is not None else base_cfg.rollout_length
        self.num_envs = num_envs if num_envs is not None else base_cfg.num_envs
        self.obs_dim = obs_dim if obs_dim is not None else base_cfg.obs_dim
        self.action_dim = action_dim if action_dim is not None else base_cfg.action_dim
        self.history_length = history_length if history_length is not None else base_cfg.history_length
        self.gamma = gamma if gamma is not None else base_cfg.gamma
        self.gae_lambda = gae_lambda if gae_lambda is not None else base_cfg.gae_lambda

        # Validate non-zero dimensions
        if self.rollout_length <= 0:
            raise ValueError(f"rollout_length must be positive, got {self.rollout_length}")
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {self.num_envs}")
        if self.obs_dim <= 0:
            raise ValueError(f"obs_dim must be positive, got {self.obs_dim}")
        if self.action_dim <= 0:
            raise ValueError(f"action_dim must be positive, got {self.action_dim}")
        if self.history_length <= 0:
            raise ValueError(f"history_length must be positive, got {self.history_length}")

        self.step_idx: int = 0
        self.full: bool = False
        self._allocate_buffers()

    def _allocate_buffers(self):
        """Preallocates fixed-size continuous NumPy arrays on host memory."""
        t = self.rollout_length
        n = self.num_envs
        k = self.history_length
        d_o = self.obs_dim
        d_a = self.action_dim

        # Observation PyTree arrays
        self.current_obs = np.zeros((t, n, d_o), dtype=np.float32)
        self.obs_history = np.zeros((t, n, k, d_o), dtype=np.float32)
        self.act_history = np.zeros((t, n, k, d_a), dtype=np.float32)

        # Policy & Value arrays
        self.actions = np.zeros((t, n, d_a), dtype=np.float32)
        self.log_probs = np.zeros((t, n), dtype=np.float32)
        self.values = np.zeros((t, n), dtype=np.float32)

        # Environment feedback
        self.rewards = np.zeros((t, n), dtype=np.float32)
        self.dones = np.zeros((t, n), dtype=bool)

        # GAE targets
        self.advantages = np.zeros((t, n), dtype=np.float32)
        self.returns = np.zeros((t, n), dtype=np.float32)

    def reset(self):
        """Resets the buffer for a new rollout, clearing all data to zero."""
        self.current_obs.fill(0.0)
        self.obs_history.fill(0.0)
        self.act_history.fill(0.0)
        self.actions.fill(0.0)
        self.log_probs.fill(0.0)
        self.values.fill(0.0)
        self.rewards.fill(0.0)
        self.dones.fill(False)
        self.advantages.fill(0.0)
        self.returns.fill(0.0)
        self.step_idx = 0
        self.full = False

    def insert(
        self,
        policy_obs: Union[Tuple[Any, Tuple[Any, Any]], np.ndarray],
        actions: np.ndarray,
        log_probs: np.ndarray,
        values: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        obs_history: Optional[np.ndarray] = None,
        act_history: Optional[np.ndarray] = None,
    ):
        """Inserts one complete vectorized timestep into the preallocated buffer.

        Accepts either:
        1. Nested policy_obs tuple: (current_obs, (obs_history, act_history))
        2. Explicit arrays: policy_obs as current_obs, with obs_history and act_history passed.

        Args:
            policy_obs: current_obs array or (current_obs, (obs_h, act_h)) tuple.
            actions: Executed joint actions, shape (N, action_dim).
            log_probs: Action log probabilities from policy, shape (N,) or (N, 1).
            values: Value estimates from critic, shape (N,) or (N, 1).
            rewards: Environment scalar rewards, shape (N,) or (N, 1).
            dones: Environment termination flags, shape (N,) or (N, 1).
            obs_history: Optional observation history array if policy_obs is an array.
            act_history: Optional action history array if policy_obs is an array.
        """
        if self.step_idx >= self.rollout_length:
            raise IndexError(
                f"RolloutBuffer overflow: write position {self.step_idx} >= rollout_length "
                f"{self.rollout_length}. Reset buffer before inserting more transitions."
            )

        # 1. Unpack observation inputs
        if isinstance(policy_obs, (tuple, list)):
            if len(policy_obs) != 2:
                raise ValueError(
                    f"policy_obs tuple must have length 2 (current_obs, structured_history), "
                    f"got length {len(policy_obs)}"
                )
            c_obs = np.asarray(policy_obs[0], dtype=np.float32)
            hist = policy_obs[1]
            if not isinstance(hist, (tuple, list)) or len(hist) != 2:
                raise ValueError(
                    "structured_history inside policy_obs must be a 2-tuple (obs_history, act_history)"
                )
            o_hist = np.asarray(hist[0], dtype=np.float32)
            a_hist = np.asarray(hist[1], dtype=np.float32)
        else:
            c_obs = np.asarray(policy_obs, dtype=np.float32)
            if obs_history is None or act_history is None:
                raise ValueError(
                    "When policy_obs is an array, obs_history and act_history must be provided."
                )
            o_hist = np.asarray(obs_history, dtype=np.float32)
            a_hist = np.asarray(act_history, dtype=np.float32)

        # 2. Convert and squeeze scalar inputs
        acts = np.asarray(actions, dtype=np.float32)
        l_probs = np.asarray(log_probs, dtype=np.float32).squeeze()
        vals = np.asarray(values, dtype=np.float32).squeeze()
        rews = np.asarray(rewards, dtype=np.float32).squeeze()
        dns = np.asarray(dones, dtype=bool).squeeze()

        # Handle 1D scalar squeeze for N=1
        if self.num_envs == 1:
            l_probs = np.atleast_1d(l_probs)
            vals = np.atleast_1d(vals)
            rews = np.atleast_1d(rews)
            dns = np.atleast_1d(dns)

        # 3. Validate dimensions
        n = self.num_envs
        k = self.history_length
        d_o = self.obs_dim
        d_a = self.action_dim

        if c_obs.shape != (n, d_o):
            raise ValueError(f"current_obs shape mismatch: expected ({n}, {d_o}), got {c_obs.shape}")
        if o_hist.shape != (n, k, d_o):
            raise ValueError(f"obs_history shape mismatch: expected ({n}, {k}, {d_o}), got {o_hist.shape}")
        if a_hist.shape != (n, k, d_a):
            raise ValueError(f"act_history shape mismatch: expected ({n}, {k}, {d_a}), got {a_hist.shape}")
        if acts.shape != (n, d_a):
            raise ValueError(f"actions shape mismatch: expected ({n}, {d_a}), got {acts.shape}")
        if l_probs.shape != (n,):
            raise ValueError(f"log_probs shape mismatch: expected ({n},), got {l_probs.shape}")
        if vals.shape != (n,):
            raise ValueError(f"values shape mismatch: expected ({n},), got {vals.shape}")
        if rews.shape != (n,):
            raise ValueError(f"rewards shape mismatch: expected ({n},), got {rews.shape}")
        if dns.shape != (n,):
            raise ValueError(f"dones shape mismatch: expected ({n},), got {dns.shape}")

        # 4. Insert into preallocated row
        t = self.step_idx
        self.current_obs[t] = c_obs
        self.obs_history[t] = o_hist
        self.act_history[t] = a_hist
        self.actions[t] = acts
        self.log_probs[t] = l_probs
        self.values[t] = vals
        self.rewards[t] = rews
        self.dones[t] = dns

        self.step_idx += 1
        if self.step_idx == self.rollout_length:
            self.full = True

    def compute_gae(
        self,
        next_value: np.ndarray,
        gamma: Optional[float] = None,
        gae_lambda: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes Generalized Advantage Estimation (GAE) and returns backwards in time.

        Formula:
            delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
            A_t = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
            R_t = A_t + V(s_t)

        Terminal transitions (done_t == True) mask out future advantage propagation and
        cut off value bootstrapping from the next state.

        Args:
            next_value: Bootstrap value estimate for time T (after rollout), shape (N,) or (N, 1).
            gamma: Optional discount factor (defaults to self.gamma).
            gae_lambda: Optional GAE parameter (defaults to self.gae_lambda).

        Returns:
            Tuple of (advantages, returns), each of shape (T, N).
        """
        if self.step_idx == 0:
            raise ValueError("Cannot compute GAE on an empty RolloutBuffer (step_idx == 0).")

        t_steps = self.step_idx
        g = float(gamma if gamma is not None else self.gamma)
        lam = float(gae_lambda if gae_lambda is not None else self.gae_lambda)

        next_val = np.asarray(next_value, dtype=np.float32).squeeze()
        if self.num_envs == 1:
            next_val = np.atleast_1d(next_val)

        if next_val.shape != (self.num_envs,):
            raise ValueError(
                f"next_value shape mismatch: expected ({self.num_envs},), got {next_val.shape}"
            )

        last_gae_lam = np.zeros(self.num_envs, dtype=np.float32)

        for step in reversed(range(t_steps)):
            # If step == t_steps - 1, next value is the bootstrap next_val
            # Otherwise next value is the stored value at step + 1
            if step == t_steps - 1:
                next_v = next_val
            else:
                next_v = self.values[step + 1]

            # Terminal mask: 0.0 if done, 1.0 if continuing
            next_non_terminal = 1.0 - self.dones[step].astype(np.float32)

            delta = self.rewards[step] + g * next_v * next_non_terminal - self.values[step]
            last_gae_lam = delta + g * lam * next_non_terminal * last_gae_lam

            self.advantages[step] = last_gae_lam
            self.returns[step] = self.advantages[step] + self.values[step]

        return self.advantages[:t_steps], self.returns[:t_steps]

    def get(self) -> RolloutBatch:
        """Retrieves the stored rollout data as a RolloutBatch.

        If the buffer has been partially filled (step_idx < rollout_length), returns
        the filled slice [:step_idx].

        Returns:
            RolloutBatch containing all transition data and GAE targets.
        """
        if self.step_idx == 0:
            raise ValueError("RolloutBuffer is empty (step_idx == 0). Nothing to retrieve.")

        t = self.step_idx
        return RolloutBatch(
            current_obs=self.current_obs[:t].copy(),
            obs_history=self.obs_history[:t].copy(),
            act_history=self.act_history[:t].copy(),
            actions=self.actions[:t].copy(),
            log_probs=self.log_probs[:t].copy(),
            values=self.values[:t].copy(),
            rewards=self.rewards[:t].copy(),
            dones=self.dones[:t].copy(),
            advantages=self.advantages[:t].copy(),
            returns=self.returns[:t].copy(),
        )
