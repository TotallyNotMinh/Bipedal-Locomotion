"""M4 Actor-Critic Network for PPO Locomotion.

This module implements the actor-critic network and policy adapters for M4 models:
    - M4Actor: Consumes policy observation, fuses history via M4FeatureExtractor,
      and outputs Gaussian action distribution parameters (mean and state-independent std).
    - M4Critic: Symmetric critic consuming the identical policy observation and fused features
      to predict scalar state-value V(s).
    - M4ActorCritic: Joint actor-critic module supporting configurable feature-extractor
      sharing (share_feature_extractor=True/False), action sampling, log-prob, and entropy.
    - M4PolicyAdapter: Conforms to PolicyAdapter protocol in src.training.collector,
      bridging Flax/JAX execution to NumPy rollout collection with explicit PRNG key management.

Design Guarantees:
    - Fully compatible with the custom UnifiedG1TerrainEnv policy observation tuple:
      (current_obs, (obs_history, act_history)).
    - Pure JAX/Flax implementation with full JIT, VMAP, and reverse-mode autodiff compatibility.
    - Explicit PRNG handling with zero hidden global random state.
    - Diagonal Gaussian action distribution with state-independent learnable log_std.
    - Reduced scalar log-probabilities and entropy across the action dimension (B,).
"""

from typing import Any, Callable, Dict, Optional, Tuple, Union
import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn

from src.models.history_encoders.config import HistoryEncoderConfig
from src.envs.history_wrapper import HistoryConfig
from src.models.m4_feature_extractor import M4FeatureExtractor


# ---------------------------------------------------------------------------
# Analytical Gaussian Distribution Utilities
# ---------------------------------------------------------------------------

def gaussian_log_prob(action: jax.Array, mean: jax.Array, std: jax.Array) -> jax.Array:
    """Computes analytical log-probability of actions under diagonal Gaussian distribution.

    log pi(a | mu, sigma) = -0.5 * sum_i [ ((a_i - mu_i) / sigma_i)^2 + 2 * log(sigma_i) + log(2*pi) ]

    Args:
        action: Sampled continuous actions, shape (..., D_a).
        mean: Gaussian distribution mean, shape (..., D_a).
        std: Gaussian distribution standard deviation, shape (..., D_a) or broadcastable.

    Returns:
        Scalar log-probability reduced over action dimension, shape (...,).
    """
    var = jnp.square(std)
    log_scale = jnp.log(std)
    sq_diff = jnp.square(action - mean)
    log_probs = -0.5 * (sq_diff / var + 2.0 * log_scale + jnp.log(2.0 * jnp.pi))
    return jnp.sum(log_probs, axis=-1)


def gaussian_entropy(std: jax.Array, action_dim: Optional[int] = None) -> jax.Array:
    """Computes analytical differential entropy of diagonal Gaussian distribution.

    H(pi) = sum_i [ log(sigma_i) + 0.5 * (1 + log(2*pi)) ]

    Args:
        std: Gaussian distribution standard deviation, shape (..., D_a) or (D_a,).
        action_dim: Optional dimensionality if std is 1D broadcasted across batch.

    Returns:
        Scalar differential entropy reduced over action dimension, shape (...,).
    """
    log_scale = jnp.log(std)
    ent_per_dim = log_scale + 0.5 * (1.0 + jnp.log(2.0 * jnp.pi))
    return jnp.sum(ent_per_dim, axis=-1)


def sample_gaussian(
    rng: jax.Array,
    mean: jax.Array,
    std: jax.Array,
) -> Tuple[jax.Array, jax.Array]:
    """Samples action from diagonal Gaussian and evaluates its log-probability.

    Args:
        rng: JAX PRNGKey.
        mean: Gaussian mean, shape (..., D_a).
        std: Gaussian std, shape (..., D_a) or (D_a,).

    Returns:
        Tuple of (action, log_prob) where:
            action: shape (..., D_a)
            log_prob: shape (...,)
    """
    noise = jax.random.normal(rng, shape=mean.shape)
    action = mean + std * noise
    log_prob = gaussian_log_prob(action, mean, std)
    return action, log_prob


# ---------------------------------------------------------------------------
# Flax Linen MLP Heads
# ---------------------------------------------------------------------------

class M4ActorHead(nn.Module):
    """MLP policy head mapping fused features to Gaussian distribution parameters."""

    action_dim: int = 23
    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: Callable = nn.tanh
    init_std: float = 1.0

    @nn.compact
    def __call__(self, x: jax.Array) -> Tuple[jax.Array, jax.Array]:
        """Maps fused feature vector to action mean and standard deviation.

        Args:
            x: Fused features of shape (..., feature_dim), e.g. (..., 122).

        Returns:
            Tuple of:
                mean: shape (..., action_dim)
                std: shape (..., action_dim)
        """
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(
                hidden_dim,
                kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
                bias_init=nn.initializers.zeros,
            )(x)
            x = self.activation(x)

        mean = nn.Dense(
            self.action_dim,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.zeros,
        )(x)

        log_std = self.param(
            "log_std",
            lambda rng, shape: jnp.full(shape, jnp.log(self.init_std)),
            (self.action_dim,),
        )
        std = jnp.exp(log_std)

        # Broadcast std across batch if needed
        if mean.ndim > 1:
            batch_shape = mean.shape[:-1]
            std = jnp.broadcast_to(std, batch_shape + (self.action_dim,))

        return mean, std


class M4CriticHead(nn.Module):
    """MLP value head mapping fused features to scalar state-value estimate V(s)."""

    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: Callable = nn.tanh

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        """Maps fused feature vector to scalar value estimate.

        Args:
            x: Fused features of shape (..., feature_dim), e.g. (..., 122).

        Returns:
            Scalar value estimate V(s) of shape (...,).
        """
        for hidden_dim in self.hidden_dims:
            x = nn.Dense(
                hidden_dim,
                kernel_init=nn.initializers.orthogonal(jnp.sqrt(2.0)),
                bias_init=nn.initializers.zeros,
            )(x)
            x = self.activation(x)

        value = nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(1.0),
            bias_init=nn.initializers.zeros,
        )(x)

        return jnp.squeeze(value, axis=-1)


# ---------------------------------------------------------------------------
# Standalone Actor and Critic Modules
# ---------------------------------------------------------------------------

class M4Actor(nn.Module):
    """Standalone M4 Actor Network with integrated M4FeatureExtractor."""

    architecture: str = "mlp"
    config: Optional[HistoryEncoderConfig] = None
    history_config: Optional[HistoryConfig] = None
    action_dim: int = 23
    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: Callable = nn.tanh
    init_std: float = 1.0

    def setup(self):
        self.feature_extractor = M4FeatureExtractor(
            architecture=self.architecture,
            config=self.config,
            history_config=self.history_config,
        )
        self.actor_head = M4ActorHead(
            action_dim=self.action_dim,
            hidden_dims=self.hidden_dims,
            activation=self.activation,
            init_std=self.init_std,
        )

    def __call__(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
    ) -> Tuple[jax.Array, jax.Array]:
        """Computes Gaussian action distribution parameters from policy observation."""
        features = self.feature_extractor(policy_obs)
        return self.actor_head(features)

    def sample_action(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
        rng: jax.Array,
    ) -> Tuple[jax.Array, jax.Array]:
        """Samples action and evaluates its log-probability."""
        mean, std = self(policy_obs)
        return sample_gaussian(rng, mean, std)


class M4Critic(nn.Module):
    """Standalone M4 Critic Network with integrated M4FeatureExtractor."""

    architecture: str = "mlp"
    config: Optional[HistoryEncoderConfig] = None
    history_config: Optional[HistoryConfig] = None
    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: Callable = nn.tanh

    def setup(self):
        self.feature_extractor = M4FeatureExtractor(
            architecture=self.architecture,
            config=self.config,
            history_config=self.history_config,
        )
        self.critic_head = M4CriticHead(
            hidden_dims=self.hidden_dims,
            activation=self.activation,
        )

    def __call__(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
    ) -> jax.Array:
        """Predicts scalar state-value V(s) from policy observation."""
        features = self.feature_extractor(policy_obs)
        return self.critic_head(features)


# ---------------------------------------------------------------------------
# Joint M4 Actor-Critic Network
# ---------------------------------------------------------------------------

class M4ActorCritic(nn.Module):
    """Joint M4 Actor-Critic Network.

    Supports configurable encoder sharing between actor and critic trunks:
        - share_feature_extractor=True: Single M4FeatureExtractor submodule shared by
          both actor and critic heads (more efficient inference, shared representation).
        - share_feature_extractor=False: Independent M4FeatureExtractor submodules for
          actor and critic (eliminates gradient competition between policy and value losses).

    Attributes:
        architecture: History encoder architecture ('mlp', 'temporal_cnn', 'gru').
        config: Hyperparameters for the history encoder.
        history_config: Environment history settings.
        action_dim: Dimension of the continuous action space (default 23).
        hidden_dims: Layer dimensions of the MLP heads (default (256, 256)).
        activation: Non-linear activation function (default nn.tanh).
        init_std: Initial Gaussian standard deviation (default 1.0).
        share_feature_extractor: Whether actor and critic share the feature extractor.
    """

    architecture: str = "mlp"
    config: Optional[HistoryEncoderConfig] = None
    history_config: Optional[HistoryConfig] = None
    action_dim: int = 23
    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: Callable = nn.tanh
    init_std: float = 1.0
    share_feature_extractor: bool = True

    def setup(self):
        if self.share_feature_extractor:
            self.feature_extractor = M4FeatureExtractor(
                architecture=self.architecture,
                config=self.config,
                history_config=self.history_config,
            )
            self.actor_head = M4ActorHead(
                action_dim=self.action_dim,
                hidden_dims=self.hidden_dims,
                activation=self.activation,
                init_std=self.init_std,
            )
            self.critic_head = M4CriticHead(
                hidden_dims=self.hidden_dims,
                activation=self.activation,
            )
        else:
            self.actor = M4Actor(
                architecture=self.architecture,
                config=self.config,
                history_config=self.history_config,
                action_dim=self.action_dim,
                hidden_dims=self.hidden_dims,
                activation=self.activation,
                init_std=self.init_std,
            )
            self.critic = M4Critic(
                architecture=self.architecture,
                config=self.config,
                history_config=self.history_config,
                hidden_dims=self.hidden_dims,
                activation=self.activation,
            )

    def __call__(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Computes policy distribution parameters and value estimate.

        Args:
            policy_obs: Policy observation tuple (current_obs, (obs_hist, act_hist)).

        Returns:
            Tuple of:
                mean: Action mean, shape (..., action_dim).
                std: Action standard deviation, shape (..., action_dim).
                value: State-value estimate V(s), shape (...,).
        """
        if self.share_feature_extractor:
            features = self.feature_extractor(policy_obs)
            mean, std = self.actor_head(features)
            value = self.critic_head(features)
        else:
            mean, std = self.actor(policy_obs)
            value = self.critic(policy_obs)

        return mean, std, value

    def get_action_and_value(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
        rng: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Samples action, computes log-probability, and evaluates state-value V(s).

        Args:
            policy_obs: Policy observation tuple.
            rng: JAX PRNGKey for stochastic action sampling.

        Returns:
            Tuple of:
                action: Sampled action, shape (..., action_dim).
                log_prob: Scalar log-probability, shape (...,).
                value: Scalar state-value, shape (...,).
        """
        mean, std, value = self(policy_obs)
        action, log_prob = sample_gaussian(rng, mean, std)
        return action, log_prob, value

    def evaluate_action(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
        action: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Evaluates given actions under current policy, returning log-probs, entropy, and value.

        Used during PPO surrogate loss evaluation and optimization.

        Args:
            policy_obs: Policy observation tuple.
            action: Actions to evaluate, shape (..., action_dim).

        Returns:
            Tuple of:
                log_prob: Log-probability of action, shape (...,).
                entropy: Differential policy entropy, shape (...,).
                value: State-value estimate V(s), shape (...,).
        """
        mean, std, value = self(policy_obs)
        log_prob = gaussian_log_prob(action, mean, std)
        entropy = gaussian_entropy(std)
        return log_prob, entropy, value

    def evaluate_value(
        self,
        policy_obs: Union[Tuple[Any, ...], jax.Array],
    ) -> jax.Array:
        """Evaluates only state-value estimate V(s) for rollout bootstrap."""
        if self.share_feature_extractor:
            features = self.feature_extractor(policy_obs)
            return self.critic_head(features)
        else:
            return self.critic(policy_obs)


# ---------------------------------------------------------------------------
# M4 Policy Adapter for RolloutCollector
# ---------------------------------------------------------------------------

class M4PolicyAdapter:
    """Adapter bridging JAX M4ActorCritic to RolloutCollector NumPy interface.

    Fulfills the PolicyAdapter protocol in src.training.collector:
        step(policy_obs) -> (actions, log_probs, values) as NumPy ndarrays.
        evaluate_value(policy_obs) -> values as NumPy ndarray.

    Manages JAX PRNGKey splitting, executes compiled JAX inference, and converts
    outputs to NumPy arrays.
    """

    def __init__(
        self,
        model: M4ActorCritic,
        variables: Dict[str, Any],
        rng: Optional[jax.Array] = None,
        jit_compile: bool = True,
    ):
        """Initializes the M4 policy adapter.

        Args:
            model: Instantiated M4ActorCritic Linen module.
            variables: Model parameters dictionary {'params': ...}.
            rng: Initial JAX PRNGKey (defaults to jax.random.PRNGKey(0)).
            jit_compile: Whether to JIT-compile step and value functions.
        """
        self.model = model
        self.variables = variables
        self.rng = rng if rng is not None else jax.random.PRNGKey(0)

        def _step_fn(vars_dict, obs_pytree, key):
            return self.model.apply(
                vars_dict,
                obs_pytree,
                key,
                method=self.model.get_action_and_value,
            )

        def _val_fn(vars_dict, obs_pytree):
            return self.model.apply(
                vars_dict,
                obs_pytree,
                method=self.model.evaluate_value,
            )

        if jit_compile:
            self._step_fn = jax.jit(_step_fn)
            self._val_fn = jax.jit(_val_fn)
        else:
            self._step_fn = _step_fn
            self._val_fn = _val_fn

    def step(self, policy_obs: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Executes one policy step on environment observation."""
        self.rng, step_rng = jax.random.split(self.rng)
        actions, log_probs, values = self._step_fn(self.variables, policy_obs, step_rng)
        return (
            np.asarray(actions, dtype=np.float32),
            np.asarray(log_probs, dtype=np.float32),
            np.asarray(values, dtype=np.float32),
        )

    def evaluate_value(self, policy_obs: Any) -> np.ndarray:
        """Evaluates state-value V(s) at rollout boundary for bootstrapping."""
        values = self._val_fn(self.variables, policy_obs)
        return np.asarray(values, dtype=np.float32)

    def set_variables(self, new_variables: Dict[str, Any]):
        """Synchronizes model parameters with newly updated training weights."""
        self.variables = new_variables

    def get_variables(self) -> Dict[str, Any]:
        """Returns the current model parameters."""
        return self.variables
