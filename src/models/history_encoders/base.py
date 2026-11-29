"""Base module and utilities for M4 Learned History Encoders in Flax."""

from typing import Optional, Callable
import jax
import jax.numpy as jnp
from flax import linen as nn

from src.models.history_encoders.config import HistoryEncoderConfig
from src.envs.history_wrapper import HistoryConfig


def get_activation_fn(name: str) -> Callable[[jax.Array], jax.Array]:
    """Resolves string activation name to a Flax/JAX activation function."""
    activations = {
        "elu": nn.elu,
        "relu": nn.relu,
        "tanh": nn.tanh,
        "silu": nn.silu,
        "gelu": nn.gelu,
    }
    key = name.lower()
    if key not in activations:
        raise ValueError(f"Unsupported activation '{name}'. Available: {list(activations.keys())}")
    return activations[key]


class BaseHistoryEncoder(nn.Module):
    """Abstract base class for all history encoder architectures.

    Derives observation dimension, action dimension, and history length
    dynamically from the input tensor shapes or from the provided HistoryConfig.
    Does NOT hardcode any environment dimensions.
    """

    config: HistoryEncoderConfig
    history_config: Optional[HistoryConfig] = None

    def _prepare_input(
        self,
        observation_history: jax.Array,
        action_history: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Validates shapes and prepares history tensor for encoding.

        The decision to include action history is governed by:
        1. self.history_config.include_actions if history_config is provided (single source of truth).
        2. Otherwise, dynamically whether action_history is passed (action_history is not None).

        Args:
            observation_history: Tensor of shape (B, K, obs_dim) or (K, obs_dim).
            action_history: Optional tensor of shape (B, K, action_dim) or (K, action_dim).

        Returns:
            Preprocessed tensor of shape (B, K, feature_dim).
        """
        # Ensure 3D (B, K, D)
        obs = observation_history
        if obs.ndim == 2:
            obs = jnp.expand_dims(obs, axis=0)
        elif obs.ndim != 3:
            raise ValueError(f"observation_history must be 2D (K, D) or 3D (B, K, D), got shape {obs.shape}")

        # Determine whether action history should be concatenated
        if self.history_config is not None:
            include_actions = self.history_config.include_actions
        else:
            include_actions = action_history is not None

        if include_actions:
            if action_history is None:
                raise ValueError(
                    "include_actions is True in history_config, but action_history was not provided."
                )
            act = action_history
            if act.ndim == 2:
                act = jnp.expand_dims(act, axis=0)
            elif act.ndim != 3:
                raise ValueError(f"action_history must be 2D or 3D, got shape {act.shape}")

            if obs.shape[:2] != act.shape[:2]:
                raise ValueError(
                    f"Batch and temporal shapes must match: obs={obs.shape[:2]}, act={act.shape[:2]}"
                )
            combined = jnp.concatenate([obs, act], axis=-1)
        else:
            combined = obs

        return combined
