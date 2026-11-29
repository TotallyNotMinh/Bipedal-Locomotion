"""Temporal 1D Convolutional History Encoder for M4 Temporal Context."""

from typing import Optional
import jax
import jax.numpy as jnp
from flax import linen as nn

from src.models.history_encoders.base import BaseHistoryEncoder, get_activation_fn


class TemporalCNNEncoder(BaseHistoryEncoder):
    """Temporal 1D Convolutional History Encoder.

    Applies causal/temporal 1D convolutions along the time dimension K,
    extracting local derivative signatures (velocity changes, impact shocks)
    with shared filter weights, followed by temporal pooling and projection.
    """

    @nn.compact
    def __call__(
        self,
        observation_history: jax.Array,
        action_history: Optional[jax.Array] = None,
    ) -> jax.Array:
        # 1. Prepare and validate input tensor -> (B, K, Din)
        x = self._prepare_input(observation_history, action_history)

        act_fn = get_activation_fn(self.config.activation)
        k_size = self.config.conv_kernel_size

        # 2. Sequential 1D Temporal Convolutions
        for channels in self.config.conv_channels:
            x = nn.Conv(
                features=channels,
                kernel_size=(k_size,),
                padding="SAME",
            )(x)
            x = act_fn(x)

        # 3. Temporal Pooling across the time axis K -> (B, last_channel)
        # Using mean pooling extracts the summary temporal feature map
        x = jnp.mean(x, axis=1)

        # 4. Latent Projection Layer -> (B, dz)
        z = nn.Dense(features=self.config.embedding_dim)(x)

        # 5. Output Layer Normalization
        if self.config.use_layer_norm:
            z = nn.LayerNorm()(z)

        if observation_history.ndim == 2:
            z = z.squeeze(axis=0)

        return z
