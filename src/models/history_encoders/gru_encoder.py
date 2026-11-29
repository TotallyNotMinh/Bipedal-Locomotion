"""Gated Recurrent Unit (GRU) History Encoder for M4 Temporal Context."""

from typing import Optional
import jax
import jax.numpy as jnp
from flax import linen as nn

from src.models.history_encoders.base import BaseHistoryEncoder


class GRUHistoryEncoder(BaseHistoryEncoder):
    """Gated Recurrent Unit History Encoder.

    Sequentially updates a recurrent hidden state across the K history steps
    using an nn.GRUCell, followed by projection of the final hidden state to
    the latent representation z_t.
    """

    @nn.compact
    def __call__(
        self,
        observation_history: jax.Array,
        action_history: Optional[jax.Array] = None,
    ) -> jax.Array:
        # 1. Prepare and validate input tensor -> (B, K, Din)
        x = self._prepare_input(observation_history, action_history)
        batch_size, k_steps, _ = x.shape
        hidden_dim = self.config.gru_hidden_dim

        # 2. Recurrent Cell Initialization
        cell = nn.GRUCell(features=hidden_dim)
        carry = jnp.zeros((batch_size, hidden_dim), dtype=x.dtype)

        # 3. Sequential Recurrent State Updates over Time K
        for t in range(k_steps):
            carry, _ = cell(carry, x[:, t, :])

        # 4. Latent Projection Layer from final hidden state -> (B, dz)
        z = nn.Dense(features=self.config.embedding_dim)(carry)

        # 5. Output Layer Normalization
        if self.config.use_layer_norm:
            z = nn.LayerNorm()(z)

        if observation_history.ndim == 2:
            z = z.squeeze(axis=0)

        return z
