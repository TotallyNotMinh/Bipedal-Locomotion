"""MLP History Encoder for M4 Temporal Context."""

from typing import Optional
import jax
import jax.numpy as jnp
from flax import linen as nn

from src.models.history_encoders.base import BaseHistoryEncoder, get_activation_fn


class MLPHistoryEncoder(BaseHistoryEncoder):
    """Feedforward Multi-Layer Perceptron History Encoder.

    Flattens the temporal dimension (K, Din) into a 1D vector and processes
    it via multi-layer dense projections into a compact latent vector z_t.
    """

    @nn.compact
    def __call__(
        self,
        observation_history: jax.Array,
        action_history: Optional[jax.Array] = None,
    ) -> jax.Array:
        # 1. Prepare and validate input tensor -> (B, K, Din)
        x = self._prepare_input(observation_history, action_history)
        batch_size = x.shape[0]

        # 2. Flatten temporal and feature dimensions -> (B, K * Din)
        x = x.reshape((batch_size, -1))

        # 3. Dense Hidden Layers
        act_fn = get_activation_fn(self.config.activation)
        for h_dim in self.config.mlp_hidden_dims:
            x = nn.Dense(features=h_dim)(x)
            x = act_fn(x)

        # 4. Latent Projection Layer
        z = nn.Dense(features=self.config.embedding_dim)(x)

        # 5. Output Layer Normalization (stabilizes downstream policy fusion)
        if self.config.use_layer_norm:
            z = nn.LayerNorm()(z)

        # Return (dz,) if single unbatched input was passed, otherwise (B, dz)
        if observation_history.ndim == 2:
            z = z.squeeze(axis=0)

        return z
