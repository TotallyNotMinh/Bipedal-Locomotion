"""M4 Feature Extractor: Fusing Current Observations with Learned History Embeddings.

This module implements the feature extraction and fusion pipeline for M4:
    (current_obs, structured_history)
        -> M4 history encoder (MLP, Temporal CNN, or GRU)
        -> history embedding z_t
        -> concatenate([current_obs, z_t])
        -> actor-ready features x_t

Guarantees:
- Pure feature extraction without inventing actor/critic/PPO interfaces.
- Zero hardcoded environment dimensions (dynamically derived from inputs & HistoryConfig).
- Full compatibility with single-step (unbatched) and batched inputs.
- Full JIT, VMAP, and reverse-mode automatic differentiation compatibility.
- Seamless compatibility with both local UnifiedG1TerrainEnv and upstream environments.
"""

from typing import Any, Optional, Tuple, Union
import jax
import jax.numpy as jnp
from flax import linen as nn

from src.models.history_encoders.config import HistoryEncoderConfig
from src.models.history_encoders.base import BaseHistoryEncoder
from src.models.history_encoders import create_history_encoder
from src.envs.history_wrapper import HistoryConfig


class M4FeatureExtractor(nn.Module):
    """M4 Feature Extractor Module.

    Integrates a learned history encoder (MLP, Temporal CNN, or GRU) with current
    proprioceptive observations by producing a latent representation z_t and
    fusing it with current_obs along the final feature axis.

    Attributes:
        architecture: History encoder architecture ('mlp', 'temporal_cnn', 'cnn', 'gru').
        config: Architecture-specific hyperparameters (HistoryEncoderConfig).
        history_config: Environment history settings (HistoryConfig).
    """

    architecture: str = "mlp"
    config: Optional[HistoryEncoderConfig] = None
    history_config: Optional[HistoryConfig] = None

    def setup(self):
        """Initializes the underlying history encoder submodule."""
        cfg = self.config or HistoryEncoderConfig()
        self.encoder: BaseHistoryEncoder = create_history_encoder(
            architecture=self.architecture,
            config=cfg,
            history_config=self.history_config,
        )

    def _parse_inputs(
        self,
        current_obs: Union[jax.Array, Tuple[Any, ...]],
        structured_history: Optional[Union[Tuple[Any, ...], jax.Array]] = None,
        action_history: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array, Optional[jax.Array]]:
        """Parses and standardizes flexible input formats into individual JAX arrays.

        Supported input call signatures:
        1. All-in-one policy input tuple from environment:
           extractor((current_obs, (obs_history, act_history)))
        2. Unpacked tuple from environment:
           extractor(current_obs, (obs_history, act_history))
        3. Explicit 3-argument call:
           extractor(current_obs, obs_history, act_history)
        4. Observation-only history call:
           extractor(current_obs, obs_history)
        """
        # Case 1: Entire (current_obs, structured_history) tuple passed as first arg
        if structured_history is None and isinstance(current_obs, (tuple, list)):
            if len(current_obs) != 2:
                raise ValueError(
                    f"Expected 2-element tuple (current_obs, structured_history), "
                    f"got tuple of length {len(current_obs)}"
                )
            current_obs_arr = current_obs[0]
            hist = current_obs[1]
        else:
            current_obs_arr = current_obs
            hist = structured_history

        # Case 2: History is structured as (obs_history, act_history)
        if isinstance(hist, (tuple, list)):
            obs_hist = hist[0]
            act_hist = hist[1] if len(hist) > 1 else None
        else:
            obs_hist = hist
            act_hist = action_history

        if obs_hist is None:
            raise ValueError(
                "observation_history must be provided either within structured_history or as the 2nd argument."
            )

        current_obs_arr = jnp.asarray(current_obs_arr)
        obs_hist = jnp.asarray(obs_hist)
        if act_hist is not None:
            act_hist = jnp.asarray(act_hist)

        return current_obs_arr, obs_hist, act_hist

    def encode_history(
        self,
        observation_history: jax.Array,
        action_history: Optional[jax.Array] = None,
    ) -> jax.Array:
        """Encodes structured temporal history into latent embedding z_t.

        Args:
            observation_history: Past observations, shape (K, obs_dim) or (B, K, obs_dim).
            action_history: Optional past actions, shape (K, act_dim) or (B, K, act_dim).

        Returns:
            Latent representation z_t, shape (embedding_dim,) or (B, embedding_dim).
        """
        return self.encoder(observation_history, action_history)

    def fuse(self, current_obs: jax.Array, embedding: jax.Array) -> jax.Array:
        """Concatenates current observation and history embedding along feature dimension.

        Args:
            current_obs: Current observation o_t, shape (..., obs_dim).
            embedding: History embedding z_t, shape (..., embedding_dim).

        Returns:
            Fused actor-ready feature vector x_t = [o_t, z_t], shape (..., obs_dim + embedding_dim).
        """
        if current_obs.shape[:-1] != embedding.shape[:-1]:
            raise ValueError(
                f"Batch shape mismatch between current_obs {current_obs.shape} "
                f"and history embedding {embedding.shape}."
            )
        return jnp.concatenate([current_obs, embedding], axis=-1)

    def __call__(
        self,
        current_obs: Union[jax.Array, Tuple[Any, ...]],
        structured_history: Optional[Union[Tuple[Any, ...], jax.Array]] = None,
        action_history: Optional[jax.Array] = None,
        return_embedding: bool = False,
    ) -> Union[jax.Array, Tuple[jax.Array, jax.Array]]:
        """Processes current observation and structured history into actor-ready features.

        Args:
            current_obs: Current observation tensor or (current_obs, structured_history) tuple.
            structured_history: (obs_hist, act_hist) tuple, or obs_hist array.
            action_history: Optional act_hist array if structured_history was passed as obs_hist.
            return_embedding: If True, returns (fused_features, z_t). Default False.

        Returns:
            fused_features x_t of shape (..., obs_dim + embedding_dim),
            or tuple (fused_features, z_t) if return_embedding is True.
        """
        # 1. Parse and standardize inputs
        c_obs, obs_h, act_h = self._parse_inputs(current_obs, structured_history, action_history)

        # 2. Extract learned temporal embedding z_t
        z_t = self.encode_history(obs_h, act_h)

        # 3. Fuse current observation with latent embedding
        fused = self.fuse(c_obs, z_t)

        if return_embedding:
            return fused, z_t
        return fused


def create_m4_feature_extractor(
    architecture: str = "mlp",
    config: Optional[HistoryEncoderConfig] = None,
    history_config: Optional[HistoryConfig] = None,
) -> M4FeatureExtractor:
    """Factory helper to instantiate an M4FeatureExtractor module.

    Args:
        architecture: History encoder architecture ('mlp', 'temporal_cnn', 'gru').
        config: Hyperparameters for the encoder.
        history_config: History buffer configuration (e.g. from environment).

    Returns:
        Configured M4FeatureExtractor instance.
    """
    return M4FeatureExtractor(
        architecture=architecture,
        config=config,
        history_config=history_config,
    )
