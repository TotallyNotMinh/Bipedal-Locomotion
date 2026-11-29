"""Configuration dataclass for M4 Learned History Encoders."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class HistoryEncoderConfig:
    """Configuration containing ONLY M4 architecture-specific hyperparameters.

    Environment dimensions (obs_dim, action_dim) and temporal settings
    (history_length, include_actions) are NOT defined or duplicated here.
    They are derived dynamically from the existing environment/history configuration
    (e.g., HistoryConfig from src.envs.history_wrapper) or from the input tensor shapes
    at runtime.
    """

    # Latent embedding dimension z_t
    embedding_dim: int = 64

    # Architecture-specific hyperparameters
    mlp_hidden_dims: Tuple[int, ...] = (256, 128)
    conv_channels: Tuple[int, ...] = (64, 64)
    conv_kernel_size: int = 3
    gru_hidden_dim: int = 64

    # Normalization and activation
    activation: str = "elu"  # "elu", "relu", "tanh", "silu", "gelu"
    use_layer_norm: bool = True
