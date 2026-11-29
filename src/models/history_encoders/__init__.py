"""M4 Learned History Encoders for Unitree G1 Locomotion."""

from typing import Optional, Dict, Any
import jax
from flax import linen as nn

from src.models.history_encoders.config import HistoryEncoderConfig
from src.models.history_encoders.base import BaseHistoryEncoder
from src.models.history_encoders.mlp_encoder import MLPHistoryEncoder
from src.models.history_encoders.temporal_cnn import TemporalCNNEncoder
from src.models.history_encoders.gru_encoder import GRUHistoryEncoder
from src.envs.history_wrapper import HistoryConfig

__all__ = [
    "HistoryEncoderConfig",
    "BaseHistoryEncoder",
    "MLPHistoryEncoder",
    "TemporalCNNEncoder",
    "GRUHistoryEncoder",
    "create_history_encoder",
    "count_parameters",
]


def create_history_encoder(
    architecture: str,
    config: Optional[HistoryEncoderConfig] = None,
    history_config: Optional[HistoryConfig] = None,
) -> BaseHistoryEncoder:
    """Factory function for instantiating a history encoder architecture.

    Args:
        architecture: One of 'mlp', 'cnn', 'temporal_cnn', 'gru'.
        config: Optional HistoryEncoderConfig instance (contains only model hyperparameters).
        history_config: Optional HistoryConfig instance from src.envs.history_wrapper
                        (specifies environment settings like include_actions).

    Returns:
        Instantiated Flax Linen Module.
    """
    cfg = config or HistoryEncoderConfig()
    arch = architecture.lower()

    if arch == "mlp":
        return MLPHistoryEncoder(config=cfg, history_config=history_config)
    elif arch in ("cnn", "temporal_cnn"):
        return TemporalCNNEncoder(config=cfg, history_config=history_config)
    elif arch == "gru":
        return GRUHistoryEncoder(config=cfg, history_config=history_config)
    else:
        raise ValueError(
            f"Unknown architecture '{architecture}'. Supported: 'mlp', 'temporal_cnn', 'gru'"
        )


def count_parameters(variables: Dict[str, Any]) -> int:
    """Computes total number of trainable parameters in a Flax variables dict."""
    params = variables.get("params", variables)
    return sum(x.size for x in jax.tree_util.tree_leaves(params))
