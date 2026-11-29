"""Models package for Unitree G1 humanoid locomotion research."""

from src.models.history_encoders import (
    HistoryEncoderConfig,
    BaseHistoryEncoder,
    MLPHistoryEncoder,
    TemporalCNNEncoder,
    GRUHistoryEncoder,
    create_history_encoder,
    count_parameters,
)
from src.models.m4_feature_extractor import (
    M4FeatureExtractor,
    create_m4_feature_extractor,
)
from src.models.m4_actor_critic import (
    gaussian_log_prob,
    gaussian_entropy,
    sample_gaussian,
    M4ActorHead,
    M4CriticHead,
    M4Actor,
    M4Critic,
    M4ActorCritic,
    M4PolicyAdapter,
)

__all__ = [
    "HistoryEncoderConfig",
    "BaseHistoryEncoder",
    "MLPHistoryEncoder",
    "TemporalCNNEncoder",
    "GRUHistoryEncoder",
    "create_history_encoder",
    "count_parameters",
    "M4FeatureExtractor",
    "create_m4_feature_extractor",
    "gaussian_log_prob",
    "gaussian_entropy",
    "sample_gaussian",
    "M4ActorHead",
    "M4CriticHead",
    "M4Actor",
    "M4Critic",
    "M4ActorCritic",
    "M4PolicyAdapter",
]
