"""Environments and physics adapters for Unitree G1 humanoid locomotion."""

from src.envs.history_wrapper import (
    HistoryConfig,
    HistoryBuffer,
    format_policy_input,
)
from src.envs.g1_terrain_env import (
    G1EnvConfig,
    UnifiedG1TerrainEnv,
)
from src.envs.physics_adapter import (
    MuJoCoG1PhysicsAdapter,
    create_physics_transition_fn,
    CONTROLLED_ACTUATOR_INDICES,
    EXCLUDED_WRIST_INDICES,
    CONTROLLED_JOINT_NAMES,
)

__all__ = [
    "HistoryConfig",
    "HistoryBuffer",
    "format_policy_input",
    "G1EnvConfig",
    "UnifiedG1TerrainEnv",
    "MuJoCoG1PhysicsAdapter",
    "create_physics_transition_fn",
    "CONTROLLED_ACTUATOR_INDICES",
    "EXCLUDED_WRIST_INDICES",
    "CONTROLLED_JOINT_NAMES",
]
