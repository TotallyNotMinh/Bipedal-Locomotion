"""Configuration and progress checks for saved Kaggle PPO segments."""

import json
import math
from pathlib import Path


SEGMENT_TARGET = 10_000_000
MINIBATCH_SIZE = 64
BENCHMARK_ENVS = (128, 256, 512)
PPO_PROFILES = {
    "legacy": dict(learning_rate=1e-4, num_updates_per_batch=1),
    "controlled": dict(learning_rate=3e-4, num_updates_per_batch=4),
}
COMPATIBLE_SETTINGS = (
    "model", "task", "seed", "actor_fields", "observation_width", "actions",
    "actor_width", "history_length", "terrain_sha256", "terrain", "difficulty",
    "network", "warp_contact_capacity", "control_dt", "physics_dt",
    "simulator_backend", "observation_shapes", "packages", "actor_velocity",
    "actor_upstream", "ppo_profile",
)
COMPATIBLE_PPO = (
    "action_repeat", "batch_size", "clipping_epsilon", "discounting",
    "entropy_cost", "episode_length", "learning_rate", "max_grad_norm",
    "normalize_observations", "num_envs", "num_minibatches",
    "num_updates_per_batch", "reward_scaling", "unroll_length",
)


def segment_steps(target, num_envs, unroll_length, action_repeat=1):
    """Round a nominal segment up to a complete Brax rollout batch."""
    if min(target, num_envs, unroll_length, action_repeat) <= 0:
        raise ValueError("Segment size and rollout dimensions must be positive")
    unit = num_envs * unroll_length * action_repeat
    return math.ceil(target / unit) * unit


def apply_ppo_profile(ppo, name, num_envs):
    if name not in PPO_PROFILES:
        raise ValueError(f"Unknown PPO profile: {name}")
    if name == "controlled" and num_envs % MINIBATCH_SIZE:
        raise ValueError("Controlled PPO needs a multiple of 64 environments")
    ppo.update(PPO_PROFILES[name])
    ppo.update(batch_size=MINIBATCH_SIZE if name == "controlled" else num_envs,
               num_minibatches=num_envs // MINIBATCH_SIZE if name == "controlled" else 1)
    return ppo


def check_compatible(previous, current):
    """Reject a policy whose simulator, observation, network or PPO differs."""
    # Saved settings have passed through JSON, which turns shape and network
    # tuples into lists. Compare the same serialized representation on both sides.
    previous = json.loads(json.dumps(previous, allow_nan=False))
    current = json.loads(json.dumps(current, allow_nan=False))
    different = [key for key in COMPATIBLE_SETTINGS
                 if previous.get(key) != current.get(key)]
    different.extend(f"ppo.{key}" for key in COMPATIBLE_PPO
                     if previous["ppo"].get(key) != current["ppo"].get(key))
    if different:
        raise ValueError("Incompatible checkpoint settings: " + ", ".join(different))


def latest_checkpoint(run):
    path = Path(run) / "checkpoints"
    checkpoints = [p for p in path.iterdir() if p.is_dir() and p.name.isdigit()] if path.exists() else []
    if not checkpoints:
        raise ValueError(f"No Brax checkpoint in {path}")
    return max(checkpoints, key=lambda p: int(p.name))


def fixed_command_summary(evaluation, control_dt=0.02):
    rows = {}
    for scenario in evaluation["scenarios"]:
        speed = float(scenario["forward_command_mps"])
        episodes = scenario["episodes"]
        if len(episodes) != 10:
            raise ValueError("Fixed-command gate requires ten trials per command")
        rows[str(speed)] = dict(
            mean_duration_s=sum(e["steps"] for e in episodes) * control_dt / len(episodes),
            mean_tracking_error_mps=sum(e["tracking_error_mps"] for e in episodes) / len(episodes),
            walking_passes=sum(bool(e["walking_pass"]) for e in episodes),
        )
    if set(rows) != {"0.0", "0.5"}:
        raise ValueError("Expected standing and 0.5 m/s walking trials")
    return rows


def stalled(history):
    """Two segments without longer survival on either command need inspection."""
    if len(history) < 3:
        return False
    return all(history[-1][speed]["mean_duration_s"] <= history[-3][speed]["mean_duration_s"]
               for speed in ("0.0", "0.5"))
