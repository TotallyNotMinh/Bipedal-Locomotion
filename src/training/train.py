"""End-to-End PPO Training Runner for Unitree G1 Humanoid Locomotion.

This module provides the complete training, checkpointing, evaluation, and logging pipeline:
    1. Loads unified configuration (CLI overrides + YAML).
    2. Initializes real MuJoCo CPU physics environments (UnifiedG1EnvAdapter with require_physics=True).
    3. Builds M4 Actor-Critic (MLP, Temporal CNN, or GRU history encoder).
    4. Initializes PPOTrainer (Optax Adam, global gradient clipping, advantage normalization).
    5. Coordinates the training loop:
       Rollout collection -> GAE calculation -> PPO optimization -> Policy weight sync -> Logging.
    6. Saves/resumes full checkpoints (Flax parameters, Optax optimizer state, counters, config).
    7. Executes deterministic evaluation periodically in isolated evaluation environments.
    8. Records diagnostic metrics to console and machine-readable JSONL logs.
"""

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import pickle
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import yaml
import jax
import jax.numpy as jnp

from src.models.history_encoders.config import HistoryEncoderConfig
from src.models.m4_actor_critic import M4ActorCritic, M4PolicyAdapter
from src.envs.history_wrapper import HistoryConfig
from src.envs.g1_terrain_env import UnifiedG1TerrainEnv, G1EnvConfig
from src.envs.physics_adapter import MuJoCoG1PhysicsAdapter
from src.training.rollout_buffer import RolloutBuffer, RolloutConfig
from src.training.collector import UnifiedG1EnvAdapter, RolloutCollector
from src.training.ppo import PPOConfig, PPOMetrics, PPOTrainer


# ---------------------------------------------------------------------------
# 1. Unified Training Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    """Unified configuration for training, environment, model, and PPO hyperparameters."""

    # Experiment & Environment
    exp_name: str = "g1_ppo_m4"
    output_dir: str = "results/experiments"
    seed: int = 42
    num_envs: int = 4
    total_timesteps: int = 100_000  # Target minimum environment transitions (collected in batches of num_envs * rollout_length)
    rollout_length: int = 32
    checkpoint_interval: int = 10
    eval_interval: int = 10
    eval_episodes: int = 2
    eval_max_steps: int = 250

    # Model architecture
    encoder_architecture: str = "mlp"  # "mlp", "temporal_cnn", "gru"
    embedding_dim: int = 64
    share_feature_extractor: bool = True
    init_std: float = 1.0

    # PPO hyperparameters
    learning_rate: float = 3e-4
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    update_epochs: int = 4
    num_minibatches: int = 4
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    target_kl: Optional[float] = None
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Environment dimensions & contracts
    model_id: str = "M4"
    history_length: int = 5
    obs_dim: int = 58
    action_dim: int = 23
    terrain_config_path: str = "configs/terrain.yaml"
    nominal_pose_mode: str = "straight"
    reward_mode: str = "existing"

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "TrainConfig":
        """Loads configuration from a YAML file."""
        with open(yaml_path, "r") as f:
            raw = yaml.safe_load(f)

        flat_kwargs: Dict[str, Any] = {}
        # Parse nested sections if present
        for section in ("training", "model", "ppo", "environment"):
            if section in raw and isinstance(raw[section], dict):
                flat_kwargs.update(raw[section])

        # Also support flat keys
        for k, v in raw.items():
            if k not in ("training", "model", "ppo", "environment") and hasattr(cls, k):
                flat_kwargs[k] = v

        return cls(**{k: v for k, v in flat_kwargs.items() if hasattr(cls, k)})

    def to_dict(self) -> Dict[str, Any]:
        """Converts configuration to dictionary."""
        return asdict(self)


# ---------------------------------------------------------------------------
# 2. Checkpointing and State Serialization
# ---------------------------------------------------------------------------

def save_checkpoint(
    checkpoint_path: Union[str, Path],
    params: Any,
    opt_state: Any,
    iteration: int,
    total_steps: int,
    config: TrainConfig,
    rng: jax.Array,
) -> Path:
    """Saves model parameters, optimizer state, step counters, and configuration.

    Args:
        checkpoint_path: Target .pkl file path.
        params: Model parameters PyTree.
        opt_state: Optax optimizer state PyTree.
        iteration: Current training iteration counter.
        total_steps: Total accumulated environment steps.
        config: TrainConfig instance.
        rng: Current JAX PRNG key.

    Returns:
        Path to saved checkpoint.
    """
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "params": params,
        "opt_state": opt_state,
        "iteration": iteration,
        "total_steps": total_steps,
        "config": config.to_dict(),
        "rng": rng,
    }

    with open(path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    return path


def load_checkpoint(
    checkpoint_path: Union[str, Path],
) -> Dict[str, Any]:
    """Loads a full training checkpoint from disk.

    Returns:
        Dictionary containing params, opt_state, iteration, total_steps, config, rng.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    with open(path, "rb") as f:
        state = pickle.load(f)

    return state


# ---------------------------------------------------------------------------
# 3. Deterministic Policy Evaluation
# ---------------------------------------------------------------------------

def evaluate_policy(
    model: M4ActorCritic,
    variables: Dict[str, Any],
    eval_env: UnifiedG1EnvAdapter,
    num_episodes: int = 2,
    max_steps_per_episode: int = 250,
) -> Dict[str, Any]:
    """Runs deterministic policy evaluation using Gaussian mean actions without updating weights.

    Args:
        model: M4ActorCritic Linen module.
        variables: Model parameters dict {'params': ...}.
        eval_env: Dedicated evaluation environment adapter.
        num_episodes: Number of evaluation episodes to average over.
        max_steps_per_episode: Maximum steps per evaluation episode.

    Returns:
        Dictionary containing mean reward, mean length, forward velocity, tracking error, and fall stats.
    """
    episode_rewards: List[float] = []
    episode_lengths: List[int] = []
    episode_fwd_vels: List[float] = []
    episode_lin_errors: List[float] = []
    episode_ang_errors: List[float] = []
    episode_term_reasons: List[str] = []
    fall_terminations: int = 0
    termination_reasons: Dict[str, int] = {"fall_height": 0, "excessive_tilt": 0, "horizon_reached": 0}

    for _ in range(num_episodes):
        policy_obs = eval_env.reset()
        cum_reward = 0.0
        steps = 0
        step_fwd_vels = []
        step_lin_errors = []
        step_ang_errors = []
        step_knee_sats = []
        step_overall_sats = []

        for _ in range(max_steps_per_episode):
            steps += 1
            # Deterministic action selection: use mean directly
            mean, _, _ = model.apply(variables, policy_obs)
            action = np.asarray(mean, dtype=np.float32)

            # Measure target saturation if physics adapter is present
            if hasattr(eval_env, "physics_adapter") and eval_env.physics_adapter is not None:
                ad = eval_env.physics_adapter
                raw_t = ad.q_default_23 + ad.action_scale * action[0]
                clamped_t = np.clip(raw_t, ad.joint_limits_23[:, 0], ad.joint_limits_23[:, 1])
                sat_mask = (raw_t != clamped_t)
                step_knee_sats.append(float(np.mean(sat_mask[[3, 9]])))
                step_overall_sats.append(float(np.mean(sat_mask)))

            policy_obs, rewards, dones, info = eval_env.step(action)
            cum_reward += float(rewards[0])

            # Extract kinematic measurements from observation
            curr_obs = policy_obs[0] if isinstance(policy_obs, (tuple, list)) else policy_obs
            # obs[0:3] = ang_vel, obs[6:9] = cmd_vel, obs[9:12] = lin_vel
            ang_vel = curr_obs[0, 0:3]
            cmd_vel = curr_obs[0, 6:9]
            lin_vel = curr_obs[0, 9:12]

            fwd_vel = float(lin_vel[0])
            lin_err = float(np.sqrt((lin_vel[0] - cmd_vel[0]) ** 2 + (lin_vel[1] - cmd_vel[1]) ** 2))
            ang_err = float(np.abs(ang_vel[2] - cmd_vel[2]))

            step_fwd_vels.append(fwd_vel)
            step_lin_errors.append(lin_err)
            step_ang_errors.append(ang_err)

            if dones[0]:
                fall_terminations += 1
                # Diagnose termination reason from physics state if available
                term_reason = "fall_height"
                if hasattr(eval_env, "physics_adapter") and eval_env.physics_adapter is not None:
                    d = eval_env.physics_adapter.data_list[0]
                    pelvis_z = float(d.xpos[eval_env.physics_adapter.pelvis_body_id, 2])
                    r_mat = d.xmat[eval_env.physics_adapter.pelvis_body_id].reshape(3, 3)
                    proj_gz = float(r_mat[2, 2])
                    if pelvis_z < eval_env.physics_adapter.fall_height_threshold:
                        term_reason = "fall_height"
                    elif proj_gz < eval_env.physics_adapter.tilt_gravity_threshold:
                        term_reason = "excessive_tilt"
                    else:
                        term_reason = "fall_height"
                termination_reasons[term_reason] += 1
                break
        else:
            term_reason = "horizon_reached"
            termination_reasons["horizon_reached"] += 1

        episode_rewards.append(cum_reward)
        episode_lengths.append(steps)
        episode_fwd_vels.append(float(np.mean(step_fwd_vels)) if step_fwd_vels else 0.0)
        episode_lin_errors.append(float(np.mean(step_lin_errors)) if step_lin_errors else 0.0)
        episode_ang_errors.append(float(np.mean(step_ang_errors)) if step_ang_errors else 0.0)
        episode_term_reasons.append(term_reason)

    return {
        "eval_mean_reward": float(np.mean(episode_rewards)),
        "eval_std_reward": float(np.std(episode_rewards)),
        "eval_mean_length": float(np.mean(episode_lengths)),
        "eval_fall_count": fall_terminations,
        "eval_fall_rate": float(fall_terminations / max(1, num_episodes)),
        "eval_mean_forward_vel": float(np.mean(episode_fwd_vels)),
        "eval_mean_lin_vel_error": float(np.mean(episode_lin_errors)),
        "eval_mean_ang_vel_error": float(np.mean(episode_ang_errors)),
        "eval_knee_saturation": float(np.mean(step_knee_sats)) if step_knee_sats else 0.0,
        "eval_overall_saturation": float(np.mean(step_overall_sats)) if step_overall_sats else 0.0,
        "eval_termination_reasons": termination_reasons,
        "eval_per_episode": [
            {
                "episode": i + 1,
                "reward": round(float(episode_rewards[i]), 4),
                "length": int(episode_lengths[i]),
                "forward_vel": round(float(episode_fwd_vels[i]), 6),
                "lin_vel_error": round(float(episode_lin_errors[i]), 4),
                "ang_vel_error": round(float(episode_ang_errors[i]), 4),
                "termination_reason": episode_term_reasons[i],
            }
            for i in range(len(episode_rewards))
        ],
    }


# ---------------------------------------------------------------------------
# 4. End-to-End Training Loop
# ---------------------------------------------------------------------------

def train(
    config: TrainConfig,
    resume_checkpoint: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Executes the complete PPO training pipeline.

    Args:
        config: TrainConfig specification.
        resume_checkpoint: Optional path to a checkpoint to resume training from.

    Returns:
        Dictionary containing final training results, checkpoints, and history.
    """
    # 1. Setup Output & Logging Directory
    out_dir = Path(config.output_dir) / config.exp_name
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_log_path = out_dir / "metrics.jsonl"
    config_save_path = out_dir / "config.yaml"

    with open(config_save_path, "w") as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False)

    print("=" * 70)
    print(f" Unitree G1 PPO Locomotion Training Pipeline: {config.exp_name}")
    print("=" * 70)
    print(f" Output Directory:     {out_dir}")
    print(f" Parallel Environments: {config.num_envs}")
    print(f" Rollout Horizon:       {config.rollout_length} steps ({config.num_envs * config.rollout_length} per iter)")
    print(f" Target Timesteps:      {config.total_timesteps}")
    print(f" History Encoder:       {config.encoder_architecture.upper()} (embedding_dim={config.embedding_dim})")
    print(f" Physics Simulator:     Real MuJoCo CPU (require_physics=True)")
    print("=" * 70)

    # 2. Master PRNG Key
    master_rng = jax.random.PRNGKey(config.seed)
    master_rng, model_rng, policy_rng, trainer_rng = jax.random.split(master_rng, 4)

    # 3. Initialize Training Environment & Physics Adapter
    env_cfg = G1EnvConfig(
        model_id=config.model_id,
        num_envs=config.num_envs,
        history_length=config.history_length,
        terrain_config_path=config.terrain_config_path,
    )
    train_env = UnifiedG1TerrainEnv(env_cfg)
    train_physics = MuJoCoG1PhysicsAdapter(
        num_envs=config.num_envs,
        nominal_pose_mode=config.nominal_pose_mode,
        reward_mode=config.reward_mode,
    )
    train_env_adapter = UnifiedG1EnvAdapter(
        env=train_env,
        physics_adapter=train_physics,
        require_physics=True,
    )

    # 4. Initialize Evaluation Environment (1 isolated environment)
    eval_env_cfg = G1EnvConfig(
        model_id=config.model_id,
        num_envs=1,
        history_length=config.history_length,
        terrain_config_path=config.terrain_config_path,
    )
    eval_env = UnifiedG1TerrainEnv(eval_env_cfg)
    eval_physics = MuJoCoG1PhysicsAdapter(
        num_envs=1,
        nominal_pose_mode=config.nominal_pose_mode,
        reward_mode=config.reward_mode,
    )
    eval_env_adapter = UnifiedG1EnvAdapter(
        env=eval_env,
        physics_adapter=eval_physics,
        require_physics=True,
    )

    # 5. Initialize Preallocated Rollout Buffer
    rollout_cfg = RolloutConfig(
        num_envs=config.num_envs,
        rollout_length=config.rollout_length,
        obs_dim=config.obs_dim,
        action_dim=config.action_dim,
        history_length=config.history_length,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    rollout_buffer = RolloutBuffer(rollout_cfg)

    # 6. Initialize M4 Actor-Critic Model
    init_obs = train_env_adapter.reset()
    enc_config = HistoryEncoderConfig(embedding_dim=config.embedding_dim)
    model = M4ActorCritic(
        architecture=config.encoder_architecture,
        config=enc_config,
        action_dim=config.action_dim,
        init_std=config.init_std,
        share_feature_extractor=config.share_feature_extractor,
    )
    init_variables = model.init(model_rng, init_obs)
    params = init_variables["params"]

    # 7. Initialize PPO Trainer
    ppo_cfg = PPOConfig(
        learning_rate=config.learning_rate,
        clip_epsilon=config.clip_epsilon,
        value_coef=config.value_coef,
        entropy_coef=config.entropy_coef,
        update_epochs=config.update_epochs,
        num_minibatches=config.num_minibatches,
        max_grad_norm=config.max_grad_norm,
        normalize_advantages=config.normalize_advantages,
        target_kl=config.target_kl,
    )
    trainer = PPOTrainer(
        model=model,
        params=params,
        config=ppo_cfg,
        rng=trainer_rng,
    )

    # 8. Initialize Policy Adapter & Rollout Collector
    policy_adapter = M4PolicyAdapter(
        model=model,
        variables={"params": trainer.params},
        rng=policy_rng,
        jit_compile=True,
    )
    collector = RolloutCollector(
        env=train_env_adapter,
        policy=policy_adapter,
        buffer=rollout_buffer,
    )

    # 9. Handle Resume if requested
    start_iteration = 0
    total_env_steps = 0

    if resume_checkpoint is not None:
        print(f"\n[+] Resuming training state from checkpoint: {resume_checkpoint}")
        ckpt_state = load_checkpoint(resume_checkpoint)
        trainer.params = ckpt_state["params"]
        trainer.opt_state = ckpt_state["opt_state"]
        trainer.sync_to_policy(policy_adapter)
        start_iteration = ckpt_state["iteration"]
        total_env_steps = ckpt_state["total_steps"]
        if "rng" in ckpt_state:
            trainer.rng = ckpt_state["rng"]
        print(f"[✓] Restored to iteration {start_iteration}, total env steps = {total_env_steps}")

    # 10. Training Loop
    iteration = start_iteration
    steps_per_iter = config.num_envs * config.rollout_length
    target_iterations = max(1, int(np.ceil(config.total_timesteps / steps_per_iter)))
    training_start_time = time.time()
    metrics_history: List[Dict[str, Any]] = []

    try:
        while total_env_steps < config.total_timesteps:
            iteration_start = time.time()
            iteration += 1

            # A. Collect Trajectories using current policy
            rollout_buffer.reset()
            batch = collector.collect()
            steps_collected = config.num_envs * config.rollout_length
            total_env_steps += steps_collected

            mean_reward = float(np.mean(batch.rewards))
            sum_rewards = float(np.sum(batch.rewards))
            fall_count = int(np.sum(batch.dones))

            # B. PPO Optimization Update
            ppo_metrics = trainer.train_step(batch)

            # C. Synchronize Updated Weights to Policy Adapter
            trainer.sync_to_policy(policy_adapter)

            # D. Collect Timing and Metrics
            iter_duration = time.time() - iteration_start
            fps = steps_collected / max(1e-6, iter_duration)

            # Rollout target saturation
            if train_physics is not None:
                flat_acts = np.array(batch.flatten().actions)
                raw_t = train_physics.q_default_23 + train_physics.action_scale * flat_acts
                clamped_t = np.clip(raw_t, train_physics.joint_limits_23[:, 0], train_physics.joint_limits_23[:, 1])
                train_sat_mask = (raw_t != clamped_t)
                train_knee_sat = float(np.mean(train_sat_mask[:, [3, 9]]))
                train_overall_sat = float(np.mean(train_sat_mask))
            else:
                train_knee_sat = 0.0
                train_overall_sat = 0.0

            curr_log_std = np.array(trainer.params["actor_head"]["log_std"])
            curr_policy_std = np.exp(curr_log_std)

            log_entry = {
                "iteration": iteration,
                "target_iterations": target_iterations,
                "steps_collected": steps_collected,
                "total_steps": total_env_steps,
                "target_steps": config.total_timesteps,
                "time_elapsed": round(time.time() - training_start_time, 2),
                "fps": round(fps, 1),
                "mean_step_reward": round(mean_reward, 4),
                "fall_count": fall_count,
                "train_knee_saturation": round(train_knee_sat, 6),
                "train_overall_saturation": round(train_overall_sat, 6),
                "gradient_norm_pre_clip": round(float(ppo_metrics.gradient_norm), 6),
                "gradient_norm_post_clip": round(float(min(ppo_metrics.gradient_norm, config.max_grad_norm)), 6),
                "policy_std_mean": round(float(np.mean(curr_policy_std)), 6),
                "policy_std_min": round(float(np.min(curr_policy_std)), 6),
                "policy_std_max": round(float(np.max(curr_policy_std)), 6),
                **{k: (round(v, 6) if isinstance(v, (float, int)) else v) for k, v in ppo_metrics.to_dict().items()},
            }

            # E. Periodic Deterministic Evaluation
            if iteration % config.eval_interval == 0 or total_env_steps >= config.total_timesteps:
                eval_stats = evaluate_policy(
                    model=model,
                    variables={"params": trainer.params},
                    eval_env=eval_env_adapter,
                    num_episodes=config.eval_episodes,
                    max_steps_per_episode=config.eval_max_steps,
                )
                log_entry.update({k: (round(v, 4) if isinstance(v, (float, int)) else v) for k, v in eval_stats.items()})

            # F. Periodic Checkpoint
            if iteration % config.checkpoint_interval == 0 or total_env_steps >= config.total_timesteps:
                ckpt_path = ckpt_dir / f"checkpoint_iter_{iteration:05d}.pkl"
                save_checkpoint(
                    checkpoint_path=ckpt_path,
                    params=trainer.params,
                    opt_state=trainer.opt_state,
                    iteration=iteration,
                    total_steps=total_env_steps,
                    config=config,
                    rng=trainer.rng,
                )
                log_entry["saved_checkpoint"] = str(ckpt_path)

            metrics_history.append(log_entry)

            # Append to machine-readable JSONL
            with open(metrics_log_path, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            # Console log output with clear progress and documented target overshoot
            overshoot = max(0, total_env_steps - config.total_timesteps)
            overshoot_str = f" (+{overshoot} over target)" if overshoot > 0 else ""
            print(
                f"Iter {iteration:04d}/{target_iterations} | "
                f"Steps {total_env_steps:06d}/{config.total_timesteps}{overshoot_str} | "
                f"Reward: {mean_reward:.3f} | Falls: {fall_count:02d} | "
                f"Loss: {ppo_metrics.total_loss:.4f} | "
                f"GradNorm: {ppo_metrics.gradient_norm:.3f} | "
                f"KL: {ppo_metrics.approximate_kl:.4f} | "
                f"FPS: {fps:.1f}"
            )

    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user. Saving emergency checkpoint...")
        emerg_ckpt = ckpt_dir / f"checkpoint_emergency_iter_{iteration}.pkl"
        save_checkpoint(
            checkpoint_path=emerg_ckpt,
            params=trainer.params,
            opt_state=trainer.opt_state,
            iteration=iteration,
            total_steps=total_env_steps,
            config=config,
            rng=trainer.rng,
        )
        print(f"[✓] Emergency checkpoint saved to: {emerg_ckpt}")

    # Final Checkpoint
    final_ckpt = ckpt_dir / "checkpoint_final.pkl"
    save_checkpoint(
        checkpoint_path=final_ckpt,
        params=trainer.params,
        opt_state=trainer.opt_state,
        iteration=iteration,
        total_steps=total_env_steps,
        config=config,
        rng=trainer.rng,
    )
    print(f"\n[✓] Training complete. Final checkpoint saved to: {final_ckpt}")

    return {
        "final_checkpoint": str(final_ckpt),
        "total_steps": total_env_steps,
        "iterations": iteration,
        "metrics_log_path": str(metrics_log_path),
        "metrics_history": metrics_history,
    }


# ---------------------------------------------------------------------------
# 5. Command-Line Interface (CLI)
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Unitree G1 PPO Locomotion Training Pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_ppo_g1.yaml",
        help="Path to training YAML configuration file.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Override total environment steps to train.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override master random seed.",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        choices=["mlp", "temporal_cnn", "gru"],
        default=None,
        help="Override history encoder architecture.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override number of parallel simulation environments.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory.",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Override experiment name.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint .pkl file to resume training from.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Load configuration
    cfg_path = Path(args.config)
    if cfg_path.exists():
        config = TrainConfig.from_yaml(cfg_path)
    else:
        print(f"[!] Warning: Config file {cfg_path} not found. Using default TrainConfig.")
        config = TrainConfig()

    # Apply CLI overrides
    if args.total_timesteps is not None:
        config.total_timesteps = args.total_timesteps
    if args.seed is not None:
        config.seed = args.seed
    if args.encoder is not None:
        config.encoder_architecture = args.encoder
    if args.num_envs is not None:
        config.num_envs = args.num_envs
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.exp_name is not None:
        config.exp_name = args.exp_name

    train(config=config, resume_checkpoint=args.resume)


if __name__ == "__main__":
    main()
