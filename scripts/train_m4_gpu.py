"""Standalone GPU/MJX Training and Smoke Test Script for Experiment D.

Supports:
- Execution on Kaggle NVIDIA T4 GPU and local CPU/GPU.
- Verification of JAX acceleration and writing device_info.json.
- Warm-starting from Experiment C reference checkpoint.
- Periodic deterministic evaluation and checkpointing.
- Detection of the >= 5.0s continuous forward locomotion criterion.
"""

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig
from src.models import HistoryEncoderConfig, M4ActorCritic
from src.training.m4_mjx_ppo import (
    MJXPPOTrainer,
    MJXTrainConfig,
    evaluate_mjx_levels,
    evaluate_mjx_policy,
)


def log_device_info(output_dir: Path) -> Dict[str, Any]:
    """Inspects and logs active JAX acceleration devices."""
    devices = jax.devices()
    default_backend = jax.default_backend()
    info = {
        "jax_version": str(jax.__version__),
        "default_backend": default_backend,
        "num_devices": len(devices),
        "devices": [
            {
                "id": d.id,
                "platform": d.platform,
                "device_kind": d.device_kind,
            }
            for d in devices
        ],
        "is_gpu": any(d.platform == "gpu" for d in devices),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "device_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print("==================================================================")
    print(f"[+] JAX Devices Detected ({len(devices)}):")
    for d in devices:
        print(f"    - ID {d.id}: {d.device_kind} (platform: {d.platform})")
    print(f"[+] Backend: {default_backend}")
    print(f"[+] Device info saved to: {output_dir / 'device_info.json'}")
    print("==================================================================")
    return info


def load_config(config_path: Path) -> Dict[str, Any]:
    """Loads YAML experiment configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_trainer_config(
    raw_cfg: Dict[str, Any],
    smoke_test: bool = False,
    total_timesteps_override: Optional[int] = None,
) -> MJXTrainConfig:
    """Builds MJXTrainConfig from YAML. Every key of the training/model/ppo/environment
    sections that matches an MJXTrainConfig field is applied (previously several keys were
    silently ignored)."""
    fields = {f.name for f in dataclasses.fields(MJXTrainConfig)}
    cfg = MJXTrainConfig(
        exp_name="experiment_d_gpu",
        command_vx_min=0.20,
        command_vx_max=0.30,
        torso_roll_weight=0.05,
        foot_clearance_weight=0.15,
        target_foot_clearance=0.05,
    )
    for section in ("environment", "model", "ppo", "training"):
        for k, v in (raw_cfg.get(section) or {}).items():
            if k in fields:
                setattr(cfg, k, v)
    # YAML may give scientific-notation floats as strings
    for k in ("learning_rate", "min_learning_rate", "max_learning_rate"):
        setattr(cfg, k, float(getattr(cfg, k)))

    if smoke_test:
        cfg.num_envs = 4
        cfg.rollout_length = 16
        cfg.total_timesteps = 4 * 16 * 2   # 128 transitions (2 iterations)
        cfg.checkpoint_interval = 1
        cfg.eval_interval = 1
        cfg.eval_episodes = 2
        cfg.eval_max_steps = 30
    elif total_timesteps_override is not None:
        cfg.total_timesteps = total_timesteps_override

    return cfg


def build_env_config(raw_cfg: Dict[str, Any], train_cfg: MJXTrainConfig) -> M4MJXConfig:
    """Builds the environment config from ALL keys of the YAML environment section that
    match M4MJXConfig fields (previously alive_bonus / torso_pitch_* etc. were ignored)."""
    env_fields = {f.name for f in dataclasses.fields(M4MJXConfig)}
    kwargs: Dict[str, Any] = {
        # keys historically taken from the trainer config
        "command_vx_min": train_cfg.command_vx_min,
        "command_vx_max": train_cfg.command_vx_max,
        "foot_clearance_weight": train_cfg.foot_clearance_weight,
        "target_foot_clearance": train_cfg.target_foot_clearance,
        "torso_roll_weight": train_cfg.torso_roll_weight,
        "torso_lat_weight": 0.10,
        "pelvis_height_weight": 0.20,
        "obs_dim": train_cfg.obs_dim,
        "history_length": train_cfg.history_length,
        "action_dim": train_cfg.action_dim,
    }
    for k, v in (raw_cfg.get("environment") or {}).items():
        if k in env_fields:
            kwargs[k] = v
    unknown = sorted(set((raw_cfg.get("environment") or {}).keys()) - env_fields)
    if unknown:
        print(f"[!] Ignoring unknown environment keys: {unknown}")
    return M4MJXConfig(**kwargs)


def env_config_to_dict(env_cfg: M4MJXConfig) -> Dict[str, Any]:
    return {f.name: getattr(env_cfg, f.name) for f in dataclasses.fields(env_cfg)}


def save_checkpoint(
    path: Path,
    params: Dict[str, Any],
    config: MJXTrainConfig,
    iteration: int,
    total_steps: int,
    metrics: Optional[Dict[str, Any]] = None,
    env_config: Optional[Dict[str, Any]] = None,
):
    """Saves serialized model weights and metadata (including the full env config)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_data = {
        "params": jax.device_get(params),
        "config": config.to_dict(),
        "env_config": env_config or {},
        "iteration": iteration,
        "total_steps": total_steps,
        "metrics": metrics or {},
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(path, "wb") as f:
        pickle.dump(ckpt_data, f)
    print(f"[✓] Checkpoint saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Train M4 Unitree G1 Locomotion on GPU via MJX")
    parser.add_argument("--config", type=str, default="configs/experiment_d_gpu.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick 2-iteration smoke test")
    parser.add_argument("--warm-start", type=str, default="results/experiments/experiment_c_16k/checkpoints/checkpoint_final.pkl")
    parser.add_argument("--no-warm-start", action="store_true", help="Do not initialize from reference checkpoint")
    parser.add_argument("--require-warm-start", action="store_true",
                        help="Abort if the warm-start checkpoint is missing or cannot be loaded")
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="Stop gracefully (and save) after this many minutes of training")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--require-gpu", action="store_true",
                        help="Abort immediately if JAX does not see a GPU (protects GPU quota)")
    args = parser.parse_args()

    cfg_file = Path(args.config)
    raw_cfg = load_config(cfg_file) if cfg_file.exists() else {}
    train_cfg = build_trainer_config(raw_cfg, smoke_test=args.smoke_test, total_timesteps_override=args.total_timesteps)

    if args.output_dir:
        train_cfg.output_dir = args.output_dir
    if args.max_minutes is not None:
        train_cfg.max_wall_clock_minutes = args.max_minutes
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.exp_name:
        train_cfg.exp_name = args.exp_name

    run_dir = Path(train_cfg.output_dir) / train_cfg.exp_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 64)
    print(f" Experiment: {train_cfg.exp_name}")
    print(f" Output Dir: {run_dir}")
    print(f" Mode: {'SMOKE TEST' if args.smoke_test else 'FULL TRAINING'}")
    print("=" * 64)

    # 1. Device Inspection
    dev_info = log_device_info(run_dir)
    if args.require_gpu and not dev_info["is_gpu"]:
        print("[✗] --require-gpu set but JAX backend is not GPU. Aborting.")
        sys.exit(2)

    # 2. Instantiate MJX Environment (all YAML environment keys are honoured)
    env_cfg = build_env_config(raw_cfg, train_cfg)
    env = M4G1MJXEnv(config=env_cfg)
    env_cfg_dict = env_config_to_dict(env.config)
    if env.config.obs_dim != train_cfg.obs_dim:
        train_cfg.obs_dim = env.config.obs_dim
    with open(run_dir / "env_config.json", "w") as f:
        json.dump(env_cfg_dict, f, indent=2)
    with open(run_dir / "train_config.json", "w") as f:
        json.dump(train_cfg.to_dict(), f, indent=2)
    print(f"[✓] Initialized M4G1MJXEnv (obs_dim={env.config.obs_dim}, gait_clock={env.config.use_gait_clock}, "
          f"exp_e_reward={env.config.use_experiment_e_reward}, kin_ref={env.config.use_kinematic_reference}, "
          f"obs_scaling={env.config.obs_scaling}, anti_idle={env.config.enable_anti_idle_termination}).")
    print(f"[✓] PPO: envs={train_cfg.num_envs} horizon={train_cfg.rollout_length} lr={train_cfg.learning_rate} "
          f"desired_kl={train_cfg.desired_kl} reward_scale={train_cfg.reward_scale} "
          f"clip_value={train_cfg.clip_value_loss} shared_encoder={train_cfg.share_feature_extractor} "
          f"init_std={train_cfg.init_std} max_ep_steps={train_cfg.max_episode_steps}")

    # 3. Instantiate M4 Actor-Critic Model
    enc_config = HistoryEncoderConfig(embedding_dim=train_cfg.embedding_dim)
    model = M4ActorCritic(
        architecture=train_cfg.encoder_architecture,
        config=enc_config,
        action_dim=train_cfg.action_dim,
        init_std=train_cfg.init_std,
        share_feature_extractor=train_cfg.share_feature_extractor,
    )

    # Initialize weights
    rng = jax.random.PRNGKey(train_cfg.seed)
    rng, init_rng = jax.random.split(rng)
    dummy_obs = jnp.zeros((1, train_cfg.obs_dim), dtype=jnp.float32)
    dummy_obs_hist = jnp.zeros((1, train_cfg.history_length, train_cfg.obs_dim), dtype=jnp.float32)
    dummy_act_hist = jnp.zeros((1, train_cfg.history_length, train_cfg.action_dim), dtype=jnp.float32)
    dummy_input = (dummy_obs, (dummy_obs_hist, dummy_act_hist))
    variables = model.init(init_rng, dummy_input)
    params = variables["params"]

    # 4. Warm-start from reference checkpoint if available
    warm_start_path = Path(args.warm_start)
    if args.require_warm_start and not warm_start_path.exists():
        raise SystemExit(f"[✗] Warm start required but {warm_start_path} does not exist")
    if not args.no_warm_start and warm_start_path.exists():
        print(f"[+] Checking reference checkpoint from {warm_start_path}...")
        try:
            with open(warm_start_path, "rb") as f:
                ref_ckpt = pickle.load(f)
            ref_params = ref_ckpt["params"]
            ref_obs = int((ref_ckpt.get("config") or {}).get("obs_dim", train_cfg.obs_dim))
            if ref_obs != train_cfg.obs_dim:
                # Experiment J: observation grew (height scan appended) -> copy old weights, zero new rows.
                from src.training.warm_start import expand_params_for_obs, scan_obs_index
                old_env, old_index = ref_ckpt.get("env_config") or {}, None
                if old_env.get("height_scan"):      # Experiment K: the old scan grid is a subset of the new one
                    old_index = scan_obs_index(env.proprio_dim, old_env["height_scan_xs"], old_env["height_scan_ys"],
                                               env.config.height_scan_xs, env.config.height_scan_ys)
                params = expand_params_for_obs(ref_params, params, ref_obs, train_cfg.obs_dim,
                                               train_cfg.history_length, train_cfg.action_dim,
                                               train_cfg.embedding_dim, old_index=old_index)
            else:
                def check_shape(a, b):
                    if a.shape != b.shape:
                        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
                jax.tree_util.tree_map(check_shape, params, ref_params)
                params = ref_params
            print(f"[✓] Warm-start successful: weights initialized from {warm_start_path}.")
        except Exception as e:
            if args.require_warm_start:
                raise SystemExit(f"[✗] Warm start required but failed: {e}")
            print(f"[!] Warm-start checkpoint incompatible ({e}). Training with fresh initialization.")
    else:
        print("[!] Initializing policy parameters from scratch.")

    # 5. Initialize PPO Trainer
    trainer = MJXPPOTrainer(
        config=train_cfg,
        env=env,
        model=model,
        init_params=params,
    )

    # 6. Initialize Vectorized Environment States
    rng, reset_rng = jax.random.split(rng)
    reset_keys = jax.random.split(reset_rng, train_cfg.num_envs)
    if env.is_terrain:
        rng, lvl_rng = jax.random.split(rng)
        init_levels = jax.random.randint(lvl_rng, (train_cfg.num_envs,), 0, train_cfg.terrain_init_level_max + 1)
        # Multi-category grid: env i keeps category i % C for the whole run (equal share per terrain).
        init_levels = init_levels + (jnp.arange(train_cfg.num_envs) % env.n_terrain_cats) * env.config.terrain_levels
        curr_state = jax.jit(jax.vmap(lambda k, l: env.reset(k, level=l)))(reset_keys, init_levels)
        print(f"[✓] Terrain {env.terrain_cats}: {env.config.terrain_levels} levels each "
              f"(d = {', '.join(f'{d:.2f}' for d in env.terrain_level_d)}), grid {env.terrain_shape}, "
              f"initial levels 0..{train_cfg.terrain_init_level_max}")
    else:
        curr_state = trainer.vmap_reset(reset_keys)
    print(f"[✓] Vectorized simulation initialized for {train_cfg.num_envs} environments.")

    # Experiment K: evaluate on terrain the policy never trains on, without domain randomization.
    eval_env = env
    if env.is_terrain and train_cfg.eval_terrain_seed is not None:
        eval_env = M4G1MJXEnv(config=env.config.replace(
            terrain_seeds=(), terrain_seed=int(train_cfg.eval_terrain_seed), domain_rand=False))
        print(f"[✓] Eval env: unseen terrain seed {train_cfg.eval_terrain_seed}, nominal physics, "
              f"{eval_env.n_terrain_rows} rows")

    # 7. Training Loop
    transitions_per_iter = train_cfg.num_envs * train_cfg.rollout_length
    total_iterations = max(1, train_cfg.total_timesteps // transitions_per_iter)
    print(f"\n[+] Total Budget: {train_cfg.total_timesteps:,} transitions ({total_iterations} iterations of {transitions_per_iter:,})")
    if train_cfg.max_wall_clock_minutes and train_cfg.max_wall_clock_minutes > 0:
        print(f"[+] Wall-clock budget: {train_cfg.max_wall_clock_minutes:.1f} min (training stops gracefully)")

    metrics_log_path = run_dir / "metrics.jsonl"
    best_score = -1e9
    best_eval_duration = -1.0
    best_eval: Optional[Dict[str, Any]] = None
    best_ckpt_path = ckpt_dir / "checkpoint_best.pkl"
    t_start = time.perf_counter()
    np_rng = np.random.default_rng(train_cfg.seed)
    stop_reason = "budget_reached"
    it = 0

    def _ckpt(path, eval_metrics=None):
        save_checkpoint(path, trainer.params, train_cfg, iteration=it,
                        total_steps=it * transitions_per_iter, metrics=eval_metrics,
                        env_config=env_cfg_dict)

    for it in range(1, total_iterations + 1):
        t_it_start = time.perf_counter()

        # Collect rollouts (jitted) + PPO update (jitted)
        curr_state, batch, rng = trainer.collect_rollout(curr_state, trainer.params, rng)
        rollout_summary = {k: float(v) for k, v in jax.device_get(trainer.last_rollout_summary).items()}
        train_metrics = trainer.train_step(batch, jax.random.PRNGKey(int(np_rng.integers(0, 2**31 - 1))))
        it_time = time.perf_counter() - t_it_start
        total_steps = it * transitions_per_iter
        fps = transitions_per_iter / it_time
        elapsed_min = (time.perf_counter() - t_start) / 60.0
        out_of_time = (
            train_cfg.max_wall_clock_minutes
            and train_cfg.max_wall_clock_minutes > 0
            and elapsed_min >= train_cfg.max_wall_clock_minutes
        )

        # Periodic Evaluation
        eval_metrics = None
        if it % train_cfg.eval_interval == 0 or it == total_iterations or out_of_time:
            eval_levels = list(train_cfg.eval_levels or [0]) if env.is_terrain else [0]
            if eval_env is not env:
                per_level = evaluate_mjx_levels(eval_env, model, trainer.params, eval_levels,
                                                train_cfg.eval_episodes, train_cfg.eval_max_steps, seed=777)
            else:
              per_level = [
                evaluate_mjx_policy(
                    env=env,
                    model=model,
                    params=trainer.params,
                    num_episodes=train_cfg.eval_episodes,
                    max_steps=train_cfg.eval_max_steps,
                    seed=train_cfg.seed + 100 * it,
                    level=lv,
                )
                for lv in eval_levels
            ]
            eval_metrics = dict(per_level[-1])          # print/headline: hardest evaluated level
            for k in ("mean_fwd_dist_m", "fall_rate", "walking_success_rate", "mean_abs_lateral_drift_m",
                      "mean_abs_final_yaw_deg", "mean_duration_s", "mean_fwd_vel_mps"):
                eval_metrics[k] = float(np.mean([e[k] for e in per_level]))
            eval_metrics["fall_count"] = int(sum(e["fall_count"] for e in per_level))
            eval_metrics["per_level"] = [{k: v for k, v in e.items() if k != "episodes"} for e in per_level]
            if len(per_level) > 1:
                print("            levels: " + " | ".join(
                    f"{e.get('terrain', e['level'])}: {e['mean_fwd_dist_m']:.2f} m, falls {e['fall_count']}"
                    for e in per_level))
            print(
                f"[Eval Iter {it:04d}] cmd {eval_metrics['command_vx']:.2f} m/s | "
                f"Dur: {eval_metrics['mean_duration_s']:.2f}s (max {eval_metrics['max_duration_s']:.2f}s) | "
                f"Dist: {eval_metrics['mean_fwd_dist_m']:.2f}/{eval_metrics['target_dist_m']:.2f} m | "
                f"Vel: {eval_metrics['mean_fwd_vel_mps']:.3f} m/s | "
                f"Falls: {eval_metrics['fall_count']}/{train_cfg.eval_episodes} | "
                f"Drift: {eval_metrics['mean_abs_lateral_drift_m']:.2f} m, yaw {eval_metrics['mean_abs_final_yaw_deg']:.1f} deg | "
                f"Walk success: {eval_metrics['walking_success_rate']*100:.0f}%"
            )

            # Best model = farthest mean forward distance (survival-weighted), not mere standing time
            score = eval_metrics["mean_fwd_dist_m"] * (1.0 - 0.5 * eval_metrics["fall_rate"])
            if train_cfg.best_metric == "success":
                score = eval_metrics["walking_success_rate"] + 0.01 * score
            best_eval_duration = max(best_eval_duration, eval_metrics["max_duration_s"])
            if score > best_score:
                best_score = score
                best_eval = eval_metrics
                _ckpt(best_ckpt_path, eval_metrics)

        # Periodic Checkpointing
        if it % train_cfg.checkpoint_interval == 0:
            _ckpt(ckpt_dir / f"checkpoint_{it:04d}.pkl", eval_metrics)
            _ckpt(ckpt_dir / "checkpoint_latest.pkl", eval_metrics)

        # Log Metrics
        log_entry = {
            "iteration": it,
            "total_steps": total_steps,
            "fps": round(fps, 1),
            "wall_clock_s": round(time.perf_counter() - t_start, 2),
            **train_metrics,
            **rollout_summary,
        }
        if eval_metrics:
            log_entry["eval"] = eval_metrics
        with open(metrics_log_path, "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        print(
            f"Iter {it:04d}/{total_iterations:04d} | Steps {total_steps:9,d} | "
            f"R/step {rollout_summary['rollout/reward_per_step']:+.3f} | "
            f"EpLen {rollout_summary['rollout/mean_ep_length']:6.1f} | "
            f"vx {rollout_summary['rollout/mean_vx']:+.3f} | "
            f"style {rollout_summary['rollout/r_style_total']:+.3f} | "
            + (f"lvl {rollout_summary['rollout/terrain_level_mean']:.2f} "
               f"({rollout_summary['rollout/terrain_level_max_frac']*100:.0f}% max) | " if env.is_terrain else "")
            + "".join(f"{k.split('level_')[1][:6]} {v:.1f} " for k, v in rollout_summary.items()
                      if k.startswith("rollout/level_"))
            + f"gate {rollout_summary.get('rollout/progress_gate', 1.0):.2f} | "
            + f"KL {train_metrics['approx_kl']:.4f} clip {train_metrics['clip_fraction']:.3f} | "
            f"std {train_metrics['policy_std']:.3f} lr {train_metrics['learning_rate']:.1e} | "
            f"Vloss {train_metrics['critic_loss']:.3f} | sym {train_metrics.get('symmetry_loss', 0.0):.3f} | "
            f"FPS {fps:7.0f} | {elapsed_min:5.1f} min",
            flush=True,
        )

        if not np.isfinite(train_metrics["total_loss"]):
            stop_reason = "non_finite_loss"
            print("[!] Non-finite loss detected — stopping.")
            break
        if out_of_time:
            stop_reason = "wall_clock_budget"
            print(f"[!] Wall-clock budget of {train_cfg.max_wall_clock_minutes} min reached — stopping gracefully.")
            break

    # Save final checkpoint
    final_ckpt_path = ckpt_dir / "checkpoint_final.pkl"
    _ckpt(final_ckpt_path)

    total_time = time.perf_counter() - t_start
    done_transitions = it * transitions_per_iter
    summary = {
        "status": "COMPLETED",
        "stop_reason": stop_reason,
        "total_iterations": it,
        "total_transitions": done_transitions,
        "total_wall_clock_s": round(total_time, 2),
        "mean_fps": round(done_transitions / total_time, 1),
        "best_score_fwd_dist_m": best_score,
        "best_eval": best_eval,
        "best_duration_s": best_eval_duration,
        "achieved_5s_criterion": best_eval_duration >= 5.0,
        "final_checkpoint": str(final_ckpt_path),
        "best_checkpoint": str(best_ckpt_path),
        "device_info": dev_info,
    }
    with open(run_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 64)
    print(" TRAINING COMPLETE")
    print(f" Stop reason: {stop_reason}")
    print(f" Transitions: {summary['total_transitions']:,}")
    print(f" Wall Clock:  {summary['total_wall_clock_s']} s ({summary['mean_fps']} FPS)")
    if best_eval:
        print(f" Best eval: dist {best_eval['mean_fwd_dist_m']:.2f} m, vel {best_eval['mean_fwd_vel_mps']:.3f} m/s, "
              f"falls {best_eval['fall_count']}, walk success {best_eval['walking_success_rate']*100:.0f}%")
    print(f" Final Checkpoint: {final_ckpt_path}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
