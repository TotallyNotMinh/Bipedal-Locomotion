
import argparse
import os
import sys
import torch

# Multi-GPU / DDP device assignment
local_rank = int(os.environ.get("LOCAL_RANK", 0))
device = f"cuda:{local_rank}"
torch.cuda.set_device(local_rank)

from isaaclab.app import AppLauncher
# Direct headless AppLauncher
app = AppLauncher(headless=True).app

# CLI argument parser with parse_known_args for robustness
parser = argparse.ArgumentParser(description="Train Unitree G1 Locomotion Policy")
parser.add_argument("--num_envs", type=int, default=2048, help="Number of parallel environments per GPU")
parser.add_argument("--max_iterations", type=int, default=1500, help="Max PPO iterations")
parser.add_argument("--save_dir", type=str, default="/kaggle/working/logs/g1_locomotion", help="Log output directory")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint to resume training from")
parser.add_argument("--headless", action="store_true", default=True, help="Run headless")
args, _ = parser.parse_known_args()

# ==============================================================================
# EDITABLE REWARD WEIGHTS & PARAMETERS
# Tune any metric below to shape the G1 humanoid's walking & balance behavior
# ==============================================================================
REWARD_WEIGHTS = {
    # --- Task Velocity Tracking ---
    "track_lin_vel_xy_exp": 1.0,      # Forward / lateral speed tracking (higher = prioritize commanded speed)
    "track_ang_vel_z_exp": 1.0,       # Yaw steering tracking (higher = prioritize sharp turns)

    # --- Gait & Foot Clearance (Anti-Drag & Apex Clearance) ---
    "feet_air_time": 1.0,             # Reward for lifting feet and holding in air (promotes alternating dynamic gait)
    "feet_slide": -0.4,               # Heavy penalty on foot sliding: -w_slide * ||v_xy_foot||^2 * I(contact)
    "feet_clearance": -1.5,           # Penalty on clearance deficit below target swing apex (10-12 cm)
    "joint_symmetry": -0.2,           # Penalize bilateral asymmetry between left & right leg posture/trajectories

    # --- Posture & Balance Regularization ---
    "flat_orientation_l2": -1.0,      # Torso pitch and roll deviation penalty
    "ang_vel_xy_l2": -0.05,           # Torso wobbling / rocking angular velocity penalty
    "lin_vel_z_l2": -0.2,             # Bouncing vertical velocity penalty
    "termination_penalty": -200.0,    # Fall penalty applied upon base collision

    # --- Actuator Smoothness & Protection ---
    "action_rate_l2": -0.005,         # Penalty on joint action jitter (increase negative for smoother motors)
    "dof_torques_l2": -2e-06,         # Joint torque / energy penalty
    "dof_acc_l2": -1e-07,             # Joint acceleration penalty
    "dof_pos_limits": -1.0,           # Joint angle limit violations

    # --- Upper Body Posture Deviations ---
    "joint_deviation_hip": -0.1,      # Hip abduction / yaw deviation from default stance
    "joint_deviation_arms": -0.1,     # Arm flailing penalty (keeps arms near resting position)
    "joint_deviation_fingers": -0.05, # Hand / finger joint deviation
    "joint_deviation_torso": -0.1,    # Torso twist deviation
}

# Optional parameter overrides for specific reward functions
REWARD_PARAMS = {
    "feet_air_time": {"threshold": 0.3},       # Minimum airborne time (0.3s) before granting step landing reward
    "feet_clearance": {"target_height": 0.11}, # Desired apex swing clearance (11 cm) to prevent dragging
}

import gymnasium as gym
import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg, load_cfg_from_registry
from rsl_rl.runners import OnPolicyRunner

# Import Isaac Lab's RSL-RL VecEnv wrapper
try:
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
except ImportError:
    try:
        from isaaclab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper
    except ImportError:
        class RslRlVecEnvWrapper(gym.Wrapper):
            def get_observations(self):
                obs, _ = self.env.reset()
                return obs["policy"] if isinstance(obs, dict) else obs

def resolve_task():
    registered = list(gym.registry.keys())

    # 1. Search for Unitree G1 velocity locomotion tasks directly from registered keys
    g1_tasks = [k for k in registered if "g1" in k.lower() and ("velocity" in k.lower() or "flat" in k.lower())]
    if g1_tasks:
        flat = [k for k in g1_tasks if "flat" in k.lower()]
        return flat[0] if flat else g1_tasks[0]

    # 2. General G1 match if any
    any_g1 = [k for k in registered if "g1" in k.lower() and not any(v in k for v in ("RGB", "Depth", "Camera"))]
    if any_g1:
        return any_g1[0]

    # 3. Fallback to registered humanoid task
    humanoid_tasks = [k for k in registered if "humanoid" in k.lower() and not any(v in k for v in ("RGB", "Depth", "Camera"))]
    if humanoid_tasks:
        exact = [k for k in humanoid_tasks if k in ("Isaac-Humanoid", "Isaac-Humanoid-v0")]
        return exact[0] if exact else humanoid_tasks[0]

    return "Isaac-Humanoid"

def train():
    task_name = resolve_task()
    print(f"[RANK {local_rank}] Initializing task '{task_name}' on {device} with {args.num_envs} environments...")

    cfg = parse_env_cfg(task_name, device=device, num_envs=args.num_envs)

    # Dynamically inject Foot Clearance and Joint Symmetry terms if not pre-configured
    try:
        from isaaclab.managers import RewardTermCfg, SceneEntityCfg

        def custom_feet_clearance_penalty(env, target_height: float = 0.11, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=".*ankle_roll_link")):
            robot = env.scene[asset_cfg.name]
            foot_z = robot.data.body_pos_w[:, asset_cfg.body_ids, 2]
            deficit = torch.clamp(target_height - foot_z, min=0.0)
            return -torch.sum(torch.square(deficit), dim=-1)

        def custom_joint_symmetry_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
            robot = env.scene[asset_cfg.name]
            dof_pos = robot.data.joint_pos
            half_dof = dof_pos.shape[-1] // 2
            diff = dof_pos[:, :half_dof] - dof_pos[:, half_dof:2*half_dof]
            return -torch.mean(torch.square(diff), dim=-1)

        if hasattr(cfg, "rewards"):
            if not hasattr(cfg.rewards, "feet_clearance") and not hasattr(cfg.rewards, "foot_clearance"):
                cfg.rewards.feet_clearance = RewardTermCfg(
                    func=custom_feet_clearance_penalty,
                    weight=REWARD_WEIGHTS.get("feet_clearance", -1.5),
                    params={"target_height": 0.11, "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll_link")}
                )
            if not hasattr(cfg.rewards, "joint_symmetry"):
                cfg.rewards.joint_symmetry = RewardTermCfg(
                    func=custom_joint_symmetry_penalty,
                    weight=REWARD_WEIGHTS.get("joint_symmetry", -0.2),
                    params={"asset_cfg": SceneEntityCfg("robot")}
                )
    except Exception as e:
        pass

    # Apply custom reward weights and parameters
    if hasattr(cfg, "rewards"):
        for term_name, weight in REWARD_WEIGHTS.items():
            if hasattr(cfg.rewards, term_name):
                term_cfg = getattr(cfg.rewards, term_name)
                term_cfg.weight = weight
                if term_name in REWARD_PARAMS and hasattr(term_cfg, "params"):
                    term_cfg.params.update(REWARD_PARAMS[term_name])
                if local_rank == 0:
                    print(f"  [REWARD] {term_name:25s} -> weight={weight:.6f}")

    env = gym.make(task_name, cfg=cfg)
    env = RslRlVecEnvWrapper(env)

    if local_rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)

    # Try loading Isaac Lab's pre-configured official agent config for this task
    agent_cfg = None
    try:
        agent_cfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    except Exception:
        pass

    # Ensure rsl-rl 2.x schema compatibility
    if agent_cfg is None:
        agent_cfg = {
            'seed': 42 + local_rank,
            'runner': {
                'policy_class_name': 'ActorCritic',
                'algorithm_class_name': 'PPO',
                'class_name': 'OnPolicyRunner',
                'num_steps_per_env': 24,
                'max_iterations': args.max_iterations,
                'save_interval': 100,
                'experiment_name': 'unitree_g1',
                'run_name': 'kaggle_2xt4'
            },
            'actor': {
                'class_name': 'MLPModel',
                'hidden_dims': [512, 256, 128],
                'activation': 'elu',
                'obs_normalization': False,
                'distribution_cfg': {
                    'class_name': 'GaussianDistribution',
                    'init_std': 1.0
                }
            },
            'critic': {
                'class_name': 'MLPModel',
                'hidden_dims': [512, 256, 128],
                'activation': 'elu',
                'obs_normalization': False
            },
            'algorithm': {
                'class_name': 'PPO',
                'value_loss_coef': 1.0,
                'use_clipped_value_loss': True,
                'clip_param': 0.2,
                'entropy_coef': 0.005,
                'num_learning_epochs': 5,
                'num_mini_batches': 4,
                'learning_rate': 1.0e-3,
                'schedule': 'adaptive',
                'gamma': 0.99,
                'lam': 0.95,
                'desired_kl': 0.01,
                'max_grad_norm': 1.0,
                'symmetry_cfg': {
                    'use_data_augmentation': True,
                    'use_mirror_loss': True,
                    'mirror_loss_coeff': 1.0
                }
            }
        }
    else:
        # Convert dataclass to dict if needed
        if hasattr(agent_cfg, "to_dict"):
            agent_cfg = agent_cfg.to_dict()
        elif not isinstance(agent_cfg, dict):
            import dataclasses
            agent_cfg = dataclasses.asdict(agent_cfg)

        agent_cfg.setdefault("seed", 42 + local_rank)
        agent_cfg.setdefault("algorithm", {})
        agent_cfg["algorithm"].setdefault("class_name", "PPO")
        agent_cfg["algorithm"].setdefault("symmetry_cfg", {
            "use_data_augmentation": True,
            "use_mirror_loss": True,
            "mirror_loss_coeff": 1.0
        })
        agent_cfg.setdefault("runner", {})
        agent_cfg["runner"]["max_iterations"] = args.max_iterations

    # Ensure runner keys required by rsl-rl
    agent_cfg.setdefault("num_steps_per_env", agent_cfg.get("runner", {}).get("num_steps_per_env", 24))
    agent_cfg.setdefault("save_interval", agent_cfg.get("runner", {}).get("save_interval", 100))

    # Sanitize actor and critic dictionaries for MLPModel.__init__
    valid_mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg"}
    for model_key in ("actor", "critic"):
        if model_key in agent_cfg and isinstance(agent_cfg[model_key], dict):
            if model_key == "actor" and "distribution_cfg" not in agent_cfg[model_key]:
                init_std = agent_cfg[model_key].get("init_noise_std", 1.0)
                agent_cfg[model_key]["distribution_cfg"] = {
                    "class_name": "GaussianDistribution",
                    "init_std": init_std
                }
            for k in list(agent_cfg[model_key].keys()):
                if k not in valid_mlp_keys:
                    agent_cfg[model_key].pop(k, None)

    print(f"[RANK {local_rank}] Starting OnPolicyRunner (PPO)...")
    runner = OnPolicyRunner(env, agent_cfg, log_dir=args.save_dir, device=device)

    if args.checkpoint:
        if os.path.exists(args.checkpoint):
            print(f"[RANK {local_rank}] Resuming from checkpoint: {args.checkpoint}")
            runner.load(args.checkpoint)
        else:
            print(f"[RANK {local_rank}] [ERROR] Checkpoint not found: {args.checkpoint}")

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    # Save checkpoint from primary rank
    if local_rank == 0:
        final_model_path = os.path.join(args.save_dir, "model_final.pt")
        runner.save(final_model_path)
        print(f"[CHECKPOINT] Saved primary model to {final_model_path}")

    env.close()
    print(f"[RANK {local_rank}] CHILD_DONE", flush=True)
    app.close()

if __name__ == '__main__':
    train()
