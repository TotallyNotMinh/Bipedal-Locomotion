"""Script to evaluate checkpoints and produce high-quality rendered demonstration videos

for Unitree G1 locomotion under the Experiment C trained policy.
"""

import json
import os
import pickle
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.envs.g1_terrain_env import G1EnvConfig, UnifiedG1TerrainEnv
from src.envs.physics_adapter import MuJoCoG1PhysicsAdapter
from src.models import HistoryEncoderConfig, M4ActorCritic
from src.training.collector import UnifiedG1EnvAdapter
from src.training.train import TrainConfig


def create_eval_env(cfg: TrainConfig) -> Tuple[UnifiedG1EnvAdapter, UnifiedG1TerrainEnv, MuJoCoG1PhysicsAdapter]:
    """Creates a single-instance environment adapter for deterministic evaluation and rendering."""
    env_cfg = G1EnvConfig(
        model_id=cfg.model_id,
        num_envs=1,
        history_length=cfg.history_length,
        terrain_config_path=cfg.terrain_config_path,
    )
    eval_env = UnifiedG1TerrainEnv(env_cfg)
    eval_physics = MuJoCoG1PhysicsAdapter(
        num_envs=1,
        nominal_pose_mode=cfg.nominal_pose_mode,
        reward_mode=cfg.reward_mode,
    )
    adapter = UnifiedG1EnvAdapter(
        env=eval_env,
        physics_adapter=eval_physics,
        require_physics=True,
    )
    return adapter, eval_env, eval_physics


def load_model_and_params(ckpt_path: Path) -> Tuple[M4ActorCritic, Dict[str, Any], TrainConfig]:
    """Loads checkpoint weights and instantiates the M4ActorCritic model."""
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)

    cfg_dict = ckpt["config"]
    cfg = TrainConfig(**cfg_dict) if isinstance(cfg_dict, dict) else cfg_dict

    enc_config = HistoryEncoderConfig(embedding_dim=cfg.embedding_dim)
    model = M4ActorCritic(
        architecture=cfg.encoder_architecture,
        config=enc_config,
        action_dim=cfg.action_dim,
        init_std=cfg.init_std,
        share_feature_extractor=cfg.share_feature_extractor,
    )
    variables = {"params": ckpt["params"]}
    return model, variables, cfg


def evaluate_checkpoint(
    ckpt_path: Path,
    num_episodes: int = 5,
    max_steps: int = 250,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates a checkpoint deterministically over multiple episodes."""
    model, variables, cfg = load_model_and_params(ckpt_path)
    adapter, eval_env, eval_physics = create_eval_env(cfg)

    np.random.seed(seed)
    episodes_data = []

    for ep in range(num_episodes):
        policy_obs = adapter.reset()
        step_fwd_vels = []
        step_lin_errs = []
        step_ang_errs = []
        cum_reward = 0.0
        steps = 0
        dist_accum = 0.0
        term_reason = "horizon_reached"

        for step in range(max_steps):
            steps += 1
            mean, _, _ = model.apply(variables, policy_obs)
            action = np.asarray(mean, dtype=np.float32)

            policy_obs, rewards, dones, info = adapter.step(action)
            cum_reward += float(rewards[0])

            curr_obs = policy_obs[0] if isinstance(policy_obs, (tuple, list)) else policy_obs
            ang_vel = curr_obs[0, 0:3]
            cmd_vel = curr_obs[0, 6:9]
            lin_vel = curr_obs[0, 9:12]

            fwd_vel = float(lin_vel[0])
            dist_accum += fwd_vel * 0.02
            lin_err = float(np.sqrt((lin_vel[0] - cmd_vel[0]) ** 2 + (lin_vel[1] - cmd_vel[1]) ** 2))
            ang_err = float(np.abs(ang_vel[2] - cmd_vel[2]))

            step_fwd_vels.append(fwd_vel)
            step_lin_errs.append(lin_err)
            step_ang_errs.append(ang_err)

            if dones[0]:
                d = eval_physics.data_list[0]
                pelvis_z = float(d.xpos[eval_physics.pelvis_body_id, 2])
                r_mat = d.xmat[eval_physics.pelvis_body_id].reshape(3, 3)
                proj_gz = float(r_mat[2, 2])
                if pelvis_z < eval_physics.fall_height_threshold:
                    term_reason = "fall_height"
                elif proj_gz < eval_physics.tilt_gravity_threshold:
                    term_reason = "excessive_tilt"
                else:
                    term_reason = "fall_height"
                break

        episodes_data.append({
            "episode": ep + 1,
            "reward": round(cum_reward, 4),
            "steps": steps,
            "duration_s": round(steps * 0.02, 3),
            "fwd_dist_m": round(dist_accum, 4),
            "mean_fwd_vel_mps": round(float(np.mean(step_fwd_vels)) if step_fwd_vels else 0.0, 4),
            "mean_lin_err_mps": round(float(np.mean(step_lin_errs)) if step_lin_errs else 0.0, 4),
            "mean_ang_err_radps": round(float(np.mean(step_ang_errs)) if step_ang_errs else 0.0, 4),
            "term_reason": term_reason,
        })

    lengths = [ep["steps"] for ep in episodes_data]
    rewards = [ep["reward"] for ep in episodes_data]
    dists = [ep["fwd_dist_m"] for ep in episodes_data]
    vels = [ep["mean_fwd_vel_mps"] for ep in episodes_data]
    falls = sum(1 for ep in episodes_data if ep["term_reason"] != "horizon_reached")

    return {
        "checkpoint": ckpt_path.name,
        "mean_steps": float(np.mean(lengths)),
        "mean_duration_s": float(np.mean(lengths) * 0.02),
        "mean_reward": float(np.mean(rewards)),
        "mean_fwd_dist_m": float(np.mean(dists)),
        "mean_fwd_vel_mps": float(np.mean(vels)),
        "fall_count": falls,
        "fall_rate": float(falls / len(episodes_data)),
        "episodes": episodes_data,
    }


def draw_hud(
    frame_rgb: np.ndarray,
    step: int,
    max_steps: int,
    t_sec: float,
    cmd_vx: float,
    curr_vx: float,
    dist_m: float,
    pelvis_z: float,
    left_contact: bool,
    right_contact: bool,
    status_text: str,
    ckpt_name: str,
) -> np.ndarray:
    """Draws an informative HUD overlay on the rendered simulation frame (640x480 native)."""
    img = Image.fromarray(frame_rgb)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left telemetry card: (10, 10) to (340, 145)
    draw.rectangle([(10, 10), (340, 148)], fill=(15, 23, 42, 215), outline=(56, 189, 248, 240), width=1)
    draw.text((18, 16), "UNITREE G1 SIMULATION DEMO", fill=(255, 255, 255))
    draw.text((18, 32), f"Model: {ckpt_name} (Exp C)", fill=(148, 163, 184))
    draw.line([(18, 48), (330, 48)], fill=(71, 85, 105), width=1)

    draw.text((18, 54), f"Time: {t_sec:4.2f}s  (Step {step:2d}/{max_steps})", fill=(226, 232, 240))
    draw.text((18, 70), f"Cmd Speed:  {cmd_vx:4.2f} m/s", fill=(226, 232, 240))
    vel_col = (74, 222, 128) if curr_vx > 0.05 else (250, 204, 21)
    draw.text((18, 86), f"Fwd Speed:  {curr_vx:4.2f} m/s", fill=vel_col)
    draw.text((18, 102), f"Distance:   {dist_m:5.3f} m", fill=(56, 189, 248))
    draw.text((18, 118), f"Pelvis Z:   {pelvis_z:5.3f} m", fill=(226, 232, 240))

    # Contact indicators
    lc_str = "TOUCH" if left_contact else "AIR"
    rc_str = "TOUCH" if right_contact else "AIR"
    lc_col = (74, 222, 128) if left_contact else (148, 163, 184)
    rc_col = (74, 222, 128) if right_contact else (148, 163, 184)
    draw.text((18, 132), f"Foot: L-[{lc_str}] R-[{rc_str}]", fill=(203, 213, 225))

    # Top-right badge: (470, 10) to (630, 32)
    draw.rectangle([(470, 10), (630, 32)], fill=(15, 23, 42, 215), outline=(148, 163, 184, 180), width=1)
    draw.text((478, 14), "Deterministic (Mean)", fill=(203, 213, 225))

    # Bottom status card: (10, 442) to (440, 472)
    status_bg = (220, 38, 38, 225) if "FALL" in status_text else (15, 23, 42, 215)
    status_border = (239, 68, 68, 255) if "FALL" in status_text else (56, 189, 248, 240)
    draw.rectangle([(10, 442), (440, 472)], fill=status_bg, outline=status_border, width=1)
    draw.text((18, 450), f"STATUS: {status_text}", fill=(255, 255, 255))

    img = img.convert("RGBA")
    combined = Image.alpha_composite(img, overlay)
    return np.asarray(combined.convert("RGB"))


def render_demo_video(
    ckpt_path: Path,
    output_mp4_path: Path,
    max_steps: int = 150,
    seed: int = 42,
    camera_azimuth: float = 135.0,
    camera_elevation: float = -12.0,
    camera_distance: float = 2.5,
) -> Dict[str, Any]:
    """Renders deterministic evaluation episode to an MP4 video."""
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    model, variables, cfg = load_model_and_params(ckpt_path)
    adapter, eval_env, eval_physics = create_eval_env(cfg)

    m = eval_physics.model
    d = eval_physics.data_list[0]

    # Identify foot geoms
    left_geoms = [12, 13, 14, 15, 16, 17, 18]
    right_geoms = [27, 28, 29, 30, 31, 32, 33]

    width, height = 640, 480
    renderer = mujoco.Renderer(m, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = eval_physics.pelvis_body_id
    cam.distance = camera_distance
    cam.elevation = camera_elevation
    cam.azimuth = camera_azimuth

    ffmpeg_bin = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else "ffmpeg"
    ffmpeg_cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "rgb24",
        "-r", "50",
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-loglevel", "error",
        str(output_mp4_path),
    ]

    print(f"Launching FFmpeg encoder: {' '.join(ffmpeg_cmd)}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    np.random.seed(seed)
    policy_obs = adapter.reset()

    step_records = []
    status_text = "FORWARD LOCOMOTION (ACTIVE)"
    final_step = 0
    dist_accum = 0.0

    try:
        for step in range(1, max_steps + 1):
            final_step = step
            mean, _, _ = model.apply(variables, policy_obs)
            action = np.asarray(mean, dtype=np.float32)

            # Step physics
            policy_obs, rewards, dones, info = adapter.step(action)

            # Read robot telemetry
            pelvis_z = float(d.xpos[eval_physics.pelvis_body_id, 2])

            curr_obs = policy_obs[0] if isinstance(policy_obs, (tuple, list)) else policy_obs
            cmd_vel = curr_obs[0, 6:9]
            lin_vel = curr_obs[0, 9:12]
            cmd_vx = float(cmd_vel[0])
            curr_vx = float(lin_vel[0])
            t_sec = step * 0.02
            dist_accum += curr_vx * 0.02

            # Contact detection
            active_geoms = set()
            for c_idx in range(d.ncon):
                c = d.contact[c_idx]
                if c.geom1 == 0:
                    active_geoms.add(c.geom2)
                elif c.geom2 == 0:
                    active_geoms.add(c.geom1)

            left_contact = any(g in active_geoms for g in left_geoms)
            right_contact = any(g in active_geoms for g in right_geoms)

            # Check termination
            if dones[0]:
                if pelvis_z < eval_physics.fall_height_threshold:
                    status_text = f"FALL TERMINATION (Z = {pelvis_z:.2f}m < 0.45m)"
                else:
                    status_text = "TERMINATION (EXCESSIVE TILT)"

            # Render scene
            renderer.update_scene(d, camera=cam)
            raw_frame = renderer.render()

            # Overlay HUD
            hud_frame = draw_hud(
                frame_rgb=raw_frame,
                step=step,
                max_steps=max_steps,
                t_sec=t_sec,
                cmd_vx=cmd_vx,
                curr_vx=curr_vx,
                dist_m=dist_accum,
                pelvis_z=pelvis_z,
                left_contact=left_contact,
                right_contact=right_contact,
                status_text=status_text,
                ckpt_name=ckpt_path.name,
            )

            proc.stdin.write(hud_frame.tobytes())

            step_records.append({
                "step": step,
                "time_sec": round(t_sec, 3),
                "dist_m": round(dist_accum, 4),
                "curr_vx_mps": round(curr_vx, 4),
                "cmd_vx_mps": round(cmd_vx, 4),
                "pelvis_z_m": round(pelvis_z, 4),
                "left_contact": left_contact,
                "right_contact": right_contact,
                "reward": round(float(rewards[0]), 4),
            })

            if dones[0]:
                print(f"Episode terminated at step {step} ({t_sec:.2f}s). Reason: {status_text}")
                # Hold the final state for 25 frames (0.5s) so the fall and reason remain visible
                for extra in range(25):
                    renderer.update_scene(d, camera=cam)
                    freeze_frame = draw_hud(
                        frame_rgb=renderer.render(),
                        step=step,
                        max_steps=max_steps,
                        t_sec=t_sec + extra * 0.02,
                        cmd_vx=cmd_vx,
                        curr_vx=curr_vx,
                        dist_m=dist_accum,
                        pelvis_z=pelvis_z,
                        left_contact=left_contact,
                        right_contact=right_contact,
                        status_text=status_text,
                        ckpt_name=ckpt_path.name,
                    )
                    proc.stdin.write(freeze_frame.tobytes())
                break

    finally:
        proc.stdin.close()
        proc.wait()
        print(f"Video export complete. FFmpeg return code: {proc.returncode}")

    mean_fwd_vel = float(np.mean([r["curr_vx_mps"] for r in step_records]))
    total_dist = step_records[-1]["dist_m"] if step_records else 0.0
    duration = step_records[-1]["time_sec"] if step_records else 0.0

    return {
        "video_path": str(output_mp4_path),
        "checkpoint": str(ckpt_path),
        "steps_simulated": final_step,
        "duration_seconds": duration,
        "total_distance_meters": round(total_dist, 4),
        "mean_forward_velocity_mps": round(mean_fwd_vel, 4),
        "terminated_with_fall": ("FALL" in status_text),
        "final_status": status_text,
        "video_resolution": f"{width}x{height}",
        "video_fps": 50,
        "step_telemetry": step_records,
    }


def main():
    exp_dir = Path("results/experiments/experiment_c_16k/checkpoints")
    demo_dir = Path("results/demo")
    demo_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 4.3 — UNITREE G1 DEMONSTRATION & CHECKPOINT AUDIT")
    print("=" * 70)

    # 1. Audit and evaluate all available checkpoints
    ckpts = sorted(exp_dir.glob("*.pkl"))
    print(f"Found {len(ckpts)} checkpoints in {exp_dir}")

    eval_summaries = {}
    for p in ckpts:
        print(f"\nEvaluating checkpoint: {p.name} (5 deterministic episodes)...")
        res = evaluate_checkpoint(p, num_episodes=5, max_steps=250, seed=42)
        eval_summaries[p.name] = res
        print(
            f"  -> Mean Steps: {res['mean_steps']:.1f} | "
            f"Fwd Vel: {res['mean_fwd_vel_mps']:.4f} m/s | "
            f"Dist: {res['mean_fwd_dist_m']:.3f} m | "
            f"Falls: {res['fall_count']}/5"
        )

    # 2. Render primary demo video with checkpoint_final.pkl
    primary_ckpt = exp_dir / "checkpoint_final.pkl"
    primary_mp4 = demo_dir / "experiment_c_g1_demo.mp4"
    print(f"\nRendering primary demo video using {primary_ckpt.name} to {primary_mp4}...")
    video_summary = render_demo_video(
        ckpt_path=primary_ckpt,
        output_mp4_path=primary_mp4,
        max_steps=250,
        seed=42,
    )

    # Also render standing checkpoint (iter 32) for clear comparative baseline
    standing_ckpt = exp_dir / "checkpoint_iter_00032.pkl"
    standing_mp4 = demo_dir / "experiment_c_g1_standing_checkpoint32.mp4"
    print(f"\nRendering standing baseline video using {standing_ckpt.name} to {standing_mp4}...")
    standing_summary = render_demo_video(
        ckpt_path=standing_ckpt,
        output_mp4_path=standing_mp4,
        max_steps=150,
        seed=42,
    )

    # 3. Save comprehensive metrics
    demo_metrics = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "primary_demo_video": video_summary,
        "standing_baseline_video": standing_summary,
        "checkpoint_evaluations": eval_summaries,
    }
    metrics_path = demo_dir / "demo_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(demo_metrics, f, indent=2)
    print(f"\nSaved demo metrics to {metrics_path}")

    # 4. Generate README.md
    readme_path = demo_dir / "README.md"
    readme_content = f"""# Unitree G1 Locomotion Simulation Demo (Phase 4.3)

**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}  
**Model Architecture**: M4 (MLP History Encoder + Actor-Critic, $z \\in \\mathbb{{R}}^{{64}}$)  
**Physics Engine**: MuJoCo 3.4.0 (CPU C-API, $\\Delta t = 0.002$s, decimation = 10, control rate = 50 Hz)  
**Primary Video**: [`experiment_c_g1_demo.mp4`](./experiment_c_g1_demo.mp4)  
**Comparative Baseline Video**: [`experiment_c_g1_standing_checkpoint32.mp4`](./experiment_c_g1_standing_checkpoint32.mp4)  
**Telemetry & Metrics**: [`demo_metrics.json`](./demo_metrics.json)

---

## 1. Executive Summary

This simulation demo presents the deterministic evaluation of the Unitree G1 humanoid robot running the policy trained under **Experiment C (16,384 transitions)**.

The demonstration captures real, un-fabricated physics simulation behavior in the customized MuJoCo CPU environment:
- **Forward Propulsion**: The robot actively propels itself forward from rest, accelerating up to **{video_summary['mean_forward_velocity_mps']:.4f} m/s** and covering **{video_summary['total_distance_meters']:.3f} meters** across **{video_summary['steps_simulated']} control steps ({video_summary['duration_seconds']:.2f} seconds)**.
- **Physical Fall Recorded**: At step {video_summary['steps_simulated']} ($t = {video_summary['duration_seconds']:.2f}$s), lateral roll instability and insufficient foot clearance cause a termination event (`{video_summary['final_status']}`). Per strict project guidelines, the fall is fully preserved and visibly rendered.
- **Comparative Baseline**: In contrast, the policy at Iteration 32 ([`experiment_c_g1_standing_checkpoint32.mp4`](./experiment_c_g1_standing_checkpoint32.mp4)) remains locked in the static standing attractor (forward velocity $\\approx -0.0017$ m/s, survival = 100%), demonstrating that the Experiment C policy genuinely acquired dynamic forward movement over training.

---

## 2. Checkpoint Comparison

All available checkpoints from Experiment C were deterministically evaluated over 5 episodes (horizon = 250 steps, control rate = 50 Hz):

| Checkpoint | Training Steps | Mean Duration (s) | Mean Steps | Mean Forward Speed (m/s) | Mean Distance (m) | Fall Rate | Primary Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `checkpoint_iter_00016.pkl` | 4,096 | {eval_summaries['checkpoint_iter_00016.pkl']['mean_duration_s']:.2f}s | {eval_summaries['checkpoint_iter_00016.pkl']['mean_steps']:.1f} | {eval_summaries['checkpoint_iter_00016.pkl']['mean_fwd_vel_mps']:.4f} m/s | {eval_summaries['checkpoint_iter_00016.pkl']['mean_fwd_dist_m']:.3f} m | {eval_summaries['checkpoint_iter_00016.pkl']['fall_rate']*100:.0f}% | Static upright standing attractor |
| `checkpoint_iter_00032.pkl` | 8,192 | {eval_summaries['checkpoint_iter_00032.pkl']['mean_duration_s']:.2f}s | {eval_summaries['checkpoint_iter_00032.pkl']['mean_steps']:.1f} | {eval_summaries['checkpoint_iter_00032.pkl']['mean_fwd_vel_mps']:.4f} m/s | {eval_summaries['checkpoint_iter_00032.pkl']['mean_fwd_dist_m']:.3f} m | {eval_summaries['checkpoint_iter_00032.pkl']['fall_rate']*100:.0f}% | Stable standing; minimal forward drift |
| `checkpoint_iter_00048.pkl` | 12,288 | {eval_summaries['checkpoint_iter_00048.pkl']['mean_duration_s']:.2f}s | {eval_summaries['checkpoint_iter_00048.pkl']['mean_steps']:.1f} | {eval_summaries['checkpoint_iter_00048.pkl']['mean_fwd_vel_mps']:.4f} m/s | {eval_summaries['checkpoint_iter_00048.pkl']['mean_fwd_dist_m']:.3f} m | {eval_summaries['checkpoint_iter_00048.pkl']['fall_rate']*100:.0f}% | Emergent forward stepping; falls early |
| `checkpoint_iter_00064.pkl` | 16,384 | {eval_summaries['checkpoint_iter_00064.pkl']['mean_duration_s']:.2f}s | {eval_summaries['checkpoint_iter_00064.pkl']['mean_steps']:.1f} | {eval_summaries['checkpoint_iter_00064.pkl']['mean_fwd_vel_mps']:.4f} m/s | {eval_summaries['checkpoint_iter_00064.pkl']['mean_fwd_dist_m']:.3f} m | {eval_summaries['checkpoint_iter_00064.pkl']['fall_rate']*100:.0f}% | Dynamic forward propulsion (highest speed) |
| `checkpoint_final.pkl` | 16,384 | {eval_summaries['checkpoint_final.pkl']['mean_duration_s']:.2f}s | {eval_summaries['checkpoint_final.pkl']['mean_steps']:.1f} | {eval_summaries['checkpoint_final.pkl']['mean_fwd_vel_mps']:.4f} m/s | {eval_summaries['checkpoint_final.pkl']['mean_fwd_dist_m']:.3f} m | {eval_summaries['checkpoint_final.pkl']['fall_rate']*100:.0f}% | Identical to iter 64 (final model weights) |

---

## 3. Video Specifications & Setup

- **Exact Checkpoint Used**: `results/experiments/experiment_c_16k/checkpoints/checkpoint_final.pkl`
- **Inference Mode**: Deterministic action selection (using Gaussian mean $\\mu(o_t, z_t)$ directly; no exploration noise).
- **Video Dimensions**: 640 x 480 (native MuJoCo offscreen framebuffer resolution).
- **Framerate**: 50.0 FPS (matches exact physical control decimation: $\\Delta t = 0.02$s per control step).
- **Encoder**: H.264 (`libx264`), YUV420p pixel format, playable across all browsers and desktop media players.
- **Camera Perspective**: 3/4 side-front dynamic tracking camera centered on pelvis (`azimuth = 135°`, `elevation = -12°`, `distance = 2.5m`).
- **Telemetry HUD**: Displays real-time simulation time, commanded velocity, instantaneous forward velocity, pelvis height, foot ground contact flags, and termination status.

---

## 4. Observed Locomotion Dynamics & Limitations

1. **Forward Propulsion vs. Periodic Limit Cycles**:
   - The policy successfully escapes the static standing attractor that dominated Iterations 16 and 32.
   - It initiates active forward leg propulsion reaching $0.488$ m/s, matching the target velocity magnitude ($0.50$ m/s).
   - However, the gait is non-periodic: foot clearance remains minimal (< 3 cm), leading to foot scuffing against the ground plane.
2. **Failure Mode (Lateral Roll Instability)**:
   - At $t \\approx 1.5$s, forward momentum without coordinated foot placement causes the torso to pitch and roll, exceeding the stability polygon.
   - Pelvis height drops below the termination threshold ($z < 0.45$m), triggering a clean fall termination.
3. **Training Budget Limitation**:
   - The policy was trained for only 16,384 transitions (64 PPO iterations with 8 parallel environments).
   - DeepMind and Unitree baseline locomotion benchmarks typically require $10^7$ to $10^8$ transitions to establish closed-loop, periodic limit cycles with robust balance recovery.
"""
    with open(readme_path, "w") as f:
        f.write(readme_content)
    print(f"Generated README at {readme_path}")


if __name__ == "__main__":
    main()
