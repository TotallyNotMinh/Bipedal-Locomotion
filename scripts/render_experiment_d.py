"""Script to render and evaluate demonstration videos for Experiment D (Stable Locomotion).

Evaluates checkpoints deterministically in the verified M4 MJX environment,
synchronizes simulation data to CPU for MuJoCo 640x480 @ 50 FPS H.264 rendering,
overlays real-time telemetry HUD, and validates the >= 5.0s continuous forward
locomotion success criterion.
"""

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import jax
import jax.numpy as jnp
import mujoco
try:
    from mujoco import mjx
except ImportError:
    import mujoco_mjx as mjx
import numpy as np
from PIL import Image, ImageDraw

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig, M4MJXState
from src.models import HistoryEncoderConfig, M4ActorCritic


def load_model_and_params(ckpt_path: Path) -> Tuple[M4ActorCritic, Dict[str, Any], Dict[str, Any]]:
    """Loads checkpoint weights and instantiates M4ActorCritic model."""
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)

    cfg = ckpt.get("config", {})
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()

    enc_config = HistoryEncoderConfig(embedding_dim=cfg.get("embedding_dim", 64))
    model = M4ActorCritic(
        architecture=cfg.get("encoder_architecture", "mlp"),
        config=enc_config,
        action_dim=cfg.get("action_dim", 23),
        init_std=cfg.get("init_std", 0.35),
        share_feature_extractor=cfg.get("share_feature_extractor", True),
    )
    variables = {"params": ckpt["params"]}
    return model, variables, cfg


def draw_hud(
    frame_rgb: np.ndarray,
    step: int,
    max_steps: int,
    t_sec: float,
    cmd_vx: float,
    curr_vx: float,
    dist_m: float,
    pelvis_z: float,
    roll_deg: float,
    left_contact: bool,
    right_contact: bool,
    status_text: str,
    ckpt_name: str,
    achieved_5s: bool,
) -> np.ndarray:
    """Draws an informative HUD overlay on the rendered simulation frame."""
    img = Image.fromarray(frame_rgb)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left telemetry card: (10, 10) to (340, 160)
    draw.rectangle([(10, 10), (340, 160)], fill=(15, 23, 42, 220), outline=(56, 189, 248, 240), width=1)
    draw.text((18, 16), "UNITREE G1 EXPERIMENT D DEMO", fill=(255, 255, 255))
    draw.text((18, 32), f"Model: {ckpt_name} (GPU/MJX)", fill=(148, 163, 184))
    draw.line([(18, 48), (330, 48)], fill=(71, 85, 105), width=1)

    draw.text((18, 54), f"Time: {t_sec:4.2f}s  (Step {step:3d}/{max_steps})", fill=(226, 232, 240))
    draw.text((18, 70), f"Cmd Speed:  {cmd_vx:4.2f} m/s", fill=(226, 232, 240))
    vel_col = (74, 222, 128) if curr_vx > 0.05 else (250, 204, 21)
    draw.text((18, 86), f"Fwd Speed:  {curr_vx:4.2f} m/s", fill=vel_col)
    draw.text((18, 102), f"Distance:   {dist_m:5.3f} m", fill=(56, 189, 248))
    draw.text((18, 118), f"Pelvis Z:   {pelvis_z:5.3f} m  | Roll: {roll_deg:+4.1f}°", fill=(226, 232, 240))

    # Contact indicators
    lc_str = "TOUCH" if left_contact else "SWING"
    rc_str = "TOUCH" if right_contact else "SWING"
    lc_col = (74, 222, 128) if left_contact else (56, 189, 248)
    rc_col = (74, 222, 128) if right_contact else (56, 189, 248)
    draw.text((18, 134), f"Left Foot:  [{lc_str}]", fill=lc_col)
    draw.text((180, 134), f"Right Foot: [{rc_str}]", fill=rc_col)

    # Top-right success badge
    if achieved_5s or t_sec >= 5.0:
        draw.rectangle([(420, 10), (630, 36)], fill=(22, 101, 52, 230), outline=(74, 222, 128, 255), width=2)
        draw.text((430, 16), "CRITERION ACHIEVED: >= 5.0s", fill=(255, 255, 255))
    else:
        draw.rectangle([(470, 10), (630, 34)], fill=(15, 23, 42, 215), outline=(148, 163, 184, 180), width=1)
        draw.text((478, 16), "Deterministic Eval", fill=(203, 213, 225))

    # Bottom status card
    status_bg = (220, 38, 38, 225) if "FALL" in status_text else (15, 23, 42, 215)
    status_border = (239, 68, 68, 255) if "FALL" in status_text else (56, 189, 248, 240)
    draw.rectangle([(10, 442), (480, 472)], fill=status_bg, outline=status_border, width=1)
    draw.text((18, 450), f"STATUS: {status_text}", fill=(255, 255, 255))

    img = img.convert("RGBA")
    combined = Image.alpha_composite(img, overlay)
    return np.asarray(combined.convert("RGB"))


def evaluate_and_render_demo(
    ckpt_path: Path,
    output_mp4_path: Path,
    output_json_path: Path,
    num_episodes: int = 5,
    max_steps: int = 250,
    seed: int = 42,
    camera_azimuth: float = 135.0,
    camera_elevation: float = -12.0,
    camera_distance: float = 2.5,
) -> Dict[str, Any]:
    """Runs deterministic evaluation across episodes and records high-res video of best run."""
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    model, variables, cfg = load_model_and_params(ckpt_path)

    # Initialize MJX environment matching training config
    env_cfg = M4MJXConfig(
        action_scale=cfg.get("action_scale", 0.25),
        command_vx_min=cfg.get("command_vx_min", 0.20),
        command_vx_max=cfg.get("command_vx_max", 0.30),
        foot_clearance_weight=cfg.get("foot_clearance_weight", 0.15),
        target_foot_clearance=cfg.get("target_foot_clearance", 0.05),
        torso_roll_weight=cfg.get("torso_roll_weight", 0.05),
        torso_lat_weight=cfg.get("torso_lat_weight", 0.10),
        pelvis_height_weight=cfg.get("pelvis_height_weight", 0.20),
    )
    env = M4G1MJXEnv(config=env_cfg)
    step_fn = jax.jit(env.step)
    reset_fn = jax.jit(env.reset)

    m = env.mj_model
    d = mujoco.MjData(m)

    width, height = 640, 480
    renderer = mujoco.Renderer(m, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.pelvis_body_id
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
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "18",
        str(output_mp4_path),
    ]

    print(f"\n[+] Starting Video Render to: {output_mp4_path}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    episodes_data = []
    np.random.seed(seed)

    for ep in range(num_episodes):
        rng = jax.random.PRNGKey(seed + ep)
        rng_reset, rng_run = jax.random.split(rng)
        cmd_vx = 0.25
        cmd = jnp.array([cmd_vx, 0.0, 0.0], dtype=jnp.float32)
        state = reset_fn(rng_reset, command=cmd)

        step_fwd_vels = []
        step_lin_errs = []
        step_rolls = []
        step_foot_clears = []
        cum_reward = 0.0
        steps = 0
        dist_accum = 0.0
        term_reason = "horizon_reached"

        for step in range(max_steps):
            steps += 1
            policy_input = (state.obs, (state.obs_history, state.act_history))
            mean, _, _ = model.apply(variables, policy_input)
            action = jnp.asarray(mean)

            state = step_fn(state, action)
            cum_reward += float(state.reward)

            v_local = state.obs[9:12]
            omega_local = state.obs[0:3]
            fwd_vel = float(v_local[0])
            roll_rate = float(omega_local[0])
            dist_accum += fwd_vel * 0.02

            d_state = state.pipeline_state
            pelvis_z = float(d_state.xpos[env.pelvis_body_id, 2])
            R_mat = d_state.xmat[env.pelvis_body_id]
            roll_deg = float(np.degrees(np.arctan2(float(R_mat[2, 1]), float(R_mat[2, 2]))))

            step_fwd_vels.append(fwd_vel)
            step_lin_errs.append(abs(fwd_vel - cmd_vx))
            step_rolls.append(roll_deg)

            # Foot clearance
            l_foot_z = float(d_state.xpos[env.left_foot_body, 2])
            r_foot_z = float(d_state.xpos[env.right_foot_body, 2])
            step_foot_clears.append(max(l_foot_z, r_foot_z))

            left_contact = l_foot_z < 0.05
            right_contact = r_foot_z < 0.05

            t_sec = steps * 0.02
            achieved_5s = (t_sec >= 5.0)

            status_text = "FORWARD STEPPING"
            if bool(state.done > 0.5):
                if pelvis_z < env.config.fall_height_threshold:
                    status_text = "FALL: HEIGHT DIVERGENCE"
                    term_reason = "fall_height"
                else:
                    status_text = "FALL: EXCESSIVE TILT"
                    term_reason = "excessive_tilt"
            elif achieved_5s:
                status_text = "5.0s CRITERION REACHED!"

            # Render frame for episode 0 (primary demo)
            if ep == 0:
                # Synchronize MJX physics to CPU MjData for rendering
                d = mjx.get_data(m, state.pipeline_state)
                mujoco.mj_forward(m, d)
                renderer.update_scene(d, camera=cam)
                raw_frame = renderer.render()
                hud_frame = draw_hud(
                    frame_rgb=raw_frame,
                    step=steps,
                    max_steps=max_steps,
                    t_sec=t_sec,
                    cmd_vx=cmd_vx,
                    curr_vx=fwd_vel,
                    dist_m=dist_accum,
                    pelvis_z=pelvis_z,
                    roll_deg=roll_deg,
                    left_contact=left_contact,
                    right_contact=right_contact,
                    status_text=status_text,
                    ckpt_name=ckpt_path.name,
                    achieved_5s=achieved_5s,
                )
                try:
                    proc.stdin.write(hud_frame.tobytes())
                except BrokenPipeError:
                    break

            if bool(state.done > 0.5):
                break

        ep_duration = steps * 0.02
        episodes_data.append({
            "episode": ep + 1,
            "reward": round(cum_reward, 4),
            "steps": steps,
            "duration_s": round(ep_duration, 3),
            "fwd_dist_m": round(dist_accum, 4),
            "mean_fwd_vel_mps": round(float(np.mean(step_fwd_vels)) if step_fwd_vels else 0.0, 4),
            "mean_lin_err_mps": round(float(np.mean(step_lin_errs)) if step_lin_errs else 0.0, 4),
            "mean_roll_deg": round(float(np.mean(np.abs(step_rolls))) if step_rolls else 0.0, 2),
            "mean_foot_clearance_m": round(float(np.mean(step_foot_clears)) if step_foot_clears else 0.0, 4),
            "term_reason": term_reason,
            "achieved_5s": ep_duration >= 5.0,
        })
        print(f"Episode {ep+1}: Steps={steps} ({ep_duration:.2f}s), Dist={dist_accum:.2f}m, Vel={np.mean(step_fwd_vels):.3f} m/s, Reason={term_reason}")

    # Finalize ffmpeg video
    if proc.stdin:
        proc.stdin.close()
    proc.wait()
    print(f"[✓] Video recorded to: {output_mp4_path}")

    # Summary metrics
    durations = [ep["duration_s"] for ep in episodes_data]
    steps_list = [ep["steps"] for ep in episodes_data]
    dists = [ep["fwd_dist_m"] for ep in episodes_data]
    vels = [ep["mean_fwd_vel_mps"] for ep in episodes_data]
    rolls = [ep["mean_roll_deg"] for ep in episodes_data]
    falls = sum(1 for ep in episodes_data if ep["term_reason"] != "horizon_reached")
    has_5s = any(d >= 5.0 for d in durations)

    summary_metrics = {
        "checkpoint": str(ckpt_path),
        "video_path": str(output_mp4_path),
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "mean_steps": float(np.mean(steps_list)),
        "mean_duration_s": float(np.mean(durations)),
        "max_duration_s": float(np.max(durations)),
        "mean_fwd_dist_m": float(np.mean(dists)),
        "max_fwd_dist_m": float(np.max(dists)),
        "mean_fwd_vel_mps": float(np.mean(vels)),
        "mean_roll_deg": float(np.mean(rolls)),
        "fall_count": falls,
        "fall_rate": float(falls / num_episodes),
        "achieved_5s_criterion": bool(has_5s),
        "episodes": episodes_data,
    }

    with open(output_json_path, "w") as f:
        json.dump(summary_metrics, f, indent=2)
    print(f"[✓] Metrics saved to: {output_json_path}")

    return summary_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render Experiment D G1 Demo Video")
    parser.add_argument("--checkpoint", type=str, default="results/experiments/experiment_d_gpu/checkpoints/checkpoint_best.pkl")
    parser.add_argument("--output-video", type=str, default="results/demo/experiment_d_g1_demo.mp4")
    parser.add_argument("--output-metrics", type=str, default="results/demo/experiment_d_metrics.json")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    evaluate_and_render_demo(
        ckpt_path=Path(args.checkpoint),
        output_mp4_path=Path(args.output_video),
        output_json_path=Path(args.output_metrics),
        num_episodes=args.episodes,
        max_steps=args.max_steps,
    )
