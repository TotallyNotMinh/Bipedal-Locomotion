"""Script to render and evaluate demonstration videos for Experiment E (Genuine Bipedal Walking).

Evaluates checkpoints deterministically in the verified M4 MJX environment with
periodic gait clock and alternating stepping rewards, synchronizes simulation data
to CPU for MuJoCo 640x480 @ 50 FPS H.264 rendering, overlays real-time telemetry HUD
with gait phase and contact states, and measures all walking metrics.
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

    obs_dim = cfg.get("obs_dim", 60)
    enc_config = HistoryEncoderConfig(embedding_dim=cfg.get("embedding_dim", 64))
    model = M4ActorCritic(
        architecture=cfg.get("encoder_architecture", "mlp"),
        config=enc_config,
        action_dim=cfg.get("action_dim", 23),
        init_std=cfg.get("init_std", 0.35),
        share_feature_extractor=cfg.get("share_feature_extractor", True),
    )
    variables = {"params": ckpt["params"]}
    cfg = dict(cfg)
    cfg["_env_config"] = ckpt.get("env_config") or {}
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
    pitch_deg: float,
    left_contact: bool,
    right_contact: bool,
    gait_phase: float,
    completed_cycles: int,
    left_z: float,
    right_z: float,
    status_text: str,
    ckpt_name: str,
    achieved_walking: bool,
) -> np.ndarray:
    """Draws an informative HUD overlay on the rendered simulation frame."""
    img = Image.fromarray(frame_rgb)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-left telemetry card: (10, 10) to (350, 180)
    draw.rectangle([(10, 10), (350, 180)], fill=(15, 23, 42, 220), outline=(56, 189, 248, 240), width=1)
    draw.text((18, 14), "UNITREE G1 EXPERIMENT E GAIT HUD", fill=(255, 255, 255))
    draw.text((18, 28), f"Model: {ckpt_name} (Gait Clock 60D)", fill=(148, 163, 184))
    draw.line([(18, 42), (340, 42)], fill=(71, 85, 105), width=1)

    draw.text((18, 48), f"Time: {t_sec:4.2f}s  (Step {step:3d}/{max_steps})", fill=(226, 232, 240))
    draw.text((18, 64), f"Cmd Speed:  {cmd_vx:4.2f} m/s", fill=(226, 232, 240))
    vel_col = (74, 222, 128) if curr_vx > 0.15 else ((250, 204, 21) if curr_vx > 0.05 else (248, 113, 113))
    draw.text((18, 80), f"Fwd Speed:  {curr_vx:4.2f} m/s", fill=vel_col)
    draw.text((18, 96), f"Distance:   {dist_m:5.3f} m", fill=(56, 189, 248))
    draw.text((18, 112), f"Pelvis Z:   {pelvis_z:5.3f} m  | Roll: {roll_deg:+4.1f}° Pitch: {pitch_deg:+4.1f}°", fill=(226, 232, 240))

    # Gait phase & cycle indicator
    subphase_str = "L-STANCE / R-SWING" if gait_phase < 0.5 else "R-STANCE / L-SWING"
    draw.text((18, 128), f"Gait Phase: {gait_phase:4.2f} [{subphase_str}]", fill=(192, 132, 252))
    draw.text((18, 144), f"Cycles:     {completed_cycles}  | Feet Z: L={left_z:4.3f}m R={right_z:4.3f}m", fill=(226, 232, 240))

    # Contact indicators
    lc_str = "STANCE" if left_contact else "SWING "
    rc_str = "STANCE" if right_contact else "SWING "
    lc_col = (74, 222, 128) if left_contact else (56, 189, 248)
    rc_col = (74, 222, 128) if right_contact else (56, 189, 248)
    draw.text((18, 160), f"Left Foot:  [{lc_str}]", fill=lc_col)
    draw.text((180, 160), f"Right Foot: [{rc_str}]", fill=rc_col)

    # Top-right badge
    if achieved_walking:
        draw.rectangle([(420, 10), (630, 36)], fill=(22, 101, 52, 230), outline=(74, 222, 128, 255), width=2)
        draw.text((430, 16), "WALKING GAIT VERIFIED", fill=(255, 255, 255))
    else:
        draw.rectangle([(450, 10), (630, 34)], fill=(15, 23, 42, 215), outline=(148, 163, 184, 180), width=1)
        draw.text((458, 16), f"Deterministic ({t_sec:4.1f}s)", fill=(203, 213, 225))

    # Bottom status card
    status_bg = (220, 38, 38, 225) if "FALL" in status_text else (15, 23, 42, 215)
    status_border = (239, 68, 68, 255) if "FALL" in status_text else (56, 189, 248, 240)
    draw.rectangle([(10, 442), (520, 472)], fill=status_bg, outline=status_border, width=1)
    draw.text((18, 450), f"STATUS: {status_text}", fill=(255, 255, 255))

    img = img.convert("RGBA")
    combined = Image.alpha_composite(img, overlay)
    return np.asarray(combined.convert("RGB"))


def evaluate_and_render_demo(
    ckpt_path: Path,
    output_mp4_path: Path,
    output_json_path: Path,
    num_episodes: int = 5,
    max_steps: int = 500,
    seed: int = 42,
    camera_azimuth: float = 125.0,
    camera_elevation: float = -10.0,
    camera_distance: float = 2.6,
) -> Dict[str, Any]:
    """Runs deterministic evaluation across episodes and records high-res video of best run."""
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)

    model, variables, cfg = load_model_and_params(ckpt_path)

    # Initialize MJX environment matching training config.
    # New checkpoints store the exact env config; older ones fall back to best-effort defaults.
    ckpt_env_cfg = cfg.get("_env_config")
    if ckpt_env_cfg:
        import dataclasses as _dc
        _fields = {f.name for f in _dc.fields(M4MJXConfig)}
        env_cfg = M4MJXConfig(**{k: v for k, v in ckpt_env_cfg.items() if k in _fields})
    else:
      obs_dim = cfg.get("obs_dim", 60)
      use_gait_clock = cfg.get("use_gait_clock", True)
      env_cfg = M4MJXConfig(
        action_scale=cfg.get("action_scale", 0.25),
        command_vx_min=cfg.get("command_vx_min", 0.25),
        command_vx_max=cfg.get("command_vx_max", 0.35),
        obs_dim=obs_dim,
        use_gait_clock=use_gait_clock,
        gait_frequency=cfg.get("gait_frequency", 1.25),
        use_experiment_e_reward=cfg.get("use_experiment_e_reward", True),
        target_swing_clearance=cfg.get("target_swing_clearance", 0.06),
        ground_foot_height=cfg.get("ground_foot_height", 0.036),
        swing_clearance_weight=cfg.get("swing_clearance_weight", 0.25),
        swing_fwd_weight=cfg.get("swing_fwd_weight", 0.20),
        stance_slip_weight=cfg.get("stance_slip_weight", 0.20),
        double_support_penalty=cfg.get("double_support_penalty", 0.30),
        flight_penalty=cfg.get("flight_penalty", 0.40),
        action_rate_weight=cfg.get("action_rate_weight", 0.002),
        use_kinematic_reference=cfg.get("use_kinematic_reference", True),
        kinematic_hip_amplitude=cfg.get("kinematic_hip_amplitude", 0.20),
        kinematic_knee_amplitude=cfg.get("kinematic_knee_amplitude", 0.30),
        enable_anti_idle_termination=cfg.get("enable_anti_idle_termination", False),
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

    import shutil
    ffmpeg_bin = "/opt/homebrew/bin/ffmpeg" if os.path.exists("/opt/homebrew/bin/ffmpeg") else shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        import imageio_ffmpeg  # pip install imageio-ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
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
        cmd_vx = float(0.5 * (env_cfg.command_vx_min + env_cfg.command_vx_max))
        cmd = jnp.array([cmd_vx, 0.0, 0.0], dtype=jnp.float32)
        x_start = None
        state = reset_fn(rng_reset, command=cmd)

        step_fwd_vels = []
        step_lin_errs = []
        step_rolls = []
        step_pitches = []
        step_foot_clears = []
        step_stance_slips = []
        l_swing_steps = 0
        r_swing_steps = 0
        l_stance_steps = 0
        r_stance_steps = 0
        completed_cycles = 0
        prev_phi = 0.0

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

            # Raw (unscaled) velocities from env info; obs may be scaled.
            fwd_vel = float(state.info["vx"]) if "vx" in state.info else float(state.obs[9])
            if x_start is None:
                x_start = float(state.pipeline_state.qpos[0]) - fwd_vel * 0.02
            dist_accum = float(state.pipeline_state.qpos[0]) - x_start

            d_state = state.pipeline_state
            pelvis_z = float(d_state.xpos[env.pelvis_body_id, 2])
            R_mat = d_state.xmat[env.pelvis_body_id]
            roll_deg = float(np.degrees(np.arctan2(float(R_mat[2, 1]), float(R_mat[2, 2]))))
            pitch_deg = float(np.degrees(np.arctan2(-float(R_mat[2, 0]), np.sqrt(float(R_mat[2, 1])**2 + float(R_mat[2, 2])**2))))

            step_fwd_vels.append(fwd_vel)
            step_lin_errs.append(abs(fwd_vel - cmd_vx))
            step_rolls.append(abs(roll_deg))
            step_pitches.append(abs(pitch_deg))

            # Foot ground contact states
            left_z = float(d_state.xpos[env.left_foot_body, 2])
            right_z = float(d_state.xpos[env.right_foot_body, 2])
            left_contact = left_z <= (env_cfg.ground_foot_height + 0.015)
            right_contact = right_z <= (env_cfg.ground_foot_height + 0.015)

            if left_contact:
                l_stance_steps += 1
            else:
                l_swing_steps += 1

            if right_contact:
                r_stance_steps += 1
            else:
                r_swing_steps += 1

            # Gait phase tracking
            phi = float(state.info.get("gait_phase", 0.0))
            if phi < prev_phi - 0.5: # Phase wrapped around 1.0 -> 0.0
                completed_cycles += 1
            prev_phi = phi

            step_foot_clears.append(float(abs(left_z - right_z)))
            step_stance_slips.append(float(state.info.get("r_stance_slip", 0.0)))

            # Render episode 0 frame to ffmpeg
            if ep == 0 and proc.stdin is not None:
                d.qpos[:] = np.array(d_state.qpos)
                d.qvel[:] = np.array(d_state.qvel)
                mujoco.mj_forward(m, d)

                renderer.update_scene(d, camera=cam)
                frame_rgb = renderer.render()

                t_sec = step * 0.02
                status = "WALKING FORWARD" if fwd_vel > 0.10 else "STEPPING"
                if float(state.done) > 0.5:
                    status = f"FALL DETECTED (Z={pelvis_z:.2f}m)"

                hud_frame = draw_hud(
                    frame_rgb=frame_rgb,
                    step=step,
                    max_steps=max_steps,
                    t_sec=t_sec,
                    cmd_vx=cmd_vx,
                    curr_vx=fwd_vel,
                    dist_m=dist_accum,
                    pelvis_z=pelvis_z,
                    roll_deg=roll_deg,
                    pitch_deg=pitch_deg,
                    left_contact=left_contact,
                    right_contact=right_contact,
                    gait_phase=phi,
                    completed_cycles=completed_cycles,
                    left_z=left_z,
                    right_z=right_z,
                    status_text=status,
                    ckpt_name=ckpt_path.name,
                    achieved_walking=(dist_accum >= 0.5 and completed_cycles >= 2),
                )
                proc.stdin.write(hud_frame.tobytes())

            if float(state.done) > 0.5:
                term_reason = "fall_detected"
                break

        ep_duration = steps * 0.02
        achieved_walking = (dist_accum >= 0.50 and completed_cycles >= 2 and term_reason == "horizon_reached")

        episodes_data.append({
            "episode": ep + 1,
            "reward": float(cum_reward),
            "steps": int(steps),
            "duration_s": float(ep_duration),
            "fwd_dist_m": float(round(dist_accum, 4)),
            "mean_fwd_vel_mps": float(round(np.mean(step_fwd_vels), 4)),
            "mean_lin_err_mps": float(round(np.mean(step_lin_errs), 4)),
            "mean_roll_deg": float(round(np.mean(step_rolls), 2)),
            "mean_pitch_deg": float(round(np.mean(step_pitches), 2)),
            "mean_foot_clearance_m": float(round(np.mean(step_foot_clears), 4)),
            "completed_cycles": int(completed_cycles),
            "l_swing_duration_s": float(round(l_swing_steps * 0.02, 2)),
            "r_swing_duration_s": float(round(r_swing_steps * 0.02, 2)),
            "l_stance_duration_s": float(round(l_stance_steps * 0.02, 2)),
            "r_stance_duration_s": float(round(r_stance_steps * 0.02, 2)),
            "term_reason": term_reason,
            "achieved_walking": achieved_walking,
        })
        print(f"  [Ep {ep+1}] Steps: {steps:3d} ({ep_duration:4.2f}s) | Dist: {dist_accum:5.3f}m | Vel: {np.mean(step_fwd_vels):.4f}m/s | Cycles: {completed_cycles} | Term: {term_reason}")

    if proc.stdin is not None:
        proc.stdin.close()
    proc.wait()

    # Aggregate metrics
    mean_dist = float(np.mean([e["fwd_dist_m"] for e in episodes_data]))
    mean_vel = float(np.mean([e["mean_fwd_vel_mps"] for e in episodes_data]))
    mean_dur = float(np.mean([e["duration_s"] for e in episodes_data]))
    mean_cycles = float(np.mean([e["completed_cycles"] for e in episodes_data]))
    falls = sum(1 for e in episodes_data if e["term_reason"] == "fall_detected")
    walking_count = sum(1 for e in episodes_data if e["achieved_walking"])

    metrics_summary = {
        "checkpoint": str(ckpt_path),
        "video_path": str(output_mp4_path),
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "mean_steps": float(np.mean([e["steps"] for e in episodes_data])),
        "mean_duration_s": round(mean_dur, 2),
        "mean_fwd_dist_m": round(mean_dist, 4),
        "mean_fwd_vel_mps": round(mean_vel, 4),
        "mean_completed_cycles": round(mean_cycles, 2),
        "fall_count": falls,
        "fall_rate": round(falls / num_episodes, 4),
        "walking_success_rate": round(walking_count / num_episodes, 4),
        "achieved_walking_criterion": bool(walking_count == num_episodes and mean_dist >= 0.8),
        "episodes": episodes_data,
    }

    with open(output_json_path, "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\n" + "=" * 64)
    print(" EXPERIMENT E DETERMINISTIC EVALUATION SUMMARY")
    print("=" * 64)
    print(f" Checkpoint:               {ckpt_path.name}")
    print(f" Mean Duration:            {mean_dur:.2f} s")
    print(f" Mean Forward Distance:    {mean_dist:.4f} m")
    print(f" Mean Forward Velocity:    {mean_vel:.4f} m/s")
    print(f" Mean Completed Cycles:    {mean_cycles:.1f}")
    print(f" Fall Rate:                {falls}/{num_episodes} ({falls/num_episodes*100:.1f}%)")
    print(f" Walking Success Rate:     {walking_count}/{num_episodes} ({walking_count/num_episodes*100:.1f}%)")
    print(f" Video Generated:          {output_mp4_path} ({output_mp4_path.stat().st_size / 1024:.1f} KB)")
    print(f" Metrics JSON:             {output_json_path}")
    print("=" * 64)

    return metrics_summary


def main():
    parser = argparse.ArgumentParser(description="Render Experiment E Bipedal Walking Demonstration")
    parser.add_argument("--checkpoint", type=str, default="results/experiments/experiment_e_gpu/checkpoints/checkpoint_best.pkl")
    parser.add_argument("--output-video", type=str, default="results/demo/experiment_e_g1_demo.mp4")
    parser.add_argument("--output-metrics", type=str, default="results/demo/experiment_e_metrics.json")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500) # 10.0 seconds @ 50 Hz
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_and_render_demo(
        ckpt_path=Path(args.checkpoint),
        output_mp4_path=Path(args.output_video),
        output_json_path=Path(args.output_metrics),
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
