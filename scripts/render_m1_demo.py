"""Render a MuJoCo Playground demo video (.mp4) from a trained M1 Brax PPO policy.

Works on headless Linux/Kaggle GPU (MUJOCO_GL=egl) and macOS (CPU/Metal).
Usage:
    python3 scripts/render_m1_demo.py \
        --run-dir results/m1_flat_seed42 \
        --output results/m1_flat_seed42/m1_demo.mp4 \
        --steps 500 \
        --trials 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Use EGL on headless Linux (Kaggle/Colab) before importing mujoco
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _resolve_loader():
    import mujoco_playground

    for name in ("locomotion", "registry"):
        mod = getattr(mujoco_playground, name, None)
        if mod is not None and hasattr(mod, "load"):
            return mod
    from mujoco_playground import locomotion
    return locomotion


def _save_video(frames, output_path: Path, fps: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio
        imageio.mimsave(str(output_path), frames, fps=fps)
        return
    except Exception:
        pass
    try:
        import mediapy as media
        media.write_video(str(output_path), frames, fps=fps)
        return
    except Exception as exc:
        raise RuntimeError(
            "Please install `imageio[ffmpeg]` or `mediapy` (with ffmpeg) to write MP4 videos."
        ) from exc


def render_demo(
    run_dir: Path,
    output_path: Path,
    *,
    steps: int = 500,
    trials: int = 5,
    render_every: int = 2,
    width: int = 640,
    height: int = 480,
    vx: float = 0.8,
    vy: float = 0.0,
    yaw: float = 0.0,
    skill: str | None = None,
    terrain_category: str | None = None,
    terrain_difficulty: float | None = None,
    friction: float | None = None,
    push_step: int | None = None,
    push_vx: float = 0.0,
    push_vy: float = 0.0,
    seed: int = 0,
) -> Path:
    import jax
    import jax.numpy as jp
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from src.envs.g1_custom_terrain_wrapper import CustomTerrainConfig, G1CustomTerrainWrapper
    from src.envs.g1_multiskill_env import G1MultiSkillFlatWrapper, MultiSkillConfig, SKILL_NAMES
    from src.envs.g1_robustness import (
        G1RobustnessWrapper,
        RobustnessConfig,
        apply_fixed_floor_friction,
    )

    cfg_path = run_dir / "resolved_config.json"
    params_path = run_dir / "m1_final_params"
    if not params_path.exists():
        raise FileNotFoundError(f"Missing trained params: {params_path}")

    meta = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    env_name = meta.get("env_info", {}).get("env_name", "G1JoystickFlatTerrain")
    nf = meta.get("network_factory", {})
    policy_layers = tuple(nf.get("policy_hidden_layer_sizes", [512, 256, 128]))
    value_layers = tuple(nf.get("value_hidden_layer_sizes", [512, 256, 128]))
    policy_obs_key = nf.get("policy_obs_key", "state")
    value_obs_key = nf.get("value_obs_key", "privileged_state")
    normalize_obs = meta.get("ppo_params", {}).get("normalize_observations", True)
    ms_meta = meta.get("multiskill", {})
    is_multiskill = bool(ms_meta.get("enabled", False))
    ct_meta = dict(meta.get("custom_terrain", {}))
    if terrain_category is not None:
        ct_meta["enabled"] = terrain_category != "flat"
        ct_meta["category"] = terrain_category
    if terrain_difficulty is not None:
        ct_meta["difficulty"] = float(terrain_difficulty)
    use_custom_terrain = bool(ct_meta.get("enabled", False))
    if use_custom_terrain and env_name == "G1JoystickFlatTerrain":
        env_name = "G1JoystickRoughTerrain"

    loader = _resolve_loader()
    env = loader.load(env_name)
    if use_custom_terrain:
        env = G1CustomTerrainWrapper(env, config=CustomTerrainConfig.from_dict(ct_meta))
        # Enhance lighting, floor contrast, and camera distance so non-flat terrains
        # (slopes, hills, stairs, obstacles) render brightly with clear 3D depth instead of dark soil.
        mj_m = env.mj_model
        if mj_m.nlight > 0:
            mj_m.light_type[0] = 0  # Directional sunlight (lights entire 32m x 32m arena evenly at any height)
            mj_m.light_dir[0] = [-0.35, 0.25, -0.90]
            mj_m.light_ambient[0] = [0.35, 0.35, 0.35]
            mj_m.light_diffuse[0] = [0.95, 0.95, 0.95]
            mj_m.light_specular[0] = [0.25, 0.25, 0.25]
        floor_id = mj_m.geom("floor").id
        mid = int(mj_m.geom_matid[floor_id])
        if mid >= 0:
            mj_m.mat_texid[mid, :] = -1  # Remove dark brown rough-soil texture
            mj_m.mat_rgba[mid] = [0.74, 0.80, 0.86, 1.0]  # Crisp light slate-blue for clear 3D shadows
            mj_m.mat_reflectance[mid] = 0.05
        else:
            mj_m.geom_rgba[floor_id] = [0.74, 0.80, 0.86, 1.0]
        for ci in range(mj_m.ncam):
            if mj_m.camera(ci).name == "track":
                mj_m.cam_pos[ci] = [2.9, -2.1, 0.90]
    if friction is not None:
        apply_fixed_floor_friction(env.unwrapped if hasattr(env, "unwrapped") else env, friction)
        print(f"[+] Fixed floor friction applied for demo: mu = {friction:.2f}")
    if push_step is not None:
        rob_cfg = RobustnessConfig(
            push_enabled=False,
            scripted_push_step=int(push_step),
            scripted_push_vel_xy=(float(push_vx), float(push_vy)),
        )
        env = G1RobustnessWrapper(env, config=rob_cfg)
        print(f"[+] Scripted push enabled: step={push_step}, dvel=({push_vx:.2f}, {push_vy:.2f}) m/s")
    if is_multiskill:
        ms_cfg = MultiSkillConfig.from_dict(ms_meta)
        if skill is not None:
            if skill not in SKILL_NAMES:
                raise ValueError(f"Unknown skill '{skill}'. Expected one of {SKILL_NAMES}")
            ms_cfg.fixed_skill_id = SKILL_NAMES.index(skill)
        else:
            ms_cfg.fixed_skill_id = 0
        env = G1MultiSkillFlatWrapper(env, config=ms_cfg)
    ctrl_dt = float(getattr(env, "dt", 0.02))

    preprocess_fn = running_statistics.normalize if normalize_obs else (lambda x, _: x)
    ppo_network = ppo_networks.make_ppo_networks(
        observation_size=env.observation_size,
        action_size=env.action_size,
        preprocess_observations_fn=preprocess_fn,
        policy_hidden_layer_sizes=policy_layers,
        value_hidden_layer_sizes=value_layers,
        policy_obs_key=policy_obs_key,
        value_obs_key=value_obs_key,
    )
    make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
    params = brax_model.load_params(str(params_path))
    inference_fn = jax.jit(make_inference_fn(params, deterministic=True))

    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)
    command = jp.array([vx, vy, yaw], dtype=jp.float32)

    print(f"[+] Loaded {env_name} + M1 params from {params_path}")
    print(f"[+] Rolling out {trials} trial(s) x {steps} steps (cmd=[{vx}, {vy}, {yaw}])...")

    best_rollout = None
    best_len = -1
    best_reward = -1e9

    for t in range(trials):
        rng = jax.random.PRNGKey(seed + t)
        rng, reset_rng = jax.random.split(rng)
        state = jit_reset(reset_rng)
        if isinstance(state.info, dict):
            if "command" in state.info:
                state.info["command"] = command
            if "skill_command" in state.info:
                state.info["skill_command"] = command

        rollout = [state]
        total_reward = 0.0
        alive_steps = 0

        for _ in range(steps):
            rng, act_rng = jax.random.split(rng)
            action, _ = inference_fn(state.obs, act_rng)
            state = jit_step(state, action)
            if isinstance(state.info, dict):
                if "command" in state.info:
                    state.info["command"] = command
                if "skill_command" in state.info:
                    state.info["skill_command"] = command
            rollout.append(state)
            total_reward += float(state.reward)
            alive_steps += 1
            if float(state.done) > 0.5:
                break

        print(f"    Trial {t + 1}/{trials}: survived {alive_steps}/{steps} steps ({alive_steps * ctrl_dt:.2f}s) | reward = {total_reward:.2f}")
        if alive_steps > best_len or (alive_steps == best_len and total_reward > best_reward):
            best_len = alive_steps
            best_reward = total_reward
            best_rollout = rollout

    subsampled = best_rollout[::render_every]
    render_fps = max(1, int(round(1.0 / (ctrl_dt * render_every))))
    print(f"[+] Rendering best trial ({best_len} steps, {len(subsampled)} frames @ {render_fps} fps)...")

    try:
        frames = env.render(subsampled, camera="track", width=width, height=height)
    except Exception:
        frames = env.render(subsampled, width=width, height=height)

    _save_video(frames, output_path, fps=render_fps)
    print(f"[✓] Demo video saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Render MuJoCo Playground demo video for M1 policy")
    parser.add_argument("--run-dir", type=str, default="results/m1_flat_seed42")
    parser.add_argument("--output", type=str, default="results/m1_flat_seed42/m1_demo.mp4")
    parser.add_argument("--steps", type=int, default=500, help="Max rollout steps (500 = 10s @ 50Hz)")
    parser.add_argument("--trials", type=int, default=5, help="Number of trials to pick the best rollout")
    parser.add_argument("--render-every", type=int, default=2, help="Subsample factor (2 => 25 fps)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--vx", type=float, default=0.8, help="Forward command velocity (m/s)")
    parser.add_argument("--vy", type=float, default=0.0, help="Lateral command velocity (m/s)")
    parser.add_argument("--yaw", type=float, default=0.0, help="Yaw rate command (rad/s)")
    parser.add_argument(
        "--skill",
        type=str,
        default=None,
        choices=["walk_run", "jump", "hop_left", "hop_right"],
        help="Skill mode to render for Multi-Skill policies",
    )
    parser.add_argument(
        "--terrain-category",
        type=str,
        default=None,
        choices=["flat", "gentle_slopes", "rolling_hills", "rough_terrain", "steep_slopes_obstacles", "mixed_terrains"],
        help="Optional procedural terrain override for rendering",
    )
    parser.add_argument(
        "--terrain-difficulty",
        type=float,
        default=None,
        help="Optional terrain difficulty override in [0, 1]",
    )
    parser.add_argument("--friction", type=float, default=None, help="Fixed floor friction mu (e.g. 0.18 for icy floor)")
    parser.add_argument("--push-step", type=int, default=None, help="Timestep to apply scripted push (e.g. 150 = 3.0s)")
    parser.add_argument("--push-vx", type=float, default=0.0, help="Scripted push delta vx (m/s)")
    parser.add_argument("--push-vy", type=float, default=0.0, help="Scripted push delta vy (m/s)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    render_demo(
        Path(args.run_dir),
        Path(args.output),
        steps=args.steps,
        trials=args.trials,
        render_every=args.render_every,
        width=args.width,
        height=args.height,
        vx=args.vx,
        vy=args.vy,
        yaw=args.yaw,
        skill=args.skill,
        terrain_category=args.terrain_category,
        terrain_difficulty=args.terrain_difficulty,
        friction=args.friction,
        push_step=args.push_step,
        push_vx=args.push_vx,
        push_vy=args.push_vy,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
