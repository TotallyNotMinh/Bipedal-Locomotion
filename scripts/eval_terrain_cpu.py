"""Zero-shot terrain evaluation of a trained M4 policy with CPU MuJoCo (no GPU needed).

The policy is run on heightfields produced by the project's TerrainGenerator, using exactly the
training-time robot model (scene_mjx G1 + the gain/armature/friction overrides applied by
M4G1MJXEnv), the same 50 Hz / 10-substep control loop, the same observation builder
(M4G1MJXEnv._get_obs, incl. obs scaling, gait clock and heading command) and the same
action -> PD-target mapping (M4G1MJXEnv._action_to_ctrl, incl. the kinematic reference).
Only the ground differs: the flat plane is replaced by an hfield and every
"<pair ... geom2='floor'>" contact pair is redirected to it.

Notes
-----
* MuJoCo hfields store ROWS along y and COLUMNS along x, so heights[ix, iy] is written transposed.
  (scripts/view_terrain_mujoco.py and src/envs/terrain_utils.py pass it untransposed, which turns
  "uphill along +x" into "uphill along +y".)
* Falls are detected with the training thresholds, but pelvis height is measured relative to the
  terrain directly below the pelvis.

Usage
-----
    python scripts/eval_terrain_cpu.py --checkpoint results/.../checkpoint_best.pkl \
        --difficulties 0.0 0.5 1.0 --episodes 3 --seconds 20 --video results/terrain_eval/montage.mp4
"""

import argparse
import dataclasses
import json
import os
import pickle
import re
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig, _find_g1_xml  # noqa: E402
from src.envs.terrain import TerrainGenerator  # noqa: E402
from src.models import HistoryEncoderConfig, M4ActorCritic  # noqa: E402

CATEGORIES = ["flat", "gentle_slopes", "rolling_hills", "rough_terrain", "steep_slopes_obstacles"]
# Spawn x (arena metres): steep_slopes_obstacles places its obstacle boxes only at x > 14 m.
SPAWN_X = {"steep_slopes_obstacles": 12.5}
DEFAULT_SPAWN_X = 8.0
HOME_Z = 0.783675


# ---------------------------------------------------------------------------
# Policy / env helpers
# ---------------------------------------------------------------------------

def load_policy(ckpt_path: Path):
    with open(ckpt_path, "rb") as f:
        ckpt = pickle.load(f)
    cfg = ckpt["config"]
    fields = {f.name for f in dataclasses.fields(M4MJXConfig)}
    env_cfg = M4MJXConfig(**{k: v for k, v in (ckpt.get("env_config") or {}).items() if k in fields})
    # The flat MJX env is only used for its constants/helpers; this script builds its own hfield scene.
    env_cfg = env_cfg.replace(terrain_category="flat", terrain_categories=())
    model = M4ActorCritic(
        architecture=cfg.get("encoder_architecture", "mlp"),
        config=HistoryEncoderConfig(embedding_dim=cfg.get("embedding_dim", 64)),
        action_dim=cfg.get("action_dim", 23),
        init_std=cfg.get("init_std", 0.35),
        share_feature_extractor=cfg.get("share_feature_extractor", True),
    )
    params = ckpt["params"]
    policy = jax.jit(lambda o, oh, ah: model.apply({"params": params}, (o[None], (oh[None], ah[None])))[0][0])
    return policy, env_cfg, ckpt


def build_terrain_model(env: M4G1MJXEnv, heights: np.ndarray, hs: float, ix0: int, iy0: int):
    """Returns (MjModel, hmin) with the flat floor replaced by an hfield covering `heights`.

    heights[ix, iy] (x forward). World coordinates == arena coordinates.
    """
    nx, ny = heights.shape
    hmin, hmax = float(heights.min()), float(heights.max())
    elev = max(hmax - hmin, 1e-3)
    half_x, half_y = (nx - 1) * hs / 2.0, (ny - 1) * hs / 2.0
    cx, cy = (ix0 + (nx - 1) / 2.0) * hs, (iy0 + (ny - 1) / 2.0) * hs

    scene_path = Path(env.xml_path)
    xml = scene_path.read_text()
    floor_re = re.compile(r'<geom name="floor"[^>]*/>')
    assert floor_re.search(xml), "floor geom not found in scene"
    xml = floor_re.sub(
        f'<geom name="terrain" type="hfield" hfield="terrain" pos="{cx:.4f} {cy:.4f} {hmin:.4f}" '
        f'material="groundplane"/>',
        xml,
    )
    xml = xml.replace('geom2="floor"', 'geom2="terrain"')
    xml = xml.replace(
        "</asset>",
        f'  <hfield name="terrain" nrow="{ny}" ncol="{nx}" size="{half_x:.4f} {half_y:.4f} {elev:.4f} 0.5"/>\n  </asset>',
        1,
    )
    tmp = scene_path.parent / f"_terrain_eval_scene_{os.getpid()}.xml"  # unique: evals run in parallel
    tmp.write_text(xml)
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)

    # hfield data: rows along y, columns along x
    m.hfield_data[:] = ((heights - hmin) / elev).T.astype(np.float32).ravel()

    # Same physics overrides as M4G1MJXEnv.__init__
    ref = mujoco.MjModel.from_xml_path(str(_find_g1_xml("scene.xml")))
    m.opt.timestep = ref.opt.timestep
    m.actuator_gainprm[:] = ref.actuator_gainprm[:]
    m.actuator_biasprm[:] = ref.actuator_biasprm[:]
    m.dof_armature[:] = ref.dof_armature[:]
    m.dof_frictionloss[:] = ref.dof_frictionloss[:]
    return m


def _view(d: mujoco.MjData):
    """Minimal duck-typed view of MjData for M4G1MJXEnv's (jnp) observation helpers."""
    return types.SimpleNamespace(xmat=d.xmat.reshape(-1, 3, 3), qpos=d.qpos, qvel=d.qvel, xpos=d.xpos)


# ---------------------------------------------------------------------------
# Episode rollout
# ---------------------------------------------------------------------------

def run_episode(policy, env: M4G1MJXEnv, m: mujoco.MjModel, height_at, spawn_xy, cmd_vx: float,
                n_steps: int, renderer: Optional[mujoco.Renderer] = None, cam=None, frame_every: int = 2,
                label: str = "") -> Dict:
    cfg = env.config
    d = mujoco.MjData(m)
    qpos = np.array(env.qpos_stand, dtype=np.float64)
    x0, y0 = spawn_xy
    # highest ground point under the feet footprint -> no initial penetration
    ground = max(height_at(x0 + dx, y0 + dy) for dx in (-0.15, 0.0, 0.2) for dy in (-0.2, 0.0, 0.2))
    qpos[0], qpos[1], qpos[2] = x0, y0, ground + HOME_Z + 0.005
    d.qpos[:] = qpos
    d.ctrl[:] = np.asarray(env.ctrl_stand)
    mujoco.mj_forward(m, d)
    z_start = height_at(x0, y0)

    cmd = jnp.array([cmd_vx, 0.0, 0.0], dtype=jnp.float32)
    cmd = env._heading_command(_view(d), cmd)
    obs = np.asarray(env._get_obs(_view(d), cmd, step_count=jnp.array(0, dtype=jnp.int32)))
    K = cfg.history_length
    obs_hist = np.zeros((K, cfg.obs_dim), np.float32)
    obs_hist[-1] = obs
    act_hist = np.zeros((K, cfg.action_dim), np.float32)

    frames: List[np.ndarray] = []
    term, steps = "horizon_reached", 0
    for t in range(n_steps):
        action = np.asarray(policy(jnp.asarray(obs), jnp.asarray(obs_hist), jnp.asarray(act_hist)))
        phi = np.mod(t * cfg.control_dt * cfg.gait_frequency, 1.0)
        d.ctrl[:] = np.asarray(env._action_to_ctrl(jnp.asarray(action), phi=jnp.float32(phi)))
        for _ in range(cfg.substeps):
            mujoco.mj_step(m, d)
        steps = t + 1
        cmd = env._heading_command(_view(d), cmd)
        obs = np.asarray(env._get_obs(_view(d), cmd, step_count=jnp.array(steps, dtype=jnp.int32)))
        obs_hist = np.concatenate([obs_hist[1:], obs[None]], axis=0)
        act_hist = np.concatenate([act_hist[1:], action[None].astype(np.float32)], axis=0)

        if renderer is not None and t % frame_every == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(_annotate(renderer.render(), label, t, d, x0, height_at))

        pz = d.xpos[env.pelvis_body_id, 2] - height_at(d.qpos[0], d.qpos[1])
        gz = d.xmat[env.pelvis_body_id].reshape(3, 3)[2, 2]
        if not np.all(np.isfinite(d.qpos)):
            term = "numerical_instability"; break
        if pz < cfg.fall_height_threshold:
            term = "fall_height"; break
        if gz < cfg.tilt_gravity_threshold:
            term = "excessive_tilt"; break

    r = d.xmat[env.pelvis_body_id].reshape(3, 3)
    return {
        "steps": steps,
        "duration_s": round(steps * cfg.control_dt, 2),
        "fell": term != "horizon_reached",
        "term_reason": term,
        "fwd_dist_m": round(float(d.qpos[0] - x0), 3),
        "lateral_drift_m": round(float(d.qpos[1] - y0), 3),
        "mean_fwd_vel_mps": round(float(d.qpos[0] - x0) / max(steps * cfg.control_dt, 1e-6), 3),
        "height_gain_m": round(float(height_at(d.qpos[0], d.qpos[1]) - z_start), 3),
        "final_yaw_deg": round(float(np.degrees(np.arctan2(r[1, 0], r[0, 0]))), 1),
        "frames": frames,
    }


def _annotate(img: np.ndarray, label: str, t: int, d: mujoco.MjData, x0: float, height_at) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return img
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    txt = f"{label}   t={t * 0.02:5.2f}s   dist={d.qpos[0] - x0:5.2f} m   climb={height_at(d.qpos[0], d.qpos[1]) - height_at(x0, d.qpos[1]):+.2f} m"
    dr.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
    dr.text((8, 6), txt, fill=(255, 255, 255))
    return np.asarray(im)


def write_video(frames: List[np.ndarray], path: Path, fps: int = 25):
    import imageio_ffmpeg
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "veryfast", "-crf", "23", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f[:, :, :3]).tobytes())
    p.stdin.close()
    p.wait()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Zero-shot terrain evaluation (CPU MuJoCo)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--terrain-config", default=str(ROOT / "configs" / "terrain.yaml"))
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--difficulties", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42, help="terrain seed (42 = the training terrain)")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--cmd-vx", type=float, default=None, help="default: middle of the training range")
    ap.add_argument("--video", default=None, help="montage mp4 (first episode of each terrain/difficulty)")
    ap.add_argument("--video-difficulties", nargs="+", type=float, default=None)
    ap.add_argument("--out", default=None, help="results json")
    args = ap.parse_args()

    policy, env_cfg, ckpt = load_policy(Path(args.checkpoint))
    env = M4G1MJXEnv(env_cfg)  # flat MJX env: used only for its model constants and helper functions
    cmd_vx = args.cmd_vx if args.cmd_vx is not None else 0.5 * (env_cfg.command_vx_min + env_cfg.command_vx_max)
    n_steps = int(round(args.seconds / env_cfg.control_dt))
    gen = TerrainGenerator(yaml.safe_load(open(args.terrain_config)))
    hs = gen.horizontal_scale
    vid_diffs = set(args.video_difficulties or args.difficulties)

    results, montage = [], []
    print(f"Checkpoint: {args.checkpoint} (iter {ckpt.get('iteration')}) | cmd {cmd_vx:.3f} m/s | {args.seconds:.0f} s episodes")
    for cat in args.categories:
        for diff in args.difficulties:
            arena = gen.generate(category=cat, difficulty=diff, seed=args.seed)
            sx = SPAWN_X.get(cat, DEFAULT_SPAWN_X)
            cy = arena.size_y / 2.0
            reach = cmd_vx * args.seconds * 1.6 + 4.0
            ix0, ix1 = int((sx - 3.0) / hs), int(min(arena.size_x, sx + reach) / hs)
            iy0, iy1 = int((cy - 7.0) / hs), int((cy + 7.0) / hs)
            H = arena.heights[ix0:ix1, iy0:iy1]
            m = build_terrain_model(env, H, hs, ix0, iy0)

            def height_at(x, y, H=H, ix0=ix0, iy0=iy0):
                i = int(np.clip(round(x / hs) - ix0, 0, H.shape[0] - 1))
                j = int(np.clip(round(y / hs) - iy0, 0, H.shape[1] - 1))
                return float(H[i, j])

            if env.config.height_scan:
                # Height-scan policies (Experiment J) read the terrain of THIS scene (arena coordinates).
                Hj = jnp.asarray(H, dtype=jnp.float32)

                def _scan_ground(x, y, Hj=Hj, ix0=ix0, iy0=iy0):
                    i = jnp.clip(jnp.round(x / hs).astype(jnp.int32) - ix0, 0, Hj.shape[0] - 1)
                    j = jnp.clip(jnp.round(y / hs).astype(jnp.int32) - iy0, 0, Hj.shape[1] - 1)
                    return Hj[i, j]
                env.scan_ground_fn = _scan_ground

            want_video = args.video is not None and diff in vid_diffs
            renderer, cam = None, None
            if want_video:
                renderer = mujoco.Renderer(m, height=360, width=640)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                cam.trackbodyid = env.pelvis_body_id
                cam.distance, cam.azimuth, cam.elevation = 3.2, 120.0, -18.0

            eps = []
            for e in range(args.episodes):
                spawn = (sx, cy + (e - (args.episodes - 1) / 2.0) * 1.5)
                t0 = time.time()
                r = run_episode(policy, env, m, height_at, spawn, cmd_vx, n_steps,
                                renderer=renderer if e == 0 else None, cam=cam,
                                label=f"{cat}  d={diff:.1f}")
                frames = r.pop("frames")
                if frames:
                    montage.extend(frames)
                r["wall_s"] = round(time.time() - t0, 1)
                eps.append(r)
            if renderer is not None:
                renderer.close()
            agg = {
                "category": cat,
                "difficulty": diff,
                "episodes": len(eps),
                "falls": int(sum(e["fell"] for e in eps)),
                "mean_duration_s": round(float(np.mean([e["duration_s"] for e in eps])), 2),
                "mean_fwd_dist_m": round(float(np.mean([e["fwd_dist_m"] for e in eps])), 2),
                "mean_height_gain_m": round(float(np.mean([e["height_gain_m"] for e in eps])), 2),
                "mean_abs_yaw_deg": round(float(np.mean([abs(e["final_yaw_deg"]) for e in eps])), 1),
                "terrain_height_range_m": round(float(H.max() - H.min()), 3),
                "episodes_detail": eps,
            }
            results.append(agg)
            print(f"  {cat:24s} d={diff:.1f} | falls {agg['falls']}/{len(eps)} | dur {agg['mean_duration_s']:5.1f}s | "
                  f"dist {agg['mean_fwd_dist_m']:5.2f} m | climb {agg['mean_height_gain_m']:+.2f} m | "
                  f"|yaw| {agg['mean_abs_yaw_deg']:4.1f} deg | reasons {[e['term_reason'] for e in eps]}", flush=True)

    out = {"checkpoint": str(args.checkpoint), "iteration": ckpt.get("iteration"), "cmd_vx": cmd_vx,
           "seconds": args.seconds, "seed": args.seed, "mujoco": mujoco.__version__, "jax": jax.__version__,
           "results": results}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
    if args.video and montage:
        write_video(montage, Path(args.video))
        print(f"[✓] Video: {args.video} ({len(montage)} frames)")


if __name__ == "__main__":
    main()
