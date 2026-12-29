#!/usr/bin/env python3
"""Render MP4 videos of a periodic_v3 checkpoint on each category of the repository terrain.

For every terrain category (configs/terrain.yaml, the existing terrain, not rebuilt) it
rolls out a few fixed commands with the deterministic policy, starting at the same spot
as scripts/eval_v3_terrain.py (x = 20 m, facing +x / uphill), renders a tracking side
camera and writes <out>/<category>.mp4. It also writes <out>/all_terrains.mp4.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_v3_terrain import CASES  # noqa: E402

DEFAULT_CASES = ['stand', 'fwd0p5', 'fwd1p0', 'left0p3', 'run2p0', 'hop_r']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--stage', type=Path, default=ROOT / 'configs/stages/periodic_v3_S4.json')
    p.add_argument('--terrain-config', type=Path, default=ROOT / 'configs/terrain.yaml')
    p.add_argument('--difficulty', type=float, default=0.5)
    p.add_argument('--categories', nargs='*')
    p.add_argument('--cases', nargs='*', default=DEFAULT_CASES)
    p.add_argument('--seconds', type=float, default=6.0)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=400)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()

    import jax
    import jax.numpy as jnp
    import mediapy
    import mujoco
    import numpy as np
    import yaml
    from PIL import Image, ImageDraw, ImageFont
    from src.envs.g1_v3 import V3Stage
    from src.envs.g1_v3_terrain import G1PeriodicV3Terrain
    from src.envs.m4_network import checkpoint_history, load_policy

    terrain_config = yaml.safe_load(a.terrain_config.read_text())
    stage = V3Stage.from_dict(json.loads(a.stage.read_text()))
    categories = a.categories or list(terrain_config['terrain']['stages'])
    policy = load_policy(a.checkpoint.resolve())
    history = checkpoint_history(a.checkpoint.resolve())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-Medium.ttf', 18)
    except OSError:
        font = ImageFont.load_default()

    renderer = data = model = None
    written = []
    for category in categories:
        frames = []
        for name in a.cases:
            cmd, mode, label = CASES[name]
            env = G1PeriodicV3Terrain(stage, terrain_config, a.difficulty, fixed_command=cmd,
                                      fixed_mode=mode, eval_category=category, history=history)
            steps = int(round(a.seconds / env.dt))

            def rollout(rng, env=env, steps=steps):
                state = env.reset(rng)

                def step(carry, _):
                    s, alive = carry
                    act, _ = policy(s.obs, rng)
                    n = env.step(s, act)
                    alive = alive & ~n.done.astype(bool)
                    return (n, alive), (n.data.qpos, alive, env.get_local_linvel(n.data, 'pelvis')[:2])

                _, out = jax.lax.scan(step, (state, jnp.bool_(True)), None, length=steps)
                return out

            qpos, alive, vel = jax.device_get(jax.jit(rollout)(jax.random.PRNGKey(7)))
            if renderer is None:  # all envs share the same terrain model
                model = env.mj_model
                renderer = mujoco.Renderer(model, a.height, a.width)
                data = mujoco.MjData(model)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.distance, cam.elevation = 3.4, -14.0
            fell_at = int(np.argmin(alive)) if not alive.all() else None
            w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
            yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            cam_yaw, cam_z = np.empty_like(yaw), np.empty_like(yaw)  # smoothed, so the view does not jitter
            cam_yaw[0], cam_z[0] = yaw[0], qpos[0, 2]
            for i in range(1, len(yaw)):
                cam_yaw[i] = cam_yaw[i - 1] + 0.03 * (yaw[i] - cam_yaw[i - 1])
                cam_z[i] = cam_z[i - 1] + 0.05 * (qpos[i, 2] - cam_z[i - 1])
            for t in range(len(qpos)):
                data.qpos[:] = qpos[t]
                mujoco.mj_forward(model, data)
                cam.lookat[:] = [data.qpos[0], data.qpos[1], cam_z[t]]
                cam.azimuth = np.degrees(cam_yaw[t]) + 90.0  # camera on the robot's right side
                renderer.update_scene(data, camera=cam)
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                v = np.linalg.norm(vel[max(0, t - 49):t + 1].mean(axis=0))
                status = '  FELL' if fell_at is not None and t >= fell_at else ''
                draw.rectangle([0, 0, a.width, 28], fill=(0, 0, 0))
                draw.text((8, 4), f'{category}  |  {label}  |  {v:.2f} m/s  |  t={t * env.dt:4.1f}s{status}',
                          fill=(255, 255, 255), font=font)
                frames.append(np.asarray(img))
            print(f'{category}/{name}: fell at {fell_at}', flush=True)
        out = a.out_dir / f'{category}.mp4'
        mediapy.write_video(str(out), frames, fps=int(round(1 / env.dt)))
        written.append(out)
        print(f'wrote {out} ({len(frames)} frames)', flush=True)

    listing = a.out_dir / 'list.txt'
    listing.write_text(''.join(f"file '{f.resolve()}'\n" for f in written))
    combined = a.out_dir / 'all_terrains.mp4'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(listing),
                    '-c', 'copy', str(combined)], check=True)
    listing.unlink()
    print(f'wrote {combined}', flush=True)


if __name__ == '__main__':
    main()
