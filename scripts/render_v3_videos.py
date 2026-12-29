#!/usr/bin/env python3
"""Render MP4 videos of periodic_v3 checkpoints, one per curriculum block.

For every <run>/S<k>_blockNN/train/checkpoints/<latest> it rolls out the stage's
gate commands (deterministic policy, one env, N seconds each), renders a
side-tracking camera with MuJoCo and writes <out>/S<k>_blockNN.mp4 with a text
label per clip. It also concatenates each stage's blocks into <out>/S<k>_all.mp4.
Aborted/aside block directories (names with a suffix) are skipped.

The rollout is jitted once per command case with the policy parameters as an
argument, so all checkpoints reuse the same compiled function.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# (name, command, mode, label)
STAGE_CASES = {
    'S1': [('stand', (0, 0, 0), None, 'stand'), ('fwd0p5', (0.5, 0, 0), None, 'walk 0.5 m/s')],
    'S2': [('fwd1p0', (1.0, 0, 0), None, 'walk 1.0 m/s'), ('back0p4', (-0.4, 0, 0), None, 'back 0.4 m/s'),
           ('left0p3', (0, 0.3, 0), None, 'sideways 0.3 m/s'), ('turn', (0.3, 0, 0.5), None, 'turn 0.5 rad/s')],
    'S3': [('run2p0', (2.0, 0, 0), None, 'run 2.0 m/s'), ('fwd1p0', (1.0, 0, 0), None, 'walk 1.0 m/s')],
    'S4': [('stand_l', (0, 0, 0), 'stand_left', 'stand on left foot'),
           ('hop_l', (0, 0, 0), 'hop_left', 'hop on left foot'),
           ('hop_r', (0, 0, 0), 'hop_right', 'hop on right foot'),
           ('run2p0', (2.0, 0, 0), None, 'run 2.0 m/s')],
}
BLOCK_RE = re.compile(r'^(S\d)_block(\d\d)$')


def latest_checkpoint(train_dir):
    cks = sorted(p for p in (train_dir / 'checkpoints').glob('[0-9]*') if p.is_dir())
    return cks[-1] if cks else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--stages', nargs='*', default=list(STAGE_CASES))
    p.add_argument('--blocks', nargs='*', help='Only these block dir names, e.g. S2_block10')
    p.add_argument('--seconds', type=float, default=6.0)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=400)
    p.add_argument('--skip-existing', action='store_true')
    p.add_argument('--command', type=float, nargs=3, metavar=('VX', 'VY', 'YAW'),
                   help='Render only this command (m/s, m/s, rad/s) instead of the stage gate cases, '
                        'e.g. --command -0.8 0 0 for backward 0.8 m/s')
    p.add_argument('--mode', choices=['hop'], help='Gait mode for --command (default: from speed)')
    p.add_argument('--suffix', default='', help='Appended to output file names, e.g. _back0p8')
    a = p.parse_args()
    if a.command:
        vx, vy, wz = a.command
        case = ('custom', tuple(a.command), a.mode, f'cmd vx={vx:+.2f} vy={vy:+.2f} yaw={wz:+.2f}')
        for k in STAGE_CASES:
            STAGE_CASES[k] = [case]

    import jax
    import jax.numpy as jnp
    import mediapy
    import mujoco
    import numpy as np
    from brax.training.agents.ppo import checkpoint, networks as ppo_networks
    from PIL import Image, ImageDraw, ImageFont
    from src.envs.g1_v3 import G1PeriodicV3, V3Stage
    from src.envs.m4_network import checkpoint_history, network_factory

    blocks = {}
    for d in sorted(a.run_dir.resolve().iterdir()):
        m = BLOCK_RE.match(d.name)
        if m and m.group(1) in a.stages and (not a.blocks or d.name in a.blocks):
            ck = latest_checkpoint(d / 'train')
            if ck is not None:
                blocks.setdefault(m.group(1), []).append((d.name, ck))
    if not blocks:
        raise SystemExit('No checkpoints found')
    a.out_dir.mkdir(parents=True, exist_ok=True)

    first = next(iter(blocks.values()))[0][1]
    config = checkpoint.load_config(first)
    network = checkpoint._get_ppo_network(config, network_factory(config))
    history = checkpoint_history(first)
    make_policy = ppo_networks.make_inference_fn(network)
    # Older checkpoints (e.g. S1-S3, pre-v3.7: state 103 / privileged 221) see a prefix of the
    # current observation: v3.7 only appended single-leg flags, which are 0 outside those modes.
    obs_dims = {k: int(v['shape'][0]) for k, v in dict(config['observation_size']).items()}

    def fit_obs(obs):
        return {k: obs[k][..., :n] for k, n in obs_dims.items() if k in obs}
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-Medium.ttf', 18)
    except OSError:
        font = ImageFont.load_default()

    rollouts = {}  # (stage, case) -> (env, jitted fn)

    def get_rollout(stage_id, name, cmd, mode):
        key = (stage_id, name)
        if key not in rollouts:
            stage = V3Stage.from_dict(json.loads((ROOT / f'configs/stages/periodic_v3_{stage_id}.json').read_text()))
            env = G1PeriodicV3(stage, fixed_command=cmd, fixed_mode=mode, history=history)
            steps = int(round(a.seconds / env.dt))

            def rollout(params, rng):
                policy = make_policy(params, deterministic=True)
                state = env.reset(rng)

                def step(carry, _):
                    s, alive = carry
                    act, _ = policy(fit_obs(s.obs), rng)
                    n = env.step(s, act)
                    alive = alive & ~n.done.astype(bool)
                    return (n, alive), (n.data.qpos, alive, env.get_local_linvel(n.data, 'pelvis')[:2])

                _, out = jax.lax.scan(step, (state, jnp.bool_(True)), None, length=steps)
                return out

            rollouts[key] = (env, jax.jit(rollout))
        return rollouts[key]

    renderer = None
    for stage_id, items in blocks.items():
        stage_files = []
        for block_name, ck in items:
            out = a.out_dir / f'{block_name}{a.suffix}.mp4'
            stage_files.append(out)
            if a.skip_existing and out.exists():
                continue
            params = checkpoint.load(ck)
            frames = []
            for name, cmd, mode, label in STAGE_CASES[stage_id]:
                env, fn = get_rollout(stage_id, name, cmd, mode)
                qpos, alive, vel = jax.device_get(fn(params, jax.random.PRNGKey(7)))
                if renderer is None:
                    model = env.mj_model
                    renderer = mujoco.Renderer(model, a.height, a.width)
                    data = mujoco.MjData(model)
                    cam = mujoco.MjvCamera()
                    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, 90.0
                fell_at = int(np.argmin(alive)) if not alive.all() else None
                w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
                yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
                cam_yaw = np.empty_like(yaw)  # smoothed heading so the side view does not jitter
                cam_yaw[0] = yaw[0]
                for i in range(1, len(yaw)):
                    cam_yaw[i] = cam_yaw[i - 1] + 0.03 * (yaw[i] - cam_yaw[i - 1])
                for t in range(len(qpos)):
                    data.qpos[:] = qpos[t]
                    mujoco.mj_forward(model, data)
                    cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.75]
                    cam.azimuth = np.degrees(cam_yaw[t]) + 90.0  # camera on the robot's right side
                    renderer.update_scene(data, camera=cam)
                    img = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(img)
                    v = np.linalg.norm(vel[max(0, t - 49):t + 1].mean(axis=0))
                    status = '  FELL' if fell_at is not None and t >= fell_at else ''
                    draw.rectangle([0, 0, a.width, 28], fill=(0, 0, 0))
                    draw.text((8, 4), f'{block_name}  |  {label}  |  speed {v:.2f} m/s  |  t={t * env.dt:4.1f}s{status}',
                              fill=(255, 255, 255), font=font)
                    frames.append(np.asarray(img))
            mediapy.write_video(str(out), frames, fps=int(round(1 / env.dt)))
            print(f'wrote {out} ({len(frames)} frames)', flush=True)
        if len(stage_files) < 2:
            continue
        listing = a.out_dir / f'{stage_id}_list.txt'
        listing.write_text(''.join(f"file '{f.resolve()}'\n" for f in stage_files if f.exists()))
        combined = a.out_dir / f'{stage_id}_all{a.suffix}.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', str(listing),
                        '-c', 'copy', str(combined)], check=True)
        listing.unlink()
        print(f'wrote {combined}', flush=True)


if __name__ == '__main__':
    main()
