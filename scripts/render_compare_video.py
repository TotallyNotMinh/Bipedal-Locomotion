#!/usr/bin/env python3
"""Side-by-side MP4 of several checkpoints in the same evaluation scenario.

Every panel uses the same reset key, command and perturbation (src.envs.g1_v3.EVAL_SCENARIOS),
so the only difference is the policy, e.g. M1 vs M3 hit by the same side push:

  python scripts/render_compare_video.py --scenario push --command 1.0 0 0 \\
      --checkpoint runs/study/M1_s0/block02/train/checkpoints/000049152000 --label "M1 no history" \\
      --checkpoint runs/study/M3_s0/block02/train/checkpoints/000049152000 --label "M3 5-step history" \\
      --out runs/study/videos/push_walk1p0.mp4

Each checkpoint's history setting is read from its m1_config.json (two directories up).
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def recorded_history(checkpoint):
    path = checkpoint.parent.parent / 'm1_config.json'
    rec = json.loads(path.read_text()).get('history') if path.is_file() else None
    return rec or dict(steps=0, source='real')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path, action='append', required=True)
    p.add_argument('--label', action='append', help='One per --checkpoint (default: directory names)')
    p.add_argument('--scenario', default='push', choices=['nominal', 'low_friction', 'friction_switch', 'push'])
    p.add_argument('--push-vel', type=float, nargs=2, metavar=('VX', 'VY'), help='Override the push kick (m/s)')
    p.add_argument('--command', type=float, nargs=3, default=(1.0, 0., 0.), metavar=('VX', 'VY', 'YAW'))
    p.add_argument('--mode', choices=['stand', 'walk', 'run', 'hop', 'stand_left', 'stand_right', 'hop_left',
                                      'hop_right'])
    p.add_argument('--stage', type=Path, default=ROOT / 'configs/stages/periodic_v3_T_robust.json')
    p.add_argument('--seconds', type=float, default=10.0)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    labels = a.label or [c.parent.parent.parent.name for c in a.checkpoint]
    if len(labels) != len(a.checkpoint):
        p.error('give one --label per --checkpoint')

    import dataclasses
    import jax
    import jax.numpy as jnp
    import mediapy
    import mujoco
    import numpy as np
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    from PIL import Image, ImageDraw, ImageFont
    from src.envs.g1_v3 import EVAL_SCENARIOS, G1PeriodicV3, HistoryConfig, V3Stage

    stage = V3Stage.from_dict(json.loads(a.stage.read_text()))
    perturb = EVAL_SCENARIOS[a.scenario]
    if a.push_vel:
        perturb = dataclasses.replace(perturb, push_s=perturb.push_s or 5.0, push_vel=tuple(a.push_vel))
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-Medium.ttf', 18)
    except OSError:
        font = ImageFont.load_default()

    panels = []
    for ck, label in zip(a.checkpoint, labels):
        ck = ck.resolve()
        env = G1PeriodicV3(stage, fixed_command=tuple(a.command), fixed_mode=a.mode,
                           history=HistoryConfig(**recorded_history(ck)), perturbation=perturb)
        policy = ppo_checkpoint.load_policy(str(ck), deterministic=True)
        steps = int(round(a.seconds / env.dt))

        def rollout(rng, env=env, policy=policy):
            def step(carry, _):
                s, alive = carry
                act, _ = policy(s.obs, rng)
                n = env.step(s, act)
                alive = alive & ~n.done.astype(bool)
                return (n, alive), (n.data.qpos, alive, env.get_local_linvel(n.data, 'pelvis')[:2],
                                    n.metrics['v3/friction'])
            _, out = jax.lax.scan(step, (env.reset(rng), jnp.bool_(True)), None, length=steps)
            return out

        qpos, alive, vel, fric = jax.device_get(jax.jit(rollout)(jax.random.PRNGKey(a.seed)))
        panels.append((label, env, qpos, alive, vel, fric))
        print(f'{label}: survived {int(alive.sum())}/{steps} steps', flush=True)

    model = panels[0][1].mj_model
    renderer = mujoco.Renderer(model, a.height, a.width)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.4, -12.0
    dt = panels[0][1].dt
    push_t = perturb.push_s
    frames = []
    for t in range(len(panels[0][2])):
        row = []
        for label, env, qpos, alive, vel, fric in panels:
            q = qpos[t]
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            # Fixed world-frame camera behind-left of the start heading: pushes stay visible.
            cam.lookat[:] = [q[0], q[1], 0.75]
            w, x, y, z = qpos[0, 3:7]
            cam.azimuth = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) + 135.
            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            fell = not alive[t]
            speed = np.linalg.norm(vel[max(0, t - 49):t + 1].mean(axis=0))
            draw.rectangle([0, 0, a.width, 52], fill=(0, 0, 0))
            draw.text((8, 4), label + ('   FELL' if fell else ''), fill=(255, 120, 120) if fell else (255, 255, 255),
                      font=font)
            draw.text((8, 28), f't={t * dt:4.1f}s  speed {speed:.2f} m/s  friction {fric[t]:.2f}',
                      fill=(200, 200, 200), font=font)
            if push_t is not None and 0 <= t * dt - push_t < 0.6:
                draw.text((a.width - 90, 28), 'PUSH!', fill=(255, 200, 0), font=font)
            row.append(np.asarray(img))
        frames.append(np.concatenate(row, axis=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(str(a.out), frames, fps=int(round(1 / dt)))
    print(f'wrote {a.out} ({len(frames)} frames)')


if __name__ == '__main__':
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    main()
