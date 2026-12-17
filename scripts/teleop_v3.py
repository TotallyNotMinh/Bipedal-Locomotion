#!/usr/bin/env python3
"""Drive a periodic_v3 policy live with the keyboard in the MuJoCo viewer (presentation demo).

  Up / Down      forward speed +/- 0.1 m/s      (walk up to 1.4, run from 1.4 to 2.5)
  Left / Right   turn rate +/- 0.1 rad/s
  , / .          sideways speed +/- 0.1 m/s
  1 stand   2 walk/run   3 stand on left foot   4 stand on right foot
  5 hop on left foot    6 hop on right foot     7 two-foot hop
  0              zero the command
  Space          push the robot sideways (1 m/s)
  Backspace      reset the robot

  python scripts/teleop_v3.py --checkpoint <checkpoint_step_dir> [--record demo.mp4]

The command ramps like in training (V3Stage.linear_accel / yaw_accel). Single-leg
modes use the checkpoint's stage settings; S1-S3 policies were never trained on them.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT, KEY_BACKSPACE, KEY_SPACE = 265, 264, 263, 262, 259, 32
MODE_KEYS = {ord('1'): 'stand', ord('2'): 'walk', ord('3'): 'stand_left', ord('4'): 'stand_right',
             ord('5'): 'hop_left', ord('6'): 'hop_right', ord('7'): 'hop'}


class Controls:
    def __init__(self):
        self.lock = threading.Lock()
        self.command = [0., 0., 0.]
        self.mode = 'stand'
        self.push = False
        self.reset = False

    def key(self, keycode):
        with self.lock:
            c = self.command
            if keycode == KEY_UP:
                c[0] = min(c[0] + 0.1, 2.5)
            elif keycode == KEY_DOWN:
                c[0] = max(c[0] - 0.1, -1.0)
            elif keycode == KEY_LEFT:
                c[2] = min(c[2] + 0.1, 1.0)
            elif keycode == KEY_RIGHT:
                c[2] = max(c[2] - 0.1, -1.0)
            elif keycode == ord(','):
                c[1] = min(c[1] + 0.1, 0.5)
            elif keycode == ord('.'):
                c[1] = max(c[1] - 0.1, -0.5)
            elif keycode == ord('0'):
                self.command = [0., 0., 0.]
            elif keycode in MODE_KEYS:
                self.mode = MODE_KEYS[keycode]
                if self.mode == 'walk' and not any(self.command):
                    self.command = [0.5, 0., 0.]
                elif self.mode != 'walk':
                    self.command = [0., 0., 0.]
            elif keycode == KEY_SPACE:
                self.push = True
            elif keycode == KEY_BACKSPACE:
                self.reset = True
            else:
                return
            c = [round(x, 2) for x in self.command]
            self.command = c
            print(f'mode={self.mode:12s} command vx={c[0]:+.1f} vy={c[1]:+.1f} yaw={c[2]:+.1f}', flush=True)

    def take(self):
        with self.lock:
            out = (list(self.command), self.mode, self.push, self.reset)
            self.push = self.reset = False
            return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--stage', type=Path, help='Stage JSON (default: the one recorded with the checkpoint, else S4)')
    p.add_argument('--record', type=Path, help='Also write the session to this MP4')
    p.add_argument('--seconds', type=float, default=600., help='Stop after this long')
    a = p.parse_args()

    import jax
    import jax.numpy as jnp
    import mujoco
    import mujoco.viewer
    import numpy as np
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    from src.envs import periodic_v3_reward as v3
    from src.envs.g1_v3 import G1PeriodicV3, HistoryConfig, V3Stage

    ck = a.checkpoint.resolve()
    config_path = ck.parent.parent / 'm1_config.json'
    recorded = json.loads(config_path.read_text()) if config_path.is_file() else {}
    stage_path = a.stage or Path(recorded.get('v3_stage_path') or ROOT / 'configs/stages/periodic_v3_S4.json')
    if not stage_path.is_file():
        stage_path = ROOT / 'configs/stages/periodic_v3_S4.json'
    stage = V3Stage.from_dict(json.loads(stage_path.read_text()))
    env = G1PeriodicV3(stage, fixed_command=(0., 0., 0.),
                       history=HistoryConfig(**(recorded.get('history') or {})))
    policy = jax.jit(ppo_checkpoint.load_policy(str(ck), deterministic=True))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    modes = {'stand': (v3.MODE_STAND, (0., 0.)), 'walk': (v3.MODE_LOCO, (0., 0.)), 'hop': (v3.MODE_HOP, (0., 0.)),
             'stand_left': (v3.MODE_STAND1, (0., 1.)), 'stand_right': (v3.MODE_STAND1, (1., 0.)),
             'hop_left': (v3.MODE_HOP1, (0., 1.)), 'hop_right': (v3.MODE_HOP1, (1., 0.))}

    print('Compiling (first run takes a while)...', flush=True)
    key = jax.random.PRNGKey(0)
    state = reset(key)
    policy(state.obs, key)
    step(state, jnp.zeros(env.action_size))
    print(__doc__.split('\n\n')[1], flush=True)

    controls = Controls()
    model = env.mj_model
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 480, 720) if a.record else None
    frames = []
    with mujoco.viewer.launch_passive(model, data, key_callback=controls.key) as viewer:
        viewer.cam.distance, viewer.cam.elevation = 3.5, -15.
        start = time.monotonic()
        while viewer.is_running() and time.monotonic() - start < a.seconds:
            tick = time.monotonic()
            command, mode, push, do_reset = controls.take()
            if do_reset or bool(state.done):
                key, sub = jax.random.split(key)
                state = reset(sub)
            mode_id, lift = modes[mode]
            target = jnp.asarray(command if mode in ('walk', 'hop', 'hop_left', 'hop_right') else (0., 0., 0.),
                                 jnp.float32)
            if mode == 'walk' and not any(command):
                mode_id = v3.MODE_STAND
            info = {**state.info, 'v3_target': target, 'v3_mode': jnp.int32(mode_id),
                    'v3_lift': jnp.asarray(lift, jnp.float32), 'v3_timer': jnp.int32(2**30)}
            state = state.replace(info=info)
            if push:
                heading = np.asarray(state.data.xmat[env._pelvis_id, :2, 0])
                left = np.array([-heading[1], heading[0]]) / max(np.linalg.norm(heading), 1e-6)
                state = state.replace(data=state.data.replace(qvel=state.data.qvel.at[:2].add(jnp.asarray(left))))
            key, sub = jax.random.split(key)
            action, _ = policy(state.obs, sub)
            state = step(state, action)
            data.qpos[:] = np.asarray(state.data.qpos)
            mujoco.mj_forward(model, data)
            viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.75]
            viewer.sync()
            if renderer is not None:
                renderer.update_scene(data, camera=viewer.cam)
                frames.append(renderer.render())
            time.sleep(max(0., env.dt - (time.monotonic() - tick)))
    if renderer is not None and frames:
        import mediapy
        a.record.parent.mkdir(parents=True, exist_ok=True)
        mediapy.write_video(str(a.record), frames, fps=int(round(1 / env.dt)))
        print(f'wrote {a.record} ({len(frames)} frames)')


if __name__ == '__main__':
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    main()
