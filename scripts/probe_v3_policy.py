#!/usr/bin/env python3
"""Roll out a periodic_v3 checkpoint and audit reward terms + gait/posture.

For each command case it runs N parallel 20 s episodes with the deterministic
policy and reports: achieved velocity vs command, survival, per-term reward
contributions, gait timing (cadence, duty, double support, flight), clock
agreement, and posture/human-likeness indicators. Writes probe.json.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CASES = {
    'stand': ((0, 0, 0), None), 'fwd0p5': ((0.5, 0, 0), None), 'fwd1p0': ((1.0, 0, 0), None),
    'fwd1p4': ((1.4, 0, 0), None), 'back0p4': ((-0.4, 0, 0), None), 'left0p3': ((0, 0.3, 0), None),
    'right0p3': ((0, -0.3, 0), None), 'turn': ((0.3, 0, 0.5), None), 'yaw_only': ((0, 0, 0.6), None),
    'run1p5': ((1.5, 0, 0), None), 'run2p0': ((2.0, 0, 0), None),
    'hop0': ((0, 0, 0), 'hop'), 'hop0p4': ((0.4, 0, 0), 'hop'),
    'back0p6': ((-0.6, 0, 0), None), 'back0p8': ((-0.8, 0, 0), None), 'back1p0': ((-1.0, 0, 0), None),
    'back1p2': ((-1.2, 0, 0), None),
    'stand_l': ((0, 0, 0), 'stand_left'), 'stand_r': ((0, 0, 0), 'stand_right'),
    'hop_l': ((0, 0, 0), 'hop_left'), 'hop_r': ((0, 0, 0), 'hop_right'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--cases', nargs='*', default=list(CASES))
    p.add_argument('--envs', type=int, default=32)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dump', action='store_true', help='Also save raw arrays per case (npz)')
    a = p.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np
    from src.envs import periodic_v3_reward as v3
    from src.envs.g1_v3 import G1PeriodicV3, V3Stage
    from src.envs.m4_network import checkpoint_history, load_policy

    stage = V3Stage.from_dict(json.loads(a.stage.read_text()))
    policy = load_policy(a.checkpoint.resolve())
    history = checkpoint_history(a.checkpoint.resolve())
    report = dict(checkpoint=str(a.checkpoint.resolve()), stage=str(a.stage), cases={})

    for name in a.cases:
        cmd, mode = CASES[name]
        env = G1PeriodicV3(stage, fixed_command=cmd, fixed_mode=mode, history=history)
        ix = env._ix

        def rollout(key):
            state = env.reset(key)

            def step(carry, _):
                s, alive = carry
                act, _ = policy(s.obs, key)
                n = env.step(s, act)
                alive = alive & ~n.done.astype(bool)
                d = n.data
                q = d.qpos[7:]
                off = q - env._default_pose
                torso = d.xmat[env._torso_id]
                sched = v3.gait_schedule(n.info['command'], n.info['v3_mode'], env.gait)
                stance_p, _ = v3.clock(n.info['phase'], sched['duty'], sched['swing_peak'])
                rec = dict(
                    alive=alive, vel=env.get_local_linvel(d, 'pelvis')[:2],
                    yaw=env.get_gyro(d, 'pelvis')[2], contact=env._foot_contact(d).astype(jnp.float32),
                    stance_p=stance_p, height=env._pelvis_height(d),
                    pitch=jnp.arcsin(jnp.clip(-torso[2, 0], -1., 1.)),
                    roll=jnp.arcsin(jnp.clip(torso[2, 1], -1., 1.)),
                    knee=q[ix['knee']], hip_pitch=off[ix['hip_pitch']], hip_roll=off[ix['hip_roll']],
                    shoulder=off[ix['shoulder_pitch']], elbow=q[ix['elbow']], waist=off[ix['waist']],
                    clearance=env._sole_heights(d), action=act, reward=n.reward,
                    terms={k[7:]: v for k, v in n.metrics.items() if k.startswith('reward/')},
                    torque=jnp.abs(d.actuator_force) / env._torque_limit,
                    feet_y=jnp.dot(d.geom_xpos[env._feet_geom_id[0], :2] - d.geom_xpos[env._feet_geom_id[1], :2],
                                   jnp.array([-d.xmat[env._pelvis_id, 1, 0], d.xmat[env._pelvis_id, 0, 0]])))
                return (n, alive), rec

            _, recs = jax.lax.scan(step, (state, jnp.bool_(True)), None, length=a.steps)
            return recs

        keys = jax.random.split(jax.random.PRNGKey(2026), a.envs)
        r = jax.device_get(jax.jit(jax.vmap(rollout))(keys))
        alive = r['alive']  # (E, T)
        m = alive.astype(np.float64)
        settle = np.zeros_like(m)
        settle[:, 100:] = 1  # skip the first 2 s for steady-state statistics
        w = m * settle

        def mean(x):
            x = np.asarray(x, np.float64)
            ww = w.reshape(w.shape + (1,) * (x.ndim - 2))
            return (x * ww).sum(axis=(0, 1)) / max(ww.sum(axis=(0, 1)).max(), 1.0)

        contact = r['contact']
        both = contact.min(-1)
        none = 1 - contact.max(-1)
        touch = np.clip(np.diff(contact, axis=1), 0, None)  # touchdown events
        touch_rate = (touch * w[:, 1:, None]).sum() / max(w[:, 1:].sum(), 1) / 0.02 / 2  # per foot, Hz
        swing_clear = np.where(contact == 0, r['clearance'], np.nan)
        peak_clear = np.nanmax(np.where(w[..., None] > 0, swing_clear, np.nan), axis=1)
        agree = 1 - np.abs(contact - r['stance_p'])
        sh, hp = r['shoulder'], r['hip_pitch']

        def corr(x, y):
            sel = w.ravel() > 0
            x, y = x.ravel()[sel], y.ravel()[sel]
            if x.size < 2:
                return float('nan')
            return float(np.corrcoef(x, y)[0, 1]) if x.std() > 1e-6 and y.std() > 1e-6 else float('nan')

        T = a.steps

        def pct(x, q):
            x = np.asarray(x)[w > 0]
            return float(np.percentile(x, q)) if x.size else float('nan')
        lengths = alive.sum(1)
        terms = {k: float(mean(v)) for k, v in r['terms'].items()}
        top = sorted(terms.items(), key=lambda kv: -abs(kv[1]))
        vel = mean(r['vel'])
        res = dict(
            command=list(cmd), survival=float((lengths == T).mean()), median_steps=int(np.median(lengths)),
            achieved_vx=float(vel[0]), achieved_vy=float(vel[1]), achieved_yaw=float(mean(r['yaw'])),
            reward_per_step=float(mean(r['reward'])),
            cadence_hz_per_foot=float(touch_rate), double_support=float(mean(both)), flight=float(mean(none)),
            duty=[float(x) for x in mean(contact)], clock_agreement=float(mean(agree).mean()),
            peak_swing_clearance_m=float(np.nanmedian(peak_clear)),
            pelvis_height=float(mean(r['height'])), torso_pitch_deg=math.degrees(float(mean(r['pitch']))),
            torso_roll_deg=math.degrees(float(mean(r['roll']))),
            knee_mean=[float(x) for x in mean(r['knee'])],
            knee_range=pct(r['knee'], 95) - pct(r['knee'], 5),
            hip_pitch_range=pct(hp, 95) - pct(hp, 5),
            shoulder_range=pct(sh, 95) - pct(sh, 5),
            arm_leg_corr_contra=float(np.nanmean([corr(sh[..., 0], hp[..., 1]), corr(sh[..., 1], hp[..., 0])])),
            arm_leg_corr_ipsi=float(np.nanmean([corr(sh[..., 0], hp[..., 0]), corr(sh[..., 1], hp[..., 1])])),
            left_right_hip_corr=corr(hp[..., 0], hp[..., 1]),
            elbow_mean=[float(x) for x in mean(r['elbow'])],
            waist_abs_mean=[float(x) for x in mean(np.abs(r['waist']))],
            hip_roll_mean=[float(x) for x in mean(r['hip_roll'])],
            feet_width=float(mean(r['feet_y'])),
            action_abs_mean=float(mean(np.abs(r['action'])).mean()),
            action_sat_frac=float(mean((np.abs(r['action']) > 0.95).astype(float)).mean()),
            action_jerk=float(mean(np.abs(np.diff(r['action'], axis=1, prepend=r['action'][:, :1]))).mean()),
            torque_peak_frac=pct(r['torque'], 99),
            terms=dict(top),
        )
        report['cases'][name] = res
        if a.dump:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.out.with_name(f'{name}.npz'), **{k: v for k, v in r.items() if k != 'terms'},
                                **{'term_' + k: v for k, v in r['terms'].items()})
        print(f'== {name} cmd={cmd} surv={res["survival"]:.2f} v=({res["achieved_vx"]:+.2f},'
              f'{res["achieved_vy"]:+.2f},{res["achieved_yaw"]:+.2f}) cad={res["cadence_hz_per_foot"]:.2f}Hz '
              f'DS={res["double_support"]:.2f} fl={res["flight"]:.2f} clk={res["clock_agreement"]:.2f} '
              f'clr={res["peak_swing_clearance_m"]:.3f} h={res["pelvis_height"]:.3f} '
              f'pitch={res["torso_pitch_deg"]:+.1f} armcorr={res["arm_leg_corr_contra"]:+.2f} '
              f'width={res["feet_width"]:.3f} act={res["action_abs_mean"]:.2f} sat={res["action_sat_frac"]:.3f}',
              flush=True)
        print('   top terms:', ', '.join(f'{k}={v:+.3f}' for k, v in top[:12]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path.home() / '.cache/jax'))
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false')
    main()
