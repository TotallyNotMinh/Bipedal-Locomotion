"""Left/right gait symmetry analysis of a trained policy on flat ground (CPU MuJoCo).

Reports step length per foot (distance between consecutive opposite-foot touchdowns), swing apex,
leg joint means/ranges and pelvis roll. A limp shows up as unequal step lengths.

    python scripts/analyze_gait_symmetry.py CKPT [CKPT ...] [--out results.json]
"""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np, jax, jax.numpy as jnp, mujoco, importlib.util
spec = importlib.util.spec_from_file_location("ev", str(ROOT / "scripts" / "eval_terrain_cpu.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
from src.envs.m4_mjx_env import M4G1MJXEnv


def analyse(ck, seconds=12):
    policy, cfg, _ = ev.load_policy(Path(ck)); env = M4G1MJXEnv(cfg)
    H = np.zeros((300, 120), np.float32); m = ev.build_terrain_model(env, H, 0.08, 0, 0)
    d = mujoco.MjData(m); q = np.array(env.qpos_stand); q[0], q[1] = 2.0, 4.8; d.qpos[:] = q; d.ctrl[:] = np.asarray(env.ctrl_stand); mujoco.mj_forward(m, d)
    cmd = env._heading_command(ev._view(d), jnp.array([0.375, 0., 0.], jnp.float32))
    obs = np.asarray(env._get_obs(ev._view(d), cmd, step_count=jnp.array(0, jnp.int32)))
    oh = np.zeros((5, cfg.obs_dim), np.float32); oh[-1] = obs; ah = np.zeros((5, 23), np.float32)
    lf, rf, pel = env.left_foot_body, env.right_foot_body, env.pelvis_body_id
    rec = []
    for t in range(int(seconds / 0.02)):
        a = np.asarray(policy(jnp.asarray(obs), jnp.asarray(oh), jnp.asarray(ah)))
        phi = np.mod(t * 0.02 * cfg.gait_frequency, 1.0)
        d.ctrl[:] = np.asarray(env._action_to_ctrl(jnp.asarray(a), phi=jnp.float32(phi)))
        for _ in range(10): mujoco.mj_step(m, d)
        cmd = env._heading_command(ev._view(d), cmd)
        obs = np.asarray(env._get_obs(ev._view(d), cmd, step_count=jnp.array(t + 1, jnp.int32)))
        oh = np.concatenate([oh[1:], obs[None]]); ah = np.concatenate([ah[1:], a[None]])
        R = d.xmat[pel].reshape(3, 3)
        rec.append(dict(lz=d.xpos[lf, 2], rz=d.xpos[rf, 2], lx=d.xpos[lf, 0], rx=d.xpos[rf, 0],
                        q=d.qpos[7:7 + 29].copy(), roll=np.degrees(np.arctan2(R[2, 1], R[2, 2])), a=a.copy()))
    rec = rec[100:]                                        # skip the first 2 s (start-up)
    lz = np.array([r["lz"] for r in rec]); rz = np.array([r["rz"] for r in rec])
    def touchdowns(z, x):
        c = z < 0.036 + 0.015; idx = np.where(c[1:] & ~c[:-1])[0] + 1; return x[idx]
    lx = np.array([r["lx"] for r in rec]); rx = np.array([r["rx"] for r in rec])
    tl, tr = touchdowns(lz, lx), touchdowns(rz, rx)
    # step length = forward distance between consecutive touchdowns of opposite feet
    ev_ = sorted([(x, 'L') for x in tl] + [(x, 'R') for x in tr])
    stepL = [b[0] - a[0] for a, b in zip(ev_, ev_[1:]) if b[1] == 'L' and a[1] == 'R']
    stepR = [b[0] - a[0] for a, b in zip(ev_, ev_[1:]) if b[1] == 'R' and a[1] == 'L']
    Q = np.array([r["q"] for r in rec]); A = np.array([r["a"] for r in rec])
    names = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
    res = dict(checkpoint=str(ck), step_left_m=float(np.mean(stepL)), step_right_m=float(np.mean(stepR)),
               step_asymmetry_pct=float(abs(np.mean(stepL) - np.mean(stepR)) / np.mean(stepL + stepR) * 100),
               swing_apex_left_m=float(np.percentile(lz, 98) - 0.036), swing_apex_right_m=float(np.percentile(rz, 98) - 0.036),
               mean_pelvis_roll_deg=float(np.mean([r["roll"] for r in rec])),
               distance_m=float(lx[-1] - lx[0]))
    print(f"== {ck}")
    print(f"  step length  L {np.mean(stepL):.3f} m (n={len(stepL)})   R {np.mean(stepR):.3f} m (n={len(stepR)})   asym {abs(np.mean(stepL)-np.mean(stepR))/np.mean(stepL+stepR)*100:.0f}%")
    print(f"  swing apex   L {np.percentile(lz,98)-0.036:.3f} m   R {np.percentile(rz,98)-0.036:.3f} m   | mean pelvis roll {np.mean([r['roll'] for r in rec]):+.2f} deg")
    for j, n in enumerate(names):
        l, r_ = Q[:, j], Q[:, 6 + j]
        print(f"  {n:11s} L mean {l.mean():+.3f} range {np.ptp(l):.3f} | R mean {r_.mean():+.3f} range {np.ptp(r_):.3f}")
    print(f"  |residual action| legs  L {np.abs(A[:, :6]).mean():.3f}  R {np.abs(A[:, 6:12]).mean():.3f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = [analyse(Path(c), a.seconds) for c in a.checkpoints]
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2))
