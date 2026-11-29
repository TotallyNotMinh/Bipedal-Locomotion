"""Physical validation of the G1 left/right mirror used by the PPO symmetry loss."""

import types

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig
from src.training.symmetry import JOINT_PERM, JOINT_SIGN, make_mirror_fns

# Mirror of all 29 joints (wrists included): swap L/R, negate roll (x) and yaw (z) joints.
_FULL_PERM = np.array(list(range(6, 12)) + list(range(0, 6)) + [12, 13, 14] + list(range(22, 29)) + list(range(15, 22)))
_ARM7 = [1, -1, -1, 1, -1, 1, -1]          # shoulder p/r/y, elbow, wrist r/p/y
_FULL_SIGN = np.array([1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1] + _ARM7 * 2, dtype=np.float64)


def _mirror_state(qpos, qvel):
    qp, qv = qpos.copy(), qvel.copy()
    qp[1] = -qpos[1]
    w, x, y, z = qpos[3:7]
    qp[3:7] = [w, -x, y, -z]
    qp[7:] = qpos[7:][_FULL_PERM] * _FULL_SIGN
    qv[0:3] = [qvel[0], -qvel[1], qvel[2]]          # world linear velocity
    qv[3:6] = [-qvel[3], qvel[4], -qvel[5]]         # local angular velocity
    qv[6:] = qvel[6:][_FULL_PERM] * _FULL_SIGN
    return qp, qv


def _obs(env, m, qpos, qvel, cmd, step):
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = qpos, qvel
    mujoco.mj_forward(m, d)
    view = types.SimpleNamespace(xmat=d.xmat.reshape(-1, 3, 3), qpos=d.qpos, qvel=d.qvel, xpos=d.xpos)
    return np.asarray(env._get_obs(view, jnp.asarray(cmd, dtype=jnp.float32), step_count=jnp.array(step)))


def test_joint_mirror_is_involution():
    a = np.random.default_rng(0).normal(size=23)
    _, mirror_act = make_mirror_fns(60)
    np.testing.assert_allclose(np.asarray(mirror_act(mirror_act(jnp.asarray(a)))), a, atol=1e-6)
    assert sorted(JOINT_PERM.tolist()) == list(range(23))
    assert JOINT_SIGN.shape == (23,)


def test_mirrored_physical_state_gives_mirrored_observation():
    for kin_ref in (False, True):
        cfg = M4MJXConfig(use_gait_clock=True, obs_dim=60, obs_scaling=True,
                          use_kinematic_reference=kin_ref, kinematic_arm_amplitude=0.25 if kin_ref else 0.0)
        env = M4G1MJXEnv(cfg)
        m = env.mj_model
        mirror_obs, _ = make_mirror_fns(60)
        rng = np.random.default_rng(1)
        half_cycle = int(round(0.5 / (cfg.gait_frequency * cfg.control_dt)))   # 20 steps
        for trial in range(3):
            qpos = np.array(env.qpos_stand, dtype=np.float64)
            qpos[0:3] += rng.normal(scale=[0.3, 0.3, 0.02])
            eul = rng.normal(scale=[0.1, 0.1, 0.6])          # roll, pitch, yaw
            quat = np.zeros(4)
            mujoco.mju_euler2Quat(quat, eul, "xyz")
            qpos[3:7] = quat
            qpos[7:] += rng.normal(scale=0.15, size=29)
            qvel = rng.normal(scale=0.5, size=m.nv)
            cmd = np.array([0.37, rng.normal(scale=0.1), rng.normal(scale=0.2)])
            step = int(rng.integers(0, 40))

            o = _obs(env, m, qpos, qvel, cmd, step)
            mq, mv = _mirror_state(qpos, qvel)
            o_m = _obs(env, m, mq, mv, cmd * np.array([1, -1, -1]), step + half_cycle)
            np.testing.assert_allclose(o_m, np.asarray(mirror_obs(jnp.asarray(o))), atol=2e-4,
                                       err_msg=f"kin_ref={kin_ref} trial={trial}")
