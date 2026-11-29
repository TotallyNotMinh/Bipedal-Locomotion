"""Experiment J: height scan, its mirror symmetry, and the warm start from a 60-D checkpoint."""

import pickle
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig
from src.models import HistoryEncoderConfig, M4ActorCritic
from src.training.symmetry import make_mirror_fns
from src.training.warm_start import expand_params_for_obs

ROOT = Path(__file__).resolve().parent.parent
WARM = ROOT / "m4" / "policies" / "i_flat_gait_final.pkl"
_FULL_PERM = np.array(list(range(6, 12)) + list(range(0, 6)) + [12, 13, 14] + list(range(22, 29)) + list(range(15, 22)))
_ARM7 = [1, -1, -1, 1, -1, 1, -1]
_FULL_SIGN = np.array([1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1] + _ARM7 * 2, dtype=np.float64)


def _scan_env():
    return M4G1MJXEnv(M4MJXConfig(use_gait_clock=True, obs_scaling=True, height_scan=True,
                                  use_kinematic_reference=True))


def _view(m, qpos, qvel):
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = qpos, qvel
    mujoco.mj_forward(m, d)
    return types.SimpleNamespace(xmat=d.xmat.reshape(-1, 3, 3), qpos=d.qpos, qvel=d.qvel, xpos=d.xpos)


def test_scan_obs_dim_and_mirror_involution():
    env = _scan_env()
    assert env.config.obs_dim == 60 + 35 and env.scan_dim == 35
    mo, _ = make_mirror_fns(env.config.obs_dim, env.scan_shape)
    x = np.random.default_rng(0).normal(size=env.config.obs_dim).astype(np.float32)
    np.testing.assert_allclose(np.asarray(mo(mo(jnp.asarray(x)))), x, atol=1e-6)


def test_mirrored_state_on_asymmetric_ground_gives_mirrored_scan():
    """Ground h(x, y) and its mirror h(x, -y): the mirrored robot must see the mirrored scan."""
    env = _scan_env()
    ground = lambda x, y: 0.05 * jnp.sin(3.0 * x) + 0.08 * jnp.tanh(4.0 * y) + 0.03 * y * y
    ground_m = lambda x, y: ground(x, -y)
    rng = np.random.default_rng(1)
    m = env.mj_model
    qpos = np.array(env.qpos_stand, dtype=np.float64)
    qpos[0:3] += [0.3, 0.2, 0.0]
    yaw = 0.4
    qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    qpos[7:] += rng.normal(scale=0.05, size=29)
    qvel = rng.normal(scale=0.1, size=m.nv)
    qp_m, qv_m = qpos.copy(), qvel.copy()
    qp_m[1] = -qpos[1]
    w, x, y, z = qpos[3:7]
    qp_m[3:7] = [w, -x, y, -z]
    qp_m[7:] = qpos[7:][_FULL_PERM] * _FULL_SIGN
    qv_m[0:3] = [qvel[0], -qvel[1], qvel[2]]
    qv_m[3:6] = [-qvel[3], qvel[4], -qvel[5]]
    qv_m[6:] = qvel[6:][_FULL_PERM] * _FULL_SIGN
    env.scan_ground_fn = ground
    s = np.asarray(env._height_scan(_view(m, qpos, qvel)))
    env.scan_ground_fn = ground_m
    s_m = np.asarray(env._height_scan(_view(m, qp_m, qv_m)))
    mo, _ = make_mirror_fns(env.config.obs_dim, env.scan_shape)
    full = np.zeros(env.config.obs_dim, np.float32)
    full[60:] = s
    np.testing.assert_allclose(np.asarray(mo(jnp.asarray(full)))[60:], s_m, atol=1e-5)
    assert np.std(s) > 0.01   # the scan actually sees the terrain variation


@pytest.mark.skipif(not WARM.exists(), reason="warm-start checkpoint not available")
def test_expanded_warm_start_reproduces_old_policy():
    ck = pickle.load(open(WARM, "rb"))
    cfg = ck["config"]
    model = M4ActorCritic(architecture="mlp", config=HistoryEncoderConfig(embedding_dim=cfg["embedding_dim"]),
                          action_dim=23, init_std=cfg["init_std"],
                          share_feature_extractor=cfg["share_feature_extractor"])
    K, old_d, new_d = cfg["history_length"], cfg["obs_dim"], cfg["obs_dim"] + 35
    new_init = model.init(jax.random.PRNGKey(0), (jnp.zeros((1, new_d)), (jnp.zeros((1, K, new_d)),
                                                                         jnp.zeros((1, K, 23)))))["params"]
    new_params = expand_params_for_obs(ck["params"], new_init, old_d, new_d, K, 23, cfg["embedding_dim"])
    rng = np.random.default_rng(0)
    o = rng.normal(size=(3, old_d)).astype(np.float32)
    oh = rng.normal(size=(3, K, old_d)).astype(np.float32)
    ah = rng.normal(size=(3, K, 23)).astype(np.float32)
    scan = rng.normal(size=(3, 35)).astype(np.float32)
    scan_h = rng.normal(size=(3, K, 35)).astype(np.float32)
    mu_old, _, v_old = model.apply({"params": ck["params"]}, (o, (oh, ah)))
    mu_new, _, v_new = model.apply({"params": new_params},
                                   (np.concatenate([o, scan], -1), (np.concatenate([oh, scan_h], -1), ah)))
    np.testing.assert_allclose(np.asarray(mu_new), np.asarray(mu_old), atol=1e-5)
    np.testing.assert_allclose(np.asarray(v_new), np.asarray(v_old), atol=1e-5)


def test_progress_gate_lowers_standing_reward():
    """Same standing state: the gated reward is lower than the ungated one by (1 - floor) * standing terms."""
    base = M4MJXConfig(use_gait_clock=True, use_experiment_e_reward=True, alive_bonus=0.5,
                       contact_schedule_weight=0.3, swing_height_weight=0.3)
    env0 = M4G1MJXEnv(base)
    env1 = M4G1MJXEnv(base.replace(progress_gate_floor=0.3))
    st = env0.reset(jax.random.PRNGKey(0), command=jnp.array([0.4, 0.0, 0.0]))
    r0, m0 = env0._compute_reward(st.command, jnp.zeros(23), st.pipeline_state, step_count=jnp.array(10))
    r1, m1 = env1._compute_reward(st.command, jnp.zeros(23), st.pipeline_state, step_count=jnp.array(10))
    assert float(m1["progress_gate"]) == pytest.approx(0.3, abs=1e-6)   # vx = 0 at reset
    assert float(r1) < float(r0) - 0.3
