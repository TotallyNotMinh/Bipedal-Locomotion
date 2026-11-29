"""Experiment K: domain randomization, multi-seed centred grid, wider scan warm start, stricter curriculum."""

import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig
from src.models import HistoryEncoderConfig, M4ActorCritic
from src.training.warm_start import expand_params_for_obs, scan_obs_index

ROOT = Path(__file__).resolve().parent.parent
J = ROOT / "results/kaggle_experiment_j/extracted/results/experiments/experiment_j_all_terrains/checkpoints/checkpoint_best.pkl"
XS = (-0.15, 0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.95, 1.15)
YS = (-0.60, -0.40, -0.20, -0.10, 0.0, 0.10, 0.20, 0.40, 0.60)
CATS = ("rough_terrain", "steep_slopes_obstacles")


def _env(**kw):
    return M4G1MJXEnv(M4MJXConfig(use_gait_clock=True, obs_scaling=True, use_kinematic_reference=True,
                                  height_scan=True, terrain_category="mixed", terrain_categories=CATS,
                                  terrain_levels=2, terrain_tile_width=5.0, terrain_tile_length=18.0,
                                  terrain_spawn_x=0.5, terrain_spawn_x_range=4.0, terrain_spawn_y_range=1.5,
                                  **kw))


def test_multi_seed_grid_geometry_matches_height_lookup():
    """The centred hfield geom and _ground_height must describe the same ground (ray cast on the model)."""
    import mujoco
    env = _env(terrain_seeds=(42, 43))
    assert env.n_terrain_rows == 2 * 2 * 2 and env.terrain_row_names[4] == "steep_slopes_obstacles@0.00"
    W, y0 = env.terrain_row_width, env.terrain_y0
    assert y0 == pytest.approx(-4 * W, abs=0.1)
    d = mujoco.MjData(env.mj_model)
    d.qpos[:] = np.asarray(env.qpos_stand)
    d.qpos[0] = -50.0       # robot out of the way of the rays
    mujoco.mj_forward(env.mj_model, d)
    rng, gid = np.random.default_rng(0), np.zeros(1, np.int32)
    hs = env.terrain_hs
    for _ in range(200):
        ix, iy = rng.integers(1, env.terrain_shape[0] - 1), rng.integers(1, env.terrain_shape[1] - 1)
        # inside a triangle: rays through vertices / diagonals slip between the hfield triangles
        x, y = ix * hs + 0.011, y0 + iy * hs + 0.027
        dist = mujoco.mj_ray(env.mj_model, d, np.array([x, y, 50.0]), np.array([0, 0, -1.0]), None, 1, -1, gid)
        cell = np.asarray(env.terrain_heights)[ix:ix + 2, iy:iy + 2]
        assert cell.min() - 2e-3 <= 50.0 - dist <= cell.max() + 2e-3
        assert float(env._ground_height(jnp.float32(x), jnp.float32(y))) == pytest.approx(float(cell[0, 0]))
    # seeds give different terrain for the same category and level
    n = int(round(W / hs))
    H = np.asarray(env.terrain_heights)
    assert np.abs(H[:, 1 * n:2 * n] - H[:, 3 * n:4 * n]).max() > 0.01
    st = jax.vmap(lambda k, l: env.reset(k, level=l))(jax.random.split(jax.random.PRNGKey(0), 64), jnp.arange(64) % 8)
    q = np.asarray(st.pipeline_state.qpos)
    row = (q[:, 1] - y0) / W - 0.5
    assert np.all(np.abs(row - np.arange(64) % 8) * W <= 1.5 + 1e-3)
    assert q[:, 0].min() >= 0.5 and q[:, 0].max() <= 4.5 and np.ptp(q[:, 0]) > 2.0


def test_domain_randomization_changes_physics_and_persists():
    env = _env(domain_rand=True, dr_push_interval=3)
    st = env.reset(jax.random.PRNGKey(1), level=jnp.int32(0))
    info = dict(st.info)
    m = env._randomized_model(info)
    m0, b = env.mjx_model, env.torso_body_id
    assert float(m.body_mass[b] - m0.body_mass[b]) == pytest.approx(float(info["dr_torso_mass"]), abs=1e-4)
    assert float(m.pair_friction[0, 0] / m0.pair_friction[0, 0]) == pytest.approx(float(info["dr_friction"]), rel=1e-4)
    assert float(m.pair_solref[0, 0]) == pytest.approx(float(info["dr_solref"]), rel=1e-4)
    assert float(m.actuator_gainprm[0, 0] / m0.actuator_gainprm[0, 0]) == pytest.approx(float(info["dr_gain"]), rel=1e-4)
    step = jax.jit(env.step)
    s = st
    for _ in range(3):
        s = step(s, jnp.zeros(23))
        for k in env._DR_KEYS:
            np.testing.assert_array_equal(np.asarray(s.info[k]), np.asarray(info[k]))
    assert np.all(np.isfinite(np.asarray(s.obs)))
    # same start, only the friction / gains / mass / contact parameters differ -> different motion
    a = step(st, jnp.zeros(23)).pipeline_state.qpos
    st2 = st.replace(info={**info, "dr_torso_mass": jnp.float32(2.0), "dr_gain": jnp.float32(0.9)})
    c = step(st2, jnp.zeros(23)).pipeline_state.qpos
    assert float(jnp.abs(a - c).max()) > 1e-6
    # the kick at step 3 is the only difference between two different kick keys
    st3 = st.replace(info={**info, "dr_key": info["dr_key"] + jnp.uint32(1)})
    t = st3
    u = st
    for i in range(3):
        t, u = step(t, jnp.zeros(23)), step(u, jnp.zeros(23))
        diff = float(jnp.abs(t.pipeline_state.qvel[:2] - u.pipeline_state.qvel[:2]).max())
        assert (diff > 1e-3) == (i == 2)


@pytest.mark.skipif(not J.exists(), reason="Experiment J checkpoint not available")
def test_wider_scan_warm_start_reproduces_j_policy():
    ck = pickle.load(open(J, "rb"))
    cfg, ec = ck["config"], ck["env_config"]
    idx = scan_obs_index(60, ec["height_scan_xs"], ec["height_scan_ys"], XS, YS)
    model = M4ActorCritic(architecture="mlp", config=HistoryEncoderConfig(embedding_dim=cfg["embedding_dim"]),
                          action_dim=23, init_std=cfg["init_std"], share_feature_extractor=cfg["share_feature_extractor"])
    K, new = cfg["history_length"], 60 + 81
    init = model.init(jax.random.PRNGKey(0), (jnp.zeros((1, new)), (jnp.zeros((1, K, new)), jnp.zeros((1, K, 23)))))["params"]
    p = expand_params_for_obs(ck["params"], init, 95, new, K, 23, cfg["embedding_dim"], old_index=idx)
    rng = np.random.default_rng(0)
    o, oh = rng.normal(size=(3, new)).astype(np.float32), rng.normal(size=(3, K, new)).astype(np.float32)
    ah = rng.normal(size=(3, K, 23)).astype(np.float32)
    mu, _, v = model.apply({"params": p}, (o, (oh, ah)))
    mu0, _, v0 = model.apply({"params": ck["params"]}, (o[:, idx], (oh[..., idx], ah)))
    np.testing.assert_allclose(np.asarray(mu), np.asarray(mu0), atol=1e-5)
    np.testing.assert_allclose(np.asarray(v), np.asarray(v0), atol=1e-5)
    # the indexed points are the same physical points
    pts = np.array([(x, y) for x in XS for y in YS])
    np.testing.assert_allclose(pts[idx[60:] - 60], [(x, y) for x in ec["height_scan_xs"] for y in ec["height_scan_ys"]])


# ---------------------------------------------------------------- obstacle-aware shaping
def _shaping_env(**kw):
    return M4G1MJXEnv(M4MJXConfig(use_gait_clock=True, use_experiment_e_reward=True, use_kinematic_reference=True,
                                  heading_command=True, heading_weight=0.2, swing_height_weight=0.3, **kw))


def _view(env, ground, x=0.0, yaw=0.0, foot_dz=0.0):
    """Standing robot (kinematics only) placed on an analytic ground."""
    import types
    import mujoco
    d = mujoco.MjData(env.mj_model)
    d.qpos[:] = np.asarray(env.qpos_stand)
    d.qpos[0] = x
    d.qpos[2] += float(ground(jnp.float32(x - 0.1), jnp.float32(0.0)))
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(env.mj_model, d)
    xpos = np.array(d.xpos)
    xpos[env.right_foot_body, 2] += foot_dz
    env.scan_ground_fn = ground
    env._ground_height = ground
    return types.SimpleNamespace(xmat=jnp.asarray(d.xmat.reshape(-1, 3, 3)), qpos=jnp.asarray(d.qpos), qvel=jnp.asarray(d.qvel),
                                 xpos=jnp.asarray(xpos), actuator_force=jnp.zeros(29))


def _cells(f, hs=0.08):     # what the env sees: nearest-cell lookup on an 8 cm grid
    return lambda x, y: f(jnp.round(x / hs) * hs, jnp.round(y / hs) * hs)


FLAT = _cells(lambda x, y: 0.0 * x)
SLOPE = _cells(lambda x, y: 0.35 * x)
WALL = lambda h, edge: _cells(lambda x, y: 0.35 * x + jnp.where(x >= edge, h, 0.0))


@pytest.mark.parametrize("yaw", [0.0, 0.3, -0.6])
def test_slopes_are_not_steps_but_walls_are(yaw):
    env = _shaping_env()
    p = jnp.zeros(3)
    for x0 in np.linspace(0, 0.08, 9):
        q = p.at[0].set(x0)
        for g in (FLAT, SLOPE):
            env.scan_ground_fn = g
            assert float(env._step_height(q, yaw, 0.0, 14, (-0.05, 0.0, 0.05))) == 0.0
            assert float(env._step_height(q, yaw, 0.0, 5, (-0.05, 0.0, 0.05), -1.0)) == 0.0
        if yaw == 0.0:
            for h in (0.15, 0.25, 0.32):
                env.scan_ground_fn = WALL(h, 0.4)
                assert float(env._step_height(q, yaw, 0.0, 14, (-0.05, 0.0, 0.05))) == pytest.approx(h, abs=0.05)


def test_obstacle_swing_rewards_higher_foot_only_in_front_of_wall():
    env = _shaping_env(obstacle_swing=True)
    u, phi = jnp.float32(1.0), jnp.float32(0.25)       # right foot at mid swing
    low, high = 0.08, 0.28
    r = lambda g, dz: float(env._style_terms(_view(env, g, foot_dz=dz), phi, u)["r_swing_height"])
    assert r(FLAT, low) > r(FLAT, high)                # normal ground: old behaviour
    wall = _cells(lambda x, y: jnp.where(x >= 0.2, 0.23, 0.0))
    assert r(wall, high) > r(wall, low)


def test_stumble_penalty_only_low_foot_near_wall():
    env = _shaping_env(stumble_weight=1.0)
    u, phi = jnp.float32(1.0), jnp.float32(0.25)
    s = lambda g, dz: float(env._style_terms(_view(env, g, foot_dz=dz), phi, u)["r_stumble"])
    wall = _cells(lambda x, y: jnp.where(x >= 0.12, 0.23, 0.0))
    far = _cells(lambda x, y: jnp.where(x >= 0.8, 0.23, 0.0))
    assert s(wall, 0.05) < -0.3 and s(wall, 0.35) == 0.0
    assert s(far, 0.05) == 0.0 and s(FLAT, 0.05) == 0.0


def test_heading_freedom_only_with_obstacle_ahead():
    env = _shaping_env(obstacle_heading_free=0.785)
    u, phi = jnp.float32(1.0), jnp.float32(0.25)
    wall = _cells(lambda x, y: jnp.where(x >= 0.5, 0.25, 0.0))
    c = jnp.array([0.4, 0.0, 0.0])
    v = _view(env, FLAT, yaw=0.4)
    h_flat = float(env._style_terms(v, phi, u)["r_heading"])
    assert float(env._heading_command(v, c)[2]) < -0.3
    v = _view(env, wall, yaw=0.4)
    assert float(env._style_terms(v, phi, u)["r_heading"]) > 2 * h_flat
    assert float(env._heading_command(v, c)[2]) == 0.0
    v = _view(env, wall, yaw=1.0)                      # beyond 45 deg: steered back
    assert float(env._heading_command(v, c)[2]) < -0.3


def test_pelvis_height_continuous_across_edge():
    wall = _cells(lambda x, y: jnp.where(x >= 0.0, 0.25, 0.0))
    for flag, lo in ((False, 0.5), (True, 0.7)):
        env = _shaping_env(obstacle_ground_behind=flag)
        h = float(env._pelvis_height(_view(env, wall, x=0.05)))   # pelvis just past the edge, feet below it
        assert abs(h - (0.79 if flag else 0.54)) < 0.06 and h > lo


def test_flags_off_is_identical_and_rough_keeps_heading_control():
    env = _shaping_env()
    v = _view(env, WALL(0.25, 0.2))
    assert float(env._style_terms(v, jnp.float32(0.25), jnp.float32(1.0))["r_stumble"]) == 0.0
    import yaml
    from src.envs.terrain import TerrainGenerator
    gen = TerrainGenerator(yaml.safe_load(open(ROOT / "configs/terrain.yaml")))
    H = jnp.asarray(gen.generate(category="rough_terrain", difficulty=1.0, seed=42).heights)
    env.scan_ground_fn = lambda x, y: H[jnp.round(x / 0.08).astype(int), jnp.round(y / 0.08).astype(int)]
    xy = np.random.default_rng(0).uniform(20, 60, size=(400, 2))
    f = jax.jit(jax.vmap(lambda p: env._step_height(p, 0.0, 0.0, 14, (-0.2, -0.1, 0.0, 0.1, 0.2))))
    g = jax.jit(jax.vmap(lambda p: env._step_height(p, 0.0, 0.0, 6, (-0.05, 0.0, 0.05))))
    P = jnp.asarray(np.c_[xy, np.zeros(400)], dtype=jnp.float32)
    a, b = np.asarray(f(P)), np.asarray(g(P))
    print("rough d=1: obstacle-ahead rate", (a > 0).mean(), "| foot extra mean", b.mean(), "rate", (b > 0).mean())
    assert (a > 0).mean() < 0.25
