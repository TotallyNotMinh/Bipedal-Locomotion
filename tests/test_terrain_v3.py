"""Terrain study: tile geometry and the heightfield periodic_v3 environment."""

import jax
from jax import numpy as jnp
import mujoco
import numpy as np
import pytest

from src.envs.g1_v3 import PRIVILEGED, PRIVILEGED_DIM, SCAN_DIM, STATE_DIM, G1PeriodicV3, HistoryConfig, V3Stage
from src.envs.terrain_v3 import TERRAIN_TYPES, TerrainSpec, eval_arena, tile_heights, training_arena

SPEC = dict(levels=3, tile=4.0, border=2.0, init_max_level=1)
STAGE = V3Stage(mode_probabilities=dict(stand=0., walk=1.), terrain=SPEC)


def test_spec_validation():
    with pytest.raises(ValueError):
        TerrainSpec(types={'lava': 1.})
    with pytest.raises(ValueError):
        TerrainSpec(types={'flat': 0.5})
    with pytest.raises(ValueError):
        TerrainSpec(tile=4.05)
    with pytest.raises(ValueError):
        TerrainSpec.from_dict({'bogus': 1})
    assert V3Stage.from_dict(STAGE.to_dict()) == STAGE


@pytest.mark.parametrize('kind', TERRAIN_TYPES)
def test_tiles_join_without_cliffs(kind):
    spec = TerrainSpec()
    h = tile_heights(kind, 1.0, spec.tile, spec, np.random.default_rng(0))
    edge = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])
    limit = spec.rough_max if kind.startswith('rough') else 1e-6
    assert np.abs(edge).max() <= limit + 1e-6


def test_pyramid_direction_and_scale():
    spec = TerrainSpec()
    rng = np.random.default_rng(0)
    mid = int(round(spec.tile / spec.cell)) // 2
    assert tile_heights('stairs_down', 1.0, spec.tile, spec, rng)[mid, mid] > 0.5
    assert tile_heights('stairs_up', 1.0, spec.tile, spec, rng)[mid, mid] < -0.5
    # Steps are stair_max high at d = 1 and grow with d (d > 1 is held-out terrain).
    h = tile_heights('stairs_down', 1.0, spec.tile, spec, rng)
    assert np.isclose(np.diff(np.unique(h)).max(), spec.stair_max, atol=1e-5)
    held_out = tile_heights('stairs_down', 4 / 3, spec.tile, spec, rng)
    assert np.isclose(np.diff(np.unique(held_out)).max(), 0.1867, atol=1e-3)
    s = tile_heights('slope_down', 4 / 3, spec.tile, spec, rng)
    grade = (s.max() - s[0, mid]) / (spec.tile / 2 - spec.platform)
    assert np.isclose(np.degrees(np.arctan(grade)), 20., atol=0.5)
    rs = tile_heights('rough_slope', 1.0, spec.tile, spec, rng) - tile_heights('slope_up', 1.0, spec.tile, spec, rng)
    assert 0.03 < np.abs(rs).max() <= spec.rough_max + 1e-6
    np.testing.assert_allclose(tile_heights('slope_up', 0., spec.tile, spec, rng), 0.)


def test_arenas():
    spec = TerrainSpec(**SPEC)
    a = training_arena(spec)
    assert a.centers.shape == (len(TERRAIN_TYPES), 3, 2)
    assert a.difficulties == (0., 0.5, 1.)
    e = eval_arena(spec, 'stairs_up', 1.4, tile=20.)
    assert e.centers.shape == (1, 1, 2) and e.heights.min() < -1.


@pytest.fixture(scope='module')
def env():
    return G1PeriodicV3(STAGE)


def test_terrain_model_and_dims(env):
    m = env.mj_model
    assert m.geom_type[m.geom('floor').id] == mujoco.mjtGeom.mjGEOM_HFIELD
    assert env.state_dim == STATE_DIM and env.privileged_dim == PRIVILEGED_DIM + SCAN_DIM
    oracle = G1PeriodicV3(STAGE, history=HistoryConfig(scan=True))
    assert oracle.state_dim == STATE_DIM + SCAN_DIM


def test_ground_height_matches_heightfield(env):
    # Drop a ray straight down at random points: MuJoCo's hit must match ground_height.
    m, d = env.mj_model, mujoco.MjData(env.mj_model)
    mujoco.mj_forward(m, d)
    span_x, span_y = env.arena.span
    rng = np.random.default_rng(1)
    floor = m.geom('floor').id
    geomid = np.zeros(1, np.int32)
    for x, y in rng.uniform([1., 1.], [span_x - 1., span_y - 1.], size=(40, 2)):
        dist = mujoco.mj_ray(m, d, np.array([x, y, 5.]), np.array([0., 0., -1.]),
                             None, 1, -1, geomid)
        assert geomid[0] == floor
        assert abs((5. - dist) - float(env.ground_height(jnp.float32(x), jnp.float32(y)))) < 2e-3


def test_reset_spawns_supported_on_tiles(env):
    states = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 64))
    tiles = np.asarray(states.info['v3_tile'])
    assert set(tiles[:, 0]) > {0} and tiles[:, 1].max() <= 1  # curriculum starts at levels 0..1
    np.testing.assert_allclose(states.info['v3_origin'], env.arena.centers[tiles[:, 0], tiles[:, 1]])
    clearance = jax.vmap(env._sole_heights)(states.data)
    assert float(jnp.min(clearance)) > -0.01 and float(jnp.max(jnp.min(clearance, axis=1))) < 0.01
    assert states.obs['state'].shape == (64, env.state_dim)
    assert states.obs[PRIVILEGED].shape == (64, env.privileged_dim)
    assert not bool(jnp.any(states.done))


def test_step_runs_and_scan_is_finite(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(3))
    step = jax.jit(env.step)
    for _ in range(5):
        state = step(state, jnp.zeros(env.action_size))
    assert np.isfinite(np.asarray(state.obs[PRIVILEGED])).all()
    assert np.abs(np.asarray(state.info['v3_scan'])).max() <= 1.


def test_eval_terrain_single_tile():
    e = G1PeriodicV3(STAGE, fixed_command=(0.5, 0., 0.), terrain_eval=('stairs_down', 1.2))
    s = jax.jit(e.reset)(jax.random.PRNGKey(0))
    assert tuple(np.asarray(s.info['v3_tile'])) == (0, 0)
    center = np.asarray(e.arena.centers[0, 0])
    assert np.linalg.norm(np.asarray(s.data.qpos[:2]) - center) < 0.8


def test_curriculum_moves_levels(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(5))
    kind = int(state.info['v3_tile'][0])
    origin = env.arena.centers[kind, 1]

    def finished(level, offset, cmd_dist):
        info = {**state.info, 'v3_tile': jnp.array([kind, level]), 'v3_origin': jnp.asarray(origin),
                'v3_cmd_dist': jnp.float32(cmd_dist)}
        qpos = state.data.qpos.at[:2].set(jnp.asarray(origin) + jnp.array([offset, 0.]))
        return state.replace(info=info, data=state.data.replace(qpos=qpos))

    reset = jax.jit(env.curriculum_reset)
    key = jax.random.PRNGKey(0)
    walked_far = reset(key, finished(1, 2.5, 5.))    # > tile / 2 = 2 m: up
    stuck = reset(key, finished(1, 0.3, 5.))         # < half of 5 m commanded: down
    stood = reset(key, finished(1, 0.3, 0.))         # standing command: stay
    assert [int(s.info['v3_tile'][1]) for s in (walked_far, stuck, stood)] == [2, 0, 1]
    assert all(int(s.info['v3_tile'][0]) == kind for s in (walked_far, stuck, stood))
    top = reset(key, finished(2, 2.5, 5.))           # past the top level: random level
    assert 0 <= int(top.info['v3_tile'][1]) <= 2
    np.testing.assert_allclose(walked_far.info['v3_origin'], env.arena.centers[kind, 2])
    assert float(walked_far.info['v3_cmd_dist']) == 0.


def test_eval_env_has_no_curriculum():
    e = G1PeriodicV3(STAGE, fixed_command=(0.5, 0., 0.), terrain_eval=('flat', 0.))
    assert not hasattr(e, 'curriculum_reset')
    assert not hasattr(G1PeriodicV3(V3Stage()), 'curriculum_reset')


def test_wrapper_finds_curriculum(env):
    from src.envs.g1_m1 import training_wrapper
    assert training_wrapper(env, 1000, 1).curriculum_reset == env.curriculum_reset
    flat = training_wrapper(G1PeriodicV3(V3Stage()), 1000, 1)
    assert getattr(flat, 'curriculum_reset', None) is None
