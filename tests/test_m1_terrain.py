from pathlib import Path

import numpy as np
import pytest
import yaml


CONFIG = Path(__file__).resolve().parents[1] / 'configs/terrain.yaml'


def test_mixed_cli_is_available():
    import subprocess
    import sys

    output = subprocess.check_output([sys.executable, str(CONFIG.parents[1] / 'scripts/train_kaggle.py'), '--help'], text=True)
    assert '--terrain' in output and '--difficulty' in output


def test_all_repo_categories_are_physical_heightfield():
    mujoco = pytest.importorskip('mujoco')
    pytest.importorskip('mujoco_playground')
    from mujoco_playground._src import mjx_env
    from src.envs.g1_m1_terrain import G1TerrainM1

    if not mjx_env.MENAGERIE_PATH.exists():
        pytest.skip('Run scripts/setup_m1_assets.py first')
    config = yaml.safe_load(CONFIG.read_text())
    env = G1TerrainM1(config, difficulty=0.25)
    assert list(env.categories) == config['terrain']['stages']
    model = env.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    floor = model.geom('floor').id
    assert model.geom_type[floor] == mujoco.mjtGeom.mjGEOM_HFIELD
    assert np.all(np.asarray(env.mjx_model.pair_friction)[list(env.foot_pair_ids), :2] == 1.0)
    for i, category in enumerate(env.categories):
        y = float(env.spawn_y[i])
        for x, yy in ((9.6, y), (10.4, y), (12.0, y), (10.407, y + 0.037), (10.438, y + 0.009)):
            distance = mujoco.mj_rayHfield(model, data, floor, np.array([x, yy, 100.]), np.array([0., 0., -1.]))
            assert distance > 0
            assert 100 - distance == pytest.approx(float(env.ground_height(x, yy)), abs=2e-4), category
        # Drop the actual G1 a short distance onto the selected lane, not a test sphere.
        x = env.uphill_spawn_x if i == env.uphill_id else env.spawn_x
        mujoco.mj_resetDataKeyframe(model, data, model.keyframe('knees_bent').id)
        data.qpos[:2] = [x, y]
        data.qpos[2] += float(env.ground_height(x, y)) + 0.08
        data.ctrl[:] = data.qpos[7:]
        feet = {int(model.pair_geom1[k]) for k in env.foot_pair_ids} | {int(model.pair_geom2[k]) for k in env.foot_pair_ids}
        feet.discard(floor)
        for _ in range(150):
            mujoco.mj_step(model, data)
            if any(floor in c.geom and any(foot in c.geom for foot in feet) for c in data.contact):
                break
        else:
            pytest.fail(f'No actual foot-floor collision on {category}')
    slope = float(env.ground_height(12., float(env.spawn_y[1])) - env.ground_height(9.6, float(env.spawn_y[1])))
    assert slope > 0.1
    assert float(env.ground_height(12., float(env.spawn_y[0]))) == pytest.approx(0, abs=1e-5)
    nonfeet = {'terrain_left_shin', 'terrain_right_shin', 'terrain_torso'}
    assert nonfeet <= {model.geom(g).name for i in range(model.npair)
                       if floor in (model.pair_geom1[i], model.pair_geom2[i])
                       for g in (model.pair_geom1[i], model.pair_geom2[i])}
    data.qpos[:3] = [env.spawn_x, env.spawn_y[0], 0.10]
    data.qpos[3:7] = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
    mujoco.mj_forward(model, data)
    torso = model.geom('terrain_torso').id
    assert any(floor in c.geom and torso in c.geom for c in data.contact)
    assert data.sensordata[model.sensor('terrain_torso_strike').adr[0]] > 0.0


def test_uphill_cone_uses_terrain_config():
    pytest.importorskip('mujoco_playground')
    from mujoco_playground._src import mjx_env
    from src.envs.g1_m1_terrain import G1TerrainM1

    if not mjx_env.MENAGERIE_PATH.exists():
        pytest.skip('Run scripts/setup_m1_assets.py first')
    config = yaml.safe_load(CONFIG.read_text())
    config['terrain']['categories']['steep_slopes_obstacles']['max_heading_deviation_deg'] = 5
    with pytest.raises(ValueError, match='±5'):
        G1TerrainM1(config, 0.25, fixed_command=(0.5, 0.25, 0.))


def test_actual_mjx_resets_clear_terrain_under_the_feet():
    jax = pytest.importorskip('jax')
    mujoco = pytest.importorskip('mujoco')
    pytest.importorskip('mujoco_playground')
    from mujoco_playground._src import mjx_env
    from src.envs.g1_m1_terrain import G1TerrainM1

    if not mjx_env.MENAGERIE_PATH.exists():
        pytest.skip('Run scripts/setup_m1_assets.py first')
    config = yaml.safe_load(CONFIG.read_text())
    config['terrain']['categories']['steep_slopes_obstacles']['max_heading_deviation_deg'] = 5
    env = G1TerrainM1(config, 0.25)
    model = env.mj_model
    data = mujoco.MjData(model)
    floor = model.geom('floor').id
    feet = {model.geom(name).id for name in ('left_foot', 'right_foot')}

    def probe(key, lane):
        s = env.reset_on_lane(key, lane)
        return s.data.qpos, s.info['world_cmd'], env.sole_clearance(s.data)

    keys = jax.random.split(jax.random.PRNGKey(2026), 128)
    batch = jax.jit(jax.vmap(probe, in_axes=(0, None)))
    for lane in range(len(env.categories)):
        poses, commands, clearances = (np.asarray(x) for x in batch(keys, lane))
        np.testing.assert_allclose(clearances, 0.025, atol=1e-4)
        for pose in poses:
            data.qpos[:] = pose
            mujoco.mj_forward(model, data)
            assert all(c.dist >= -0.01 for c in data.contact
                       if floor in c.geom and any(foot in c.geom for foot in feet))
        if lane == env.uphill_id:
            headings = np.rad2deg(np.arctan2(commands[:, 1], commands[:, 0]))
            assert np.all(np.abs(headings) <= 5.001)
