"""Campaign commands exercise the real 29-actuator M1 environment on CPU."""
import copy
import importlib
from pathlib import Path

import jax
from jax import numpy as jnp
import numpy as np
import pytest
import yaml


def campaign():
    try:
        return importlib.import_module('src.envs.g1_campaign')
    except ModuleNotFoundError as exc:
        pytest.fail(f'Campaign environment is missing: {exc}')


def stage(**changes):
    spec = dict(id='F1', terrain='flat', difficulty=0.25, categories=['flat'],
                category_weights=[1.], category_difficulties={'flat': 0.},
                command=dict(zero_probability=0.3, speed_bins=[[0.1, 0.2], [0.4, 0.6]],
                             headings_deg=[0., 90., 180., -90.], resample_steps=3))
    spec.update(changes)
    return spec


def terrain_config():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/terrain.yaml').read_text())
    config['terrain'].update(arena_size={'x': 24., 'y': 12.}, horizontal_scale=0.4)
    return config


def test_factory_keeps_real_m1_contract_and_reference_untouched():
    from src.envs.g1_m1 import G1M1
    spec = stage()
    env = campaign().make_campaign_env(spec)
    assert isinstance(env, G1M1)
    assert env.reward_profile == 'humanlike' and env.action_size == 29
    assert env._config.campaign_stage.id == 'F1'
    assert env._config.campaign_stage.version == 1
    spec['id'] = 'mutated'
    assert env._config.campaign_stage.id == 'F1'
    reference = G1M1()
    assert reference.reward_profile == 'reference'
    assert 'campaign_stage' not in reference._config
    assert reference._config.reward_config.scales.feet_phase == 1.


def test_command_sampling_is_uniform_over_bins_and_discrete_world_headings_with_explicit_zero():
    env = campaign().make_campaign_env(stage())
    commands = np.asarray(jax.jit(jax.vmap(env.sample_command))(
        jax.random.split(jax.random.PRNGKey(12), 8192)))
    speeds = np.linalg.norm(commands[:, :2], axis=1)
    zero = speeds == 0
    assert 0.27 < zero.mean() < 0.33
    assert np.all(commands[:, 2] == 0)
    moving = speeds[~zero]
    assert np.all(((moving >= 0.1 - 1e-6) & (moving <= 0.2 + 1e-6)) |
                  ((moving >= 0.4 - 1e-6) & (moving <= 0.6 + 1e-6)))
    assert 0.47 < (moving < 0.3).mean() < 0.53
    assert np.mean(moving[moving < 0.3]) == pytest.approx(0.15, abs=0.003)
    assert np.mean(moving[moving > 0.3]) == pytest.approx(0.5, abs=0.006)
    angles = np.rad2deg(np.arctan2(commands[~zero, 1], commands[~zero, 0]))
    assert np.all(np.min(np.abs(((angles[:, None] - np.array([0, 90, 180, -90]) + 180) % 360) - 180), axis=1) < 1e-4)


@pytest.mark.parametrize('changes', [
    {'zero_probability': -0.1}, {'zero_probability': float('nan')},
    {'speed_bins': []}, {'speed_bins': [[0.3, 0.1]]}, {'speed_bins': [[0., 0.2]]},
    {'speed_bins': [[0.1, float('inf')]]}, {'headings_deg': []},
    {'headings_deg': [float('nan')]}, {'resample_steps': 0}, {'resample_steps': 1.5},
])
def test_invalid_command_distributions_are_rejected(changes):
    spec = stage()
    spec['command'].update(changes)
    with pytest.raises(ValueError):
        campaign().make_campaign_env(spec)


@pytest.fixture(scope='module')
def flat_env():
    return campaign().make_campaign_env(stage())


@pytest.fixture(scope='module')
def flat_state(flat_env):
    return jax.jit(flat_env.reset)(jax.random.PRNGKey(42))


def test_reset_sets_world_command_and_yaw_range_without_new_obs(flat_env, flat_state):
    state = flat_state
    assert state.obs['state'].shape == (103,)
    assert bool(state.info['world_cmd_enabled'])
    assert int(state.info['terrain_id']) == 0 and int(state.info['command_age']) == 0
    yaw = np.rad2deg(np.arctan2(state.data.xmat[flat_env._gait_pelvis_id, 1, 0],
                              state.data.xmat[flat_env._gait_pelvis_id, 0, 0]))
    assert -10.0001 <= yaw <= 10.0001
    assert flat_env._config.campaign_stage.reset_yaw_range_deg == [-10., 10.]
    np.testing.assert_allclose(state.obs['state'][9:12], state.info['command'])


def test_world_override_changes_only_command_slots_uses_yaw_not_roll_pitch(flat_env, flat_state):
    # Full pose includes roll and pitch; projection must use yaw only.
    from mujoco import mjx
    yaw, pitch, roll = np.deg2rad([90., 20., -15.])
    cy, sy, cp, sp, cr, sr = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(roll / 2), np.sin(roll / 2)
    quat = jnp.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                      cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])
    data = mjx.kinematics(flat_env.mjx_model, flat_state.data.replace(qpos=flat_state.data.qpos.at[3:7].set(quat)))
    state = flat_state.replace(data=data)
    changed = flat_env.set_world_command(state, (0.7, 0., 0.))
    np.testing.assert_allclose(changed.info['world_cmd'], [0.7, 0.], atol=1e-6)
    np.testing.assert_allclose(changed.info['command'], [0., -0.7, 0.], atol=1e-6)
    np.testing.assert_allclose(changed.obs['state'][9:12], [0., -0.7, 0.], atol=1e-6)
    np.testing.assert_array_equal(changed.obs['state'][:9], state.obs['state'][:9])
    np.testing.assert_array_equal(changed.obs['state'][12:], state.obs['state'][12:])
    np.testing.assert_array_equal(changed.info['phase'], state.info['phase'])
    np.testing.assert_array_equal(changed.info['phase_dt'], state.info['phase_dt'])
    stopped = jax.jit(flat_env.set_world_command)(changed, jnp.zeros(3))
    np.testing.assert_array_equal(stopped.info['command'], 0.)


@pytest.mark.parametrize('value', [(0., 0., 0.2), (float('nan'), 0., 0.), (0.2, 0.)])
def test_invalid_fixed_world_commands_are_rejected(value):
    with pytest.raises(ValueError):
        campaign().make_campaign_env(stage(), fixed_command=value)


@pytest.mark.parametrize('bounds', [[10., -10.], [0.], [float('nan'), 10.]])
def test_invalid_reset_yaw_ranges_are_rejected(bounds):
    with pytest.raises(ValueError):
        campaign().make_campaign_env(stage(reset_yaw_range_deg=bounds))


def test_real_step_resamples_on_own_clock_not_upstream_500(flat_env, flat_state):
    step_fn = jax.jit(flat_env.step)
    initial = flat_env.set_world_command(flat_state, (0.8, 0., 0.))
    action = jnp.zeros(29)
    # Upstream's random command clock must not leak into the campaign.
    early = initial.replace(info={**initial.info, 'step': jnp.int32(501), 'command_age': jnp.int32(1)})
    kept = step_fn(early, action)
    np.testing.assert_allclose(kept.info['world_cmd'], [0.8, 0.], atol=1e-6)
    assert int(kept.info['command_age']) == 2
    due = initial.replace(info={**initial.info, 'command_age': jnp.int32(2)})
    sampled = step_fn(due, action)
    assert int(sampled.info['command_age']) == 0
    assert not np.allclose(sampled.info['world_cmd'], [0.8, 0.])
    np.testing.assert_allclose(sampled.obs['state'][9:12], sampled.info['command'], atol=1e-6)
    np.testing.assert_allclose(kept.info['command'], flat_env._local_world_command(kept.data, kept.info['world_cmd']), atol=1e-6)
    np.testing.assert_allclose(kept.obs['state'][99:103], np.r_[np.cos(kept.info['phase']), np.sin(kept.info['phase'])], atol=1e-6)
    np.testing.assert_array_equal(kept.obs['state'][70:99], action)
    # Upstream mutates dictionaries internally; campaign must not mutate its input.
    assert int(early.info['command_age']) == 1 and int(early.info['step']) == 501
    assert np.isfinite(float(sampled.reward))


def mixed_stage(**changes):
    return stage(terrain='mixed', categories=['flat', 'gentle_slopes'],
                 category_weights=[0.2, 0.8],
                 category_difficulties={'flat': 0., 'gentle_slopes': 0.8}, **changes)


def test_mixed_factory_uses_weighted_actual_lanes_and_independent_difficulty():
    from src.envs.g1_m1_terrain import G1TerrainM1
    cfg = terrain_config()
    original = copy.deepcopy(cfg)
    env = campaign().make_campaign_env(mixed_stage(), cfg)
    assert isinstance(env, G1TerrainM1)
    assert env.categories == ('flat', 'gentle_slopes')
    assert cfg == original
    draws = np.asarray(jax.jit(jax.vmap(env._sample_lane))(
        jax.random.split(jax.random.PRNGKey(3), 4096)))
    assert 0.77 < (draws == 1).mean() < 0.83
    x, dx = 5., 1.
    y = float(env.spawn_y[1])
    slope = float(env.ground_height(x + dx, y) - env.ground_height(x, y)) / dx
    assert slope == pytest.approx(0.04 + 0.8 * (0.18 - 0.04), abs=1e-5)
    assert float(env.ground_height(x, float(env.spawn_y[0]))) == pytest.approx(0., abs=1e-6)


@pytest.mark.parametrize('weights', [[1.], [[0.2, 0.8]], [-0.1, 1.1], [0., 0.],
                                      [float('nan'), 1.], [1., 1.]])
def test_invalid_lane_probabilities_are_rejected(weights):
    with pytest.raises(ValueError, match='weight|probab'):
        campaign().make_campaign_env(dict(mixed_stage(), category_weights=weights), terrain_config())


@pytest.mark.parametrize('difficulties', [{'flat': -0.1}, {'gentle_slopes': 1.1},
                                           {'flat': float('nan')}, {'unknown': 0.2}])
def test_invalid_category_difficulty_is_rejected(difficulties):
    with pytest.raises(ValueError, match='difficult'):
        campaign().make_campaign_env(dict(mixed_stage(), category_difficulties=difficulties), terrain_config())


@pytest.fixture(scope='module')
def steep_env():
    spec = stage(terrain='mixed', categories=['flat', 'steep_slopes_obstacles'],
                 category_weights=[0., 1.], category_difficulties={'flat': 0., 'steep_slopes_obstacles': 0.3},
                 reset_yaw_range_deg=[70., 80.])
    # Even an all-zero general command schedule must not cause standing uphill.
    spec['command']['zero_probability'] = 1.
    cfg = terrain_config()
    cfg['terrain']['categories']['steep_slopes_obstacles']['max_heading_deviation_deg'] = 5.
    return campaign().make_campaign_env(spec, cfg)


@pytest.fixture(scope='module')
def steep_state(steep_env):
    return jax.jit(steep_env.reset)(jax.random.PRNGKey(9))


def test_actual_weighted_reset_retains_terrain_keys_and_reposes_clearance_after_yaw(steep_env, steep_state):
    state = steep_state
    assert int(state.info['terrain_id']) == 1
    assert bool(state.info['world_cmd_enabled']) and int(state.info['command_age']) == 0
    assert state.obs['state'].shape == (103,)
    assert float(steep_env.sole_clearance(state.data)) == pytest.approx(0.025, abs=1e-4)
    yaw = np.rad2deg(np.arctan2(state.data.xmat[steep_env._gait_pelvis_id, 1, 0],
                              state.data.xmat[steep_env._gait_pelvis_id, 0, 0]))
    assert 70. <= yaw <= 80.
    assert np.linalg.norm(np.asarray(state.info['world_cmd'])) >= 0.25


def test_steep_sampling_always_bounded_positive_uphill_without_zero_or_flat_anchor(steep_env):
    commands = np.asarray(jax.jit(jax.vmap(lambda key: steep_env.sample_campaign_command(key, jnp.int32(1))))(
        jax.random.split(jax.random.PRNGKey(5), 4096)))
    speeds = np.linalg.norm(commands[:, :2], axis=1)
    assert np.all(speeds >= 0.25 - 1e-6) and np.all(speeds <= 0.7 + 1e-6)
    assert np.all(commands[:, 0] > 0) and np.all(commands[:, 2] == 0)
    assert np.max(np.abs(np.rad2deg(np.arctan2(commands[:, 1], commands[:, 0])))) <= 5.0001


@pytest.mark.parametrize('command', [(0., 0., 0.), (-0.5, 0., 0.), (0.2, 0.3, 0.), (0.5, 0., 0.1)])
def test_steep_evaluation_rejects_invalid_fixed_command(command):
    spec = stage(terrain='mixed', categories=['steep_slopes_obstacles'], category_weights=[1.],
                 category_difficulties={'steep_slopes_obstacles': 0.2})
    with pytest.raises(ValueError):
        campaign().make_campaign_env(spec, terrain_config(), fixed_command=command,
                                     eval_category='steep_slopes_obstacles')


def test_steep_runtime_override_rejects_invalid_case_instead_of_substituting(steep_env, steep_state):
    with pytest.raises(ValueError, match='uphill'):
        steep_env.set_world_command(steep_state, (0., 0., 0.))


def test_flat_tracking_reward_uses_fixed_world_xy_even_when_robot_tilts(flat_env, flat_state):
    from mujoco import mjx
    # Pitching must not change the physical world-XY tracking objective.
    qpos = flat_state.data.qpos.at[3:7].set(jnp.array([np.cos(0.3), 0., np.sin(0.3), 0.]))
    qvel = flat_state.data.qvel.at[:6].set(jnp.array([0.5, -0.1, 0.3, 0., 0., 0.]))
    data = jax.jit(lambda d: mjx.forward(flat_env.mjx_model, d))(flat_state.data.replace(qpos=qpos, qvel=qvel))
    state = flat_env.set_world_command(flat_state.replace(data=data), (0.7, 0., 0.))
    terms = flat_env._get_reward(data, jnp.zeros(29), state.info, state.metrics,
                                 jnp.bool_(False), jnp.zeros(2, bool), jnp.ones(2, bool))
    delta = flat_env.get_global_linvel(data, 'pelvis')[:2] - jnp.array([0.7, 0.])
    expected = jnp.exp(-jnp.sum(delta ** 2) / flat_env._config.reward_config.tracking_sigma)
    assert float(terms['tracking_lin_vel']) == pytest.approx(float(expected), abs=1e-6)


def test_forward_anchor_mixes_only_moving_atom_and_leaves_zero_probability_unchanged():
    spec = stage()
    spec['command'].update(forward_anchor_probability=0.4, forward_speed_bins=[[0.8, 1.2]])
    env = campaign().make_campaign_env(spec)
    commands = np.asarray(jax.jit(jax.vmap(env.sample_command))(
        jax.random.split(jax.random.PRNGKey(88), 8192)))
    speeds = np.linalg.norm(commands[:, :2], axis=1)
    zero, anchor = speeds == 0, speeds > 0.7
    assert 0.27 < zero.mean() < 0.33
    assert 0.37 < anchor.sum() / (~zero).sum() < 0.43
    np.testing.assert_array_equal(commands[anchor, 1:], 0.)
    assert np.all((commands[anchor, 0] >= 0.8) & (commands[anchor, 0] <= 1.2))


@pytest.mark.parametrize('changes', [{'forward_anchor_probability': -0.1},
                                    {'forward_anchor_probability': 1.1},
                                    {'forward_anchor_probability': 0.5},
                                    {'forward_anchor_probability': 0.5, 'forward_speed_bins': [[0., 1.]]}])
def test_invalid_anchor_spec_rejected(changes):
    spec = stage()
    spec['command'].update(changes)
    with pytest.raises(ValueError):
        campaign().make_campaign_env(spec)


def test_category_commands_select_only_that_lanes_distribution_and_skip_steep_anchor():
    spec = stage(terrain='mixed', categories=['flat', 'gentle_slopes', 'steep_slopes_obstacles'],
                 category_weights=[0.4, 0.4, 0.2], category_difficulties={})
    spec['category_commands'] = {
        'flat': dict(zero_probability=0., forward_anchor_probability=1., forward_speed_bins=[[0.8, 1.2]]),
        'gentle_slopes': dict(zero_probability=0., speed_bins=[[0.2, 0.3]], headings_deg=[90.], resample_steps=2),
        'steep_slopes_obstacles': dict(zero_probability=1., forward_anchor_probability=1., forward_speed_bins=[[1., 2.]])}
    env = campaign().make_campaign_env(spec, terrain_config())
    keys = jax.random.split(jax.random.PRNGKey(8), 256)
    sample = jax.jit(jax.vmap(env.sample_campaign_command, in_axes=(0, None)))
    flat, slope, steep = (np.asarray(sample(keys, lane)) for lane in range(3))
    assert np.all((flat[:, 0] >= 0.8) & (flat[:, 0] <= 1.2))
    np.testing.assert_array_equal(flat[:, 1:], 0.)
    assert np.all((slope[:, 1] >= 0.2) & (slope[:, 1] <= 0.3))
    np.testing.assert_allclose(slope[:, 0], 0., atol=1e-7)
    speeds = np.linalg.norm(steep[:, :2], axis=1)
    assert np.all((speeds >= 0.25) & (speeds <= 0.7))


def test_explicit_lane_reset_has_same_campaign_keys_and_yaw_contract(steep_env, steep_state):
    state = jax.jit(lambda key: steep_env.reset_on_lane(key, 0))(jax.random.PRNGKey(2))
    assert state.info.keys() == steep_state.info.keys()
    assert int(state.info['terrain_id']) == 0
    assert int(state.info['command_age']) == 0
    # Zero probability is 1 on the flat lane, but not the steep lane.
    np.testing.assert_array_equal(state.info['world_cmd'], 0.)
    yaw = np.rad2deg(np.arctan2(state.data.xmat[steep_env._gait_pelvis_id, 1, 0],
                              state.data.xmat[steep_env._gait_pelvis_id, 0, 0]))
    assert 70. <= yaw <= 80.
    assert float(steep_env.sole_clearance(state.data)) == pytest.approx(0.025, abs=1e-4)


def test_category_resample_period_is_used_in_real_step(flat_state):
    spec = stage(category_commands={'flat': {'resample_steps': 1, 'zero_probability': 1.}})
    env = campaign().make_campaign_env(spec)
    initial = env.set_world_command(flat_state, (0.8, 0., 0.))
    sampled = jax.jit(env.step)(initial, jnp.zeros(29))
    assert int(sampled.info['command_age']) == 0
    np.testing.assert_array_equal(sampled.info['world_cmd'], 0.)


@pytest.mark.parametrize('changes', [{'terrain': 'unknown'}, {'categories': ['flat', 'flat']},
                                     {'categories': ['gentle_slopes']}, {'category_weights': [0.]},
                                     {'difficulty': float('nan')}, {'difficulty': 1.1},
                                     {'category_commands': {'not_a_lane': {}}}])
def test_invalid_stage_is_rejected_without_silent_flat_fallback(changes):
    with pytest.raises(ValueError):
        campaign().make_campaign_env(stage(**changes))


@pytest.mark.parametrize('difficulties', [{'flat': -0.1}, {'flat': float('nan')}, {'unknown': 0.2}])
def test_flat_also_validates_category_difficulty(difficulties):
    with pytest.raises(ValueError, match='difficult'):
        campaign().make_campaign_env(stage(category_difficulties=difficulties))


def test_fixed_eval_world_direction_outside_training_bins_never_resamples(flat_state):
    env = campaign().make_campaign_env(stage(), fixed_command=(-0.9, 0.4, 0.))
    sample = env.sample_campaign_command(jax.random.PRNGKey(7), 0)
    np.testing.assert_allclose(sample, [-0.9, 0.4, 0.], atol=1e-6)
    initial = env.set_world_command(flat_state, sample)
    initial = initial.replace(info={**initial.info, 'step': jnp.int32(900), 'command_age': jnp.int32(900)})
    result = jax.jit(env.step)(initial, jnp.zeros(29))
    np.testing.assert_allclose(result.info['world_cmd'], [-0.9, 0.4], atol=1e-6)
    np.testing.assert_allclose(result.obs['state'][9:12], result.info['command'], atol=1e-6)


def test_mixed_real_step_timeout_autoreset_keeps_static_keys_and_terminal_obs(steep_env):
    from src.envs.g1_m1 import training_wrapper
    wrapped = training_wrapper(steep_env, episode_length=1, action_repeat=1)
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(19), 1))
    result = jax.jit(wrapped.step)(state, jnp.zeros((1, 29)))
    assert result.info.keys() == state.info.keys()
    assert int(result.info['terrain_id'][0]) == 1
    assert int(result.info['command_age'][0]) == 0
    assert float(result.info['truncation'][0]) == 1.
    assert float(result.done[0]) == 1.
    assert result.obs['state'].shape == result.obs['timeout_state'].shape == (1, 103)
    assert np.isfinite(np.asarray(result.obs['timeout_state'])).all()
    assert float(result.data.time[0]) == 0.
    assert bool(result.info['world_cmd_enabled'][0])
    assert np.linalg.norm(np.asarray(result.info['world_cmd'][0])) >= 0.25


@pytest.mark.parametrize('command', [(0., 0., 0.), (-0.5, 0., 0.), (0.5, 0.2, 0.), (0.5, 0., 0.1)])
def test_jitted_steep_evaluator_override_rejects_invalid_commands(steep_env, steep_state, command):
    with pytest.raises(Exception, match='uphill|zero.yaw|Campaign world'):
        result = jax.jit(steep_env.set_world_command)(steep_state, jnp.asarray(command))
        jax.block_until_ready(result)


def test_valid_jitted_steep_override_and_callback_free_training_path(steep_env, steep_state):
    result = jax.jit(steep_env.set_world_command)(steep_state, jnp.array([0.5, 0., 0.]))
    np.testing.assert_allclose(result.info['world_cmd'], [0.5, 0.], atol=1e-6)
    np.testing.assert_allclose(result.obs['state'][9:12], result.info['command'], atol=1e-6)
    assert not jax.make_jaxpr(steep_env.reset)(jax.random.PRNGKey(1)).effects
    assert not jax.make_jaxpr(steep_env.step)(steep_state, jnp.zeros(29)).effects
