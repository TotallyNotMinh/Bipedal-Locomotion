"""Recovery shaping contracts, not evidence of policy learning or convergence."""

from dataclasses import asdict

import jax
from jax import numpy as jnp
import numpy as np
import pytest

from src.envs import humanlike_reward as reward


def sample_inputs(command=(0.2, 0., 0.)):
    phase = jnp.array([1.6 * jnp.pi, 0.6 * jnp.pi])
    command = jnp.asarray(command)
    target = reward.gait_targets(phase, command, jnp.zeros(2))
    return dict(phase=phase, command=command, terrain_rise=jnp.zeros(2),
                foot_clearance=target['clearance'], foot_velocity=jnp.zeros((2, 3)),
                contact=target['stance'], base_velocity=command[:2], yaw_rate=command[2],
                joint_velocity=jnp.zeros(29), action=jnp.zeros(29), last_action=jnp.zeros(29),
                lateral_separation=jnp.float32(0.2), hip_pitch=jnp.array([0.2, -0.2]),
                shoulder_pitch=jnp.array([-0.1, 0.1]), done=jnp.bool_(False))


def weighted(inputs):
    terms = reward.humanlike_terms(**inputs)
    return sum(value * reward.HUMANLIKE_SCALES[name] for name, value in terms.items())


def style(inputs):
    terms = reward.humanlike_terms(**inputs)
    return sum(terms[name] * reward.HUMANLIKE_SCALES[name]
               for name in ('human_clearance', 'human_contact', 'human_arm_swing'))


def test_standing_recovery_retains_gradient_without_early_hard_cap():
    inputs = {**sample_inputs((0., 0., 0.)), 'foot_clearance': jnp.full(2, 0.025),
              'contact': jnp.zeros(2, bool)}
    costs = []
    for velocity in (0., 0.05, 0.1, 0.2, 0.5):
        candidate = {**inputs, 'base_velocity': jnp.array([velocity, 0.])}
        cost = float(reward.humanlike_terms(**candidate)['human_stand'])
        raw = velocity**2 / 0.2**2 + 0.025**2 / 0.03**2 + 1.
        assert cost == pytest.approx(raw / (1. + raw))
        costs.append(cost)
    assert all(a < b < 1. for a, b in zip(costs, costs[1:]))
    assert reward.HUMANLIKE_SCALES['human_stand'] == -0.5
    mild = {**inputs, 'base_velocity': jnp.array([0.1, 0.])}
    severe = {**inputs, 'base_velocity': jnp.array([0.5, 0.])}
    assert weighted(mild) > weighted(severe)
    assert jax.grad(lambda v: reward.humanlike_terms(
        **{**inputs, 'base_velocity': jnp.array([v, 0.])})['human_stand'])(0.5) > 0.
    yaw = reward.humanlike_terms(**{**sample_inputs((0., 0., 0.)), 'yaw_rate': 0.5})
    assert float(yaw['human_stand']) == pytest.approx(0.5)


def test_partial_command_progress_gets_style_but_idle_reverse_and_lateral_do_not():
    inputs = sample_inputs()
    correct = float(style(inputs))
    partial = float(style({**inputs, 'base_velocity': jnp.array([0.1, 0.])}))
    assert correct > partial > 0.3
    for velocity in ([0., 0.], [-0.1, 0.], [0., 0.1]):
        assert float(style({**inputs, 'base_velocity': jnp.array(velocity)})) == 0.
    expected = 0.8 * 0.5 * np.exp(-0.1**2 / 0.25**2)
    assert partial == pytest.approx(expected)
    # Tracking tolerance grows to half commanded speed above the recovery floor.
    fast = sample_inputs((1.8, 0., 0.))
    assert float(style({**fast, 'base_velocity': jnp.array([0.9, 0.])})) == pytest.approx(
        0.8 * 0.5 * np.exp(-1.))
    for yaw in (0.4, -0.4):
        turning = sample_inputs((0., 0., yaw))
        assert float(style(turning)) > float(style({**turning, 'yaw_rate': yaw / 2})) > 0.3
        assert float(style({**turning, 'yaw_rate': 0.})) == 0.
        assert float(style({**turning, 'yaw_rate': -yaw})) == 0.
    assert float(style(sample_inputs((0., 0., 0.)))) == 0.


def test_balance_and_height_incentives_do_not_reward_below_floor_or_inverted_gait():
    healthy = {**sample_inputs(), 'base_height': 0.8, 'nominal_height': 0.8, 'upright': 1.}
    terms = reward.humanlike_terms(**healthy)
    assert float(terms['human_balance']) == pytest.approx(1.)
    assert float(terms['human_height']) == 0.
    assert reward.HUMANLIKE_SCALES['human_balance'] == 2.
    assert reward.HUMANLIKE_SCALES['human_height'] == -3.
    assert float(weighted(healthy)) == pytest.approx(2.8)
    tilted = {**healthy, 'upright': 0.5}
    assert float(reward.humanlike_terms(**tilted)['human_balance']) == pytest.approx(0.25)
    low = {**healthy, 'base_height': 0.24}
    low_terms = reward.humanlike_terms(**low)
    assert float(low_terms['human_height']) == pytest.approx(0.5)
    assert float(low_terms['human_balance']) == pytest.approx(np.exp(-((0.24 - 0.8) / 0.25)**2))
    assert weighted(healthy) > weighted(low)
    # These are reward inputs only: even an allegedly alive, ideal-foot gait
    # below ground must have a negative human-weighted objective.
    for height in (0., -0.01, -1.):
        underground = {**healthy, 'base_height': height}
        underground_terms = reward.humanlike_terms(**underground)
        assert float(underground_terms['human_balance']) == 0.
        assert float(underground_terms['human_height']) == 1.
        assert float(style(underground)) == 0.
        assert float(weighted(underground)) < 0.
    for up in (0., -0.2, -1.):
        invalid = {**healthy, 'upright': up}
        assert float(reward.humanlike_terms(**invalid)['human_balance']) == 0.
        assert float(style(invalid)) == 0.
        assert weighted(healthy) > weighted(invalid)
    terminal = reward.humanlike_terms(**{**low, 'done': True})
    for name, value in terminal.items():
        if reward.HUMANLIKE_SCALES[name] > 0.:
            assert float(value) == 0.
    assert float(terminal['human_height']) == pytest.approx(0.5)


def test_feet_width_penalizes_near_collision_and_crossover_without_normal_width_cost():
    inputs = sample_inputs()
    for separation in (0.15, 0.2, 0.4):
        terms = reward.humanlike_terms(**{**inputs, 'lateral_separation': separation})
        assert float(terms['human_feet_width']) == pytest.approx(0., abs=1e-12)
    narrow = reward.humanlike_terms(**{**inputs, 'lateral_separation': 0.1})
    crossed = reward.humanlike_terms(**{**inputs, 'lateral_separation': -0.1})
    assert float(narrow['human_feet_width']) == pytest.approx(0.25)
    assert float(crossed['human_feet_width']) > float(narrow['human_feet_width'])
    assert reward.HUMANLIKE_SCALES['human_feet_width'] == -1.
    assert weighted({**inputs, 'lateral_separation': -0.1}) < 0.
    for separation in (-100., 100.):
        terms = reward.humanlike_terms(**{**inputs, 'lateral_separation': separation})
        assert 0. < float(terms['human_feet_width']) <= 4.


@pytest.mark.parametrize('name', ('recovery_tracking_scale', 'stand_velocity_scale',
                                 'stand_yaw_scale', 'balance_height_sigma', 'minimum_height_ratio'))
@pytest.mark.parametrize('value', (0., -0.1, float('nan'), float('inf')))
def test_recovery_configuration_rejects_nonpositive_or_nonfinite_values(name, value):
    with pytest.raises(ValueError):
        reward.HumanlikeConfig(**{name: value})


@pytest.mark.parametrize('value', (1., 1.1))
def test_minimum_height_ratio_is_strictly_less_than_one(value):
    with pytest.raises(ValueError):
        reward.HumanlikeConfig(minimum_height_ratio=value)


@pytest.fixture(scope='module')
def profiles():
    from src.envs.g1_m1 import G1M1
    reference = G1M1(fixed_command=(0., 0., 0.))
    human = G1M1(fixed_command=(0., 0., 0.), reward_profile='humanlike')
    return reference, human


def test_only_humanlike_replaces_duplicate_upstream_standing_penalty(profiles):
    from mujoco_playground._src.locomotion.g1 import joystick
    reference, human = profiles
    upstream = joystick.default_config().reward_config.scales.to_dict()
    assert reference._config.reward_config.scales.to_dict() == upstream
    expected = {**upstream, **reward.HUMANLIKE_SCALES, 'feet_phase': 0.,
                'feet_air_time': 0., 'feet_slip': 0., 'stand_still': 0.}
    assert human._config.reward_config.scales.to_dict() == expected
    assert 'humanlike_reward' not in reference._config
    np.testing.assert_array_equal(reference._init_q, human._init_q)
    np.testing.assert_array_equal(reference.mj_model.jnt_range, human.mj_model.jnt_range)
    assert reference._config.sim_dt == human._config.sim_dt
    assert reference._config.ctrl_dt == human._config.ctrl_dt


@pytest.fixture(scope='module')
def human_state(profiles):
    return profiles[1].reset(jax.random.PRNGKey(29))


def test_actual_features_populate_pelvis_terrain_height_nominal_height_and_torso_up(
        profiles, human_state, monkeypatch):
    _, human = profiles
    state = human_state
    # Evaluate an analytic non-flat floor at the pelvis XY, not at a foot
    # or the world origin. The environment's actual data supplies body height.
    floor = lambda x, y: 0.1 * x + 0.2 * y + 0.03
    monkeypatch.setattr(human, 'ground_height', floor)
    features = human._humanlike_inputs(state.data, state.info)
    pelvis = state.data.xpos[human.mj_model.body('pelvis').id]
    np.testing.assert_allclose(features['base_height'], pelvis[2] - floor(*pelvis[:2]), atol=1e-6)
    np.testing.assert_allclose(features['nominal_height'], human._init_q[2], atol=1e-6)
    np.testing.assert_allclose(features['upright'], human.get_gravity(state.data, 'torso')[-1], atol=1e-6)
    torso = state.data.xmat[human.mj_model.body('torso_link').id]
    np.testing.assert_allclose(features['upright'], torso[2, 2], atol=1e-6)
    assert tuple(state.obs['state'].shape) == (103,)
    assert human.action_size == 29


def test_experimental_version_and_effective_scales_are_recorded_in_env_config(profiles):
    import json
    _, human = profiles
    assert getattr(reward, 'REWARD_VERSION', None) == 'heuristic_v2_recovery'
    metadata = human._config.humanlike_reward.to_dict()
    assert metadata['version'] == reward.REWARD_VERSION
    for name, value in asdict(reward.DEFAULT_CONFIG).items():
        assert metadata[name] == value
    assert metadata['recovery_tracking_scale'] == 0.25
    assert metadata['stand_velocity_scale'] == 0.2
    assert metadata['stand_yaw_scale'] == 0.5
    assert metadata['balance_height_sigma'] == 0.25
    assert metadata['minimum_height_ratio'] == 0.6
    assert metadata['scales'] == human._config.reward_config.scales.to_dict()
    assert json.loads(json.dumps(metadata)) == metadata


def test_stance_aggregate_preserves_quiet_support_over_individual_restless_behaviors():
    """Keep the v1 quiet-stance ordering while replacing its saturated cost."""
    quiet = sample_inputs((0., 0., 0.))
    assert float(weighted(quiet)) == pytest.approx(2.)
    disturbances = (
        {'foot_clearance': jnp.array([0.01, 0.])},
        {'joint_velocity': jnp.full(29, 0.1)},
        {'contact': jnp.array([False, True])},
        {'foot_velocity': jnp.full((2, 3), 0.1)},
        {'action': jnp.full(29, 0.1)},
        {'base_velocity': jnp.array([0.1, 0.])},
        {'yaw_rate': 0.1},
    )
    for disturbance in disturbances:
        restless = {**quiet, **disturbance}
        assert weighted(quiet) > weighted(restless)
        assert float(style(restless)) == 0.
    marching = {**quiet, 'foot_clearance': jnp.array([0.15, 0.]),
                'contact': jnp.array([False, True]), 'joint_velocity': jnp.ones(29),
                'phase': jnp.array([0., jnp.pi])}
    assert weighted(quiet) > weighted(marching)
    assert float(style(marching)) == 0.
    terminal = reward.humanlike_terms(**{**marching, 'done': True, 'base_height': -0.1})
    assert float(terminal['human_stand']) > 0.
    assert float(terminal['human_height']) == 1.
    assert all(float(terminal[name]) == 0. for name, scale in reward.HUMANLIKE_SCALES.items() if scale > 0.)


def test_recovery_terms_jit_vmap_finite_across_standing_turning_falls_and_terminal():
    healthy = {**sample_inputs(), 'base_height': jnp.float32(0.8),
               'nominal_height': jnp.float32(0.8), 'upright': jnp.float32(1.)}
    cases = [healthy,
             {**healthy, 'base_velocity': jnp.array([0.1, 0.])},
             {**healthy, 'base_height': jnp.float32(-0.1)},
             {**healthy, 'upright': jnp.float32(-1.)},
             {**healthy, 'done': jnp.bool_(True)},
             {**healthy, **sample_inputs((0., 0., 0.))},
             {**healthy, **sample_inputs((0., 0., -0.4))}]
    batched = jax.tree.map(lambda *xs: jnp.stack(xs), *cases)
    result = jax.jit(jax.vmap(lambda x: reward.humanlike_terms(**x)))(batched)
    assert set(result) == set(reward.HUMANLIKE_SCALES)
    for name, values in result.items():
        assert values.shape == (len(cases),)
        assert np.isfinite(np.asarray(values)).all()
        assert np.all(np.asarray(values) >= 0.)
        limit = 4. if name in ('human_stance_slip', 'human_feet_width', 'human_action_rate') else 1.
        assert np.all(np.asarray(values) <= limit)
        for index, case in enumerate(cases):
            np.testing.assert_allclose(values[index], reward.humanlike_terms(**case)[name], atol=1e-6)
        if reward.HUMANLIKE_SCALES[name] > 0.:
            assert float(values[4]) == 0.
    assert float(result['human_contact'][5]) == 0.
    assert float(result['human_contact'][6]) > 0.


def test_actual_reward_inputs_and_outputs_compile_without_changing_103_29_contract(profiles, human_state):
    _, human = profiles
    state = human_state
    features = jax.jit(human._humanlike_inputs)(state.data, state.info)
    assert all(np.isfinite(np.asarray(value)).all() for value in features.values())
    action = jnp.zeros(human.action_size)
    contacts = jnp.ones(2, bool)
    eager = human.humanlike_reward(state.data, action, state.info, False, contacts)
    compiled = jax.jit(human.humanlike_reward)(state.data, action, state.info, False, contacts)
    inputs = {**features, 'action': action, 'done': jnp.bool_(False), 'contact': contacts}
    batched = jax.tree.map(lambda x: jnp.stack([x, x]), inputs)
    vectorized = jax.jit(jax.vmap(lambda x: reward.humanlike_terms(**x)))(batched)
    assert set(compiled) == set(reward.HUMANLIKE_SCALES)
    for name, value in compiled.items():
        assert np.isfinite(np.asarray(value)).all()
        np.testing.assert_allclose(value, eager[name], atol=1e-6)
        np.testing.assert_allclose(vectorized[name], value, atol=1e-6)
    assert state.obs['state'].shape == (103,)
    assert action.shape == (29,)
