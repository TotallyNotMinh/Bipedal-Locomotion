"""periodic_v3 environment and network contracts (plan sections 1, 2, 5.1)."""

import json
import math
from pathlib import Path

import jax
from jax import numpy as jnp
import numpy as np
import pytest

from src.envs import periodic_v3_reward as v3
from src.envs.g1_v3 import G1PeriodicV3, RIGHT_HIP_ROLL_RANGE, V3Stage

ROOT = Path(__file__).resolve().parents[1]
ALL_MODES = dict(stand=0.25, walk=0.25, run=0.25, hop=0.25)


@pytest.fixture(scope='module')
def env():
    return G1PeriodicV3(V3Stage(mode_probabilities=ALL_MODES, segment_seconds=(0.1, 0.2), reset_noise=1.0))


@pytest.fixture(scope='module')
def reset(env):
    return jax.jit(env.reset)


@pytest.fixture(scope='module')
def step(env):
    return jax.jit(env.step)


def test_right_hip_roll_mirrors_left_and_soft_limits_refresh(env):
    m = env.mj_model
    left = m.jnt_range[m.joint('left_hip_roll_joint').id]
    right = m.jnt_range[m.joint('right_hip_roll_joint').id]
    np.testing.assert_allclose(right, RIGHT_HIP_ROLL_RANGE)
    np.testing.assert_allclose(right, -left[::-1], atol=1e-4)
    idx = m.joint('right_hip_roll_joint').qposadr[0] - 7
    assert env._soft_uppers[idx] < 0.53 and env._soft_lowers[idx] < -2.8
    np.testing.assert_allclose(np.asarray(env.mjx_model.jnt_range), m.jnt_range)


def test_reward_scales_replace_upstream_and_config_records_version(env):
    assert env._config.reward_config.scales.to_dict() == v3.SCALES
    record = env._config.periodic_v3.to_dict()
    assert record['version'] == 'periodic_v3' and record['stage']['reset_noise'] == 1.0
    json.dumps(record)


@pytest.mark.parametrize('seed', range(4))
def test_reset_contract_obs_layout_and_feet_on_floor(env, reset, seed):
    state = reset(jax.random.PRNGKey(seed))
    obs = np.asarray(state.obs['state'])
    assert obs.shape == (106,) and np.isfinite(obs).all() and float(state.done) == 0.
    np.testing.assert_allclose(obs[9:12], state.info['command'])
    phase = np.asarray(state.info['phase'])
    np.testing.assert_allclose(obs[99:103], np.concatenate([np.cos(phase), np.sin(phase)]), atol=1e-6)
    assert float(jnp.min(env._sole_heights(state.data))) == pytest.approx(0.001, abs=2e-3)
    assert float(env._pelvis_height(state.data)) > 0.5


def test_termination_low_pelvis_and_tilt_but_not_nominal(env, reset):
    from mujoco import mjx
    state = reset(jax.random.PRNGKey(0))
    assert not bool(env._get_termination(state.data))
    low = mjx.forward(env.mjx_model, state.data.replace(qpos=state.data.qpos.at[2].set(0.3)))
    assert bool(env._get_termination(low))
    angle = math.radians(70)
    tilt_q = jnp.array([math.cos(angle / 2), math.sin(angle / 2), 0., 0.])
    tilted = mjx.forward(env.mjx_model, state.data.replace(qpos=state.data.qpos.at[3:7].set(tilt_q)))
    assert bool(env._get_termination(tilted))


def test_sampler_matches_stage_distribution(env):
    keys = jax.random.split(jax.random.PRNGKey(3), 4000)
    mode, command, steps, lift = jax.vmap(env.sample_mode_command)(keys)
    mode, command, steps, lift = map(np.asarray, (mode, command, steps, lift))
    assert np.all(lift == 0)  # no single-leg modes in this stage
    speed = np.linalg.norm(command[:, :2], axis=1)
    stand = (mode == v3.MODE_STAND)
    hop = mode == v3.MODE_HOP
    run = (mode == v3.MODE_LOCO) & (speed >= 1.8 - 1e-6)
    walk = (mode == v3.MODE_LOCO) & ~run
    for share in (stand.mean(), hop.mean(), run.mean(), walk.mean()):
        assert abs(share - 0.25) < 0.04
    assert np.all(command[stand] == 0)
    assert np.all(command[hop, 1:] == 0) and np.all((command[hop, 0] >= 0) & (command[hop, 0] <= 0.8))
    assert np.all((speed[walk] >= 0.1 - 1e-6) & (speed[walk] <= 0.6 + 1e-6))
    assert np.all((command[run, 0] >= 1.8) & (command[run, 0] <= 2.5))
    assert steps.min() >= 5 and steps.max() <= 10


def test_fixed_hop_mode_starts_synchronized_and_fixed_stand_freezes_clock():
    hop = G1PeriodicV3(V3Stage(), fixed_command=(0.2, 0., 0.), fixed_mode='hop')
    state = jax.jit(hop.reset)(jax.random.PRNGKey(1))
    assert int(state.info['v3_mode']) == v3.MODE_HOP
    assert abs(float(v3.wrap_angle(state.info['phase'][1] - state.info['phase'][0]))) < 1e-5
    stand = G1PeriodicV3(V3Stage(), fixed_command=(0., 0., 0.))
    s0 = jax.jit(stand.reset)(jax.random.PRNGKey(2))
    s1 = jax.jit(stand.step)(s0, jnp.zeros(29))
    np.testing.assert_allclose(s1.info['phase'], s0.info['phase'], atol=1e-6)
    np.testing.assert_allclose(s1.info['command'], 0.)


def test_step_keeps_structure_finite_rewards_and_resamples_with_ramp(env, reset, step):
    state = reset(jax.random.PRNGKey(5))
    metric_keys = set(state.metrics)
    max_delta = np.array([env.stage.linear_accel, env.stage.linear_accel, env.stage.yaw_accel]) * env.dt
    for _ in range(30):
        prev = np.asarray(state.info['command'])
        state = step(state, jnp.zeros(29))
        assert set(state.metrics) == metric_keys and np.isfinite(float(state.reward))
        assert np.all(np.abs(np.asarray(state.info['command']) - prev) <= max_delta + 1e-5)
        obs = np.asarray(state.obs['state'])
        assert obs.shape == (106,)
        np.testing.assert_allclose(obs[9:12], state.info['command'], atol=1e-6)
        if float(state.done):
            break


@pytest.mark.parametrize('name', ['S1', 'S2', 'S3', 'S4', 'S3_style'])
def test_stage_files_parse(name):
    stage = V3Stage.from_dict(json.loads((ROOT / f'configs/stages/periodic_v3_{name}.json').read_text()))
    assert stage.id == name


def test_style_stage_raises_height_target_and_keeps_obs_layout(env):
    s3 = V3Stage.from_dict(json.loads((ROOT / 'configs/stages/periodic_v3_S3.json').read_text()))
    style = G1PeriodicV3(V3Stage.from_dict(
        json.loads((ROOT / 'configs/stages/periodic_v3_S3_style.json').read_text())))
    # Default: the target is the 'knees_bent' keyframe height (crouched, ~0.755 m).
    assert env.nominal_height == env.keyframe_height and 0.74 < env.keyframe_height < 0.77
    assert style.nominal_height == pytest.approx(0.78) and style.keyframe_height == env.keyframe_height
    assert style.gait.knee_stance_max == 0.5 and style.gait.walk_freq_base == 0.85
    assert style.gait.track_sigma_min == s3.gait_overrides['track_sigma_min']  # S3 overrides kept
    # Same observation layout as S3, so an S3 checkpoint warm-starts.
    assert (style.state_dim, style.privileged_dim) == (env.state_dim, env.privileged_dim)
    assert style._v3_record()['nominal_height'] == pytest.approx(0.78)


def test_stage_rejects_implausible_height_target():
    with pytest.raises(ValueError):
        V3Stage(nominal_height=1.2)
    assert V3Stage().nominal_height is None


def test_stage_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        V3Stage(mode_probabilities=dict(stand=0.5, walk=0.6, run=0., hop=0.))
    with pytest.raises(ValueError):
        V3Stage.from_dict({'unknown_key': 1})


def test_network_512_256_128_outputs_58_and_parameter_counts():
    from scripts.train_kaggle import m1_network_factory, network_spec
    spec = network_spec((512, 256, 128), (512, 256, 128))
    from brax.training.acme import running_statistics, specs
    nets = m1_network_factory(spec)({'state': (103,)}, 29, preprocess_observations_fn=running_statistics.normalize)
    key = jax.random.PRNGKey(0)
    policy = nets.policy_network.init(key)
    value = nets.value_network.init(key)
    count = lambda tree: sum(int(np.prod(x.shape)) for x in jax.tree.leaves(tree))
    assert count(policy) == 224_954 and count(value) == 217_601
    norm = running_statistics.init_state({'state': specs.Array((103,), jnp.dtype('float32'))})
    out = nets.policy_network.apply(norm, policy, {'state': jnp.zeros((5, 103))})
    assert out.shape == (5, 58)
    with pytest.raises(ValueError):
        network_spec((512, 0), None)


def test_privileged_critic_obs_and_timeout_wrapper_keys(env, reset):
    from src.envs.g1_m1 import training_wrapper
    from src.envs.g1_v3 import PRIVILEGED, PRIVILEGED_DIM
    state = reset(jax.random.PRNGKey(0))
    priv = np.asarray(state.obs[PRIVILEGED])
    assert priv.shape == (PRIVILEGED_DIM,) and np.isfinite(priv).all()
    np.testing.assert_allclose(priv[:106], state.obs['state'])
    wrapped = training_wrapper(env, 1000, 1)
    ws = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(1), 2))
    assert set(ws.obs) == {'state', PRIVILEGED, 'timeout_state', 'timeout_' + PRIVILEGED}
    ws = jax.jit(wrapped.step)(ws, jnp.zeros((2, 29)))
    assert ws.obs['timeout_' + PRIVILEGED].shape == (2, PRIVILEGED_DIM)
    assert ws.obs['state'].shape == (2, 106)


def test_v32_velocity_filter_state_is_tracked(env, reset, step):
    state = reset(jax.random.PRNGKey(7))
    assert state.info['v3_vel_filt'].shape == (3,)
    for _ in range(5):
        state = step(state, jnp.zeros(env.action_size))
    assert jnp.isfinite(state.info['v3_vel_filt']).all()


@pytest.mark.parametrize('fixed_mode,lift,hop1', [('stand_left', (0., 1.), 0.), ('hop_right', (1., 0.), 1.),
                                                  (None, (0., 0.), 0.)])
def test_v37_single_leg_lift_inputs(fixed_mode, lift, hop1):
    e = G1PeriodicV3(V3Stage(), fixed_command=(0., 0., 0.) if fixed_mode else (0.5, 0., 0.), fixed_mode=fixed_mode)
    state = jax.jit(e.reset)(jax.random.PRNGKey(0))
    state = jax.jit(e.step)(state, jnp.zeros(29))
    obs = np.asarray(state.obs['state'])
    np.testing.assert_allclose(obs[103:106], [*lift, hop1])
    np.testing.assert_allclose(np.asarray(state.info['v3_lift']), lift)


def test_v37_sampler_single_leg_modes_pick_one_side():
    e = G1PeriodicV3(V3Stage(mode_probabilities=dict(stand=0., walk=0., run=0., hop=0., stand1=0.5, hop1=0.5),
                             hop1_vx=(0., 0.2)))
    mode, command, _, lift = map(np.asarray, jax.vmap(e.sample_mode_command)(jax.random.split(jax.random.PRNGKey(5), 2000)))
    assert set(np.unique(mode)) == {v3.MODE_STAND1, v3.MODE_HOP1}
    assert np.all(lift.sum(1) == 1) and abs(lift[:, 0].mean() - 0.5) < 0.05
    assert np.all(command[mode == v3.MODE_STAND1] == 0)
    assert np.all((command[mode == v3.MODE_HOP1, 0] >= 0) & (command[mode == v3.MODE_HOP1, 0] <= 0.2))


def test_v312_lift_air_counter_resets_on_lifted_foot_contact():
    e = G1PeriodicV3(V3Stage(gait_overrides=dict(lift_clean_s=0.7)), fixed_command=(0., 0., 0.), fixed_mode='stand_left')
    state = jax.jit(e.reset)(jax.random.PRNGKey(0))
    step = jax.jit(e.step)
    counts = []
    for _ in range(20):                  # zero action: both feet settle onto the floor
        state = step(state, jnp.zeros(29))
        counts.append(float(state.info['v3_lift_air']))
    assert min(counts) == 0. and counts[-1] < 20.
    assert float(e._lift_clean(state.info)) == 0.
