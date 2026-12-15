"""Fail-closed campaign evaluation contracts; no training is performed."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def evaluator():
    path = ROOT / 'scripts/evaluate_campaign.py'
    assert path.is_file(), 'campaign evaluator is not implemented'
    spec = importlib.util.spec_from_file_location('evaluate_campaign', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def trace(velocity=(0.5, 0.0), steps=1000, dt=0.02):
    v = np.broadcast_to(velocity, (steps, 2)).copy()
    return dict(position=np.vstack([np.zeros(2), np.cumsum(v * dt, axis=0)]),
                velocity=v, yaw=np.zeros(steps + 1), done=np.zeros(steps, dtype=bool),
                finite=np.ones(steps, dtype=bool), contact=np.ones((steps, 2), dtype=bool))


def test_forward_motion_requires_real_signed_progress():
    result = evaluator().aggregate_trial({'id': 'forward', 'command': [0.5, 0, 0]}, trace(), dt=0.02)
    assert result['success'] is True
    assert result['survived_steps'] == 1000
    assert result['segments'][0]['signed_progress_m'] == pytest.approx(10.)
    assert result['segments'][0]['mean_tracking_error_mps'] == pytest.approx(0.)


@pytest.mark.parametrize('defect', ['fall', 'idle', 'reverse', 'cross_track', 'yaw', 'nonfinite', 'contact_nan'])
def test_trial_success_is_joint_and_nonfinite_is_a_hard_failure(defect):
    data = trace()
    if defect == 'fall':
        data['done'][5] = True  # Later good samples must never erase first termination.
    elif defect in ('idle', 'reverse'):
        data = trace((0, 0) if defect == 'idle' else (-0.5, 0))
    elif defect == 'cross_track':
        data['position'][600:, 1] = 0.31
    elif defect == 'yaw':
        data['yaw'][600:] = np.deg2rad(11.)
    elif defect == 'nonfinite':
        data['velocity'][200, 0] = np.nan
    else:
        data['contact'] = data['contact'].astype(float)
        data['contact'][200, 0] = np.nan
    result = evaluator().aggregate_trial({'id': 'forward', 'command': [0.5, 0, 0]}, data, dt=0.02)
    assert result['success'] is False
    if defect == 'fall':
        assert result['survived_steps'] == 5
        assert result['first_termination_step'] == 6
    if defect in ('nonfinite', 'contact_nan'):
        assert result['finite'] is False


@pytest.mark.parametrize('velocity,drift,yaw,contact,expected', [
    ((0, 0), 0, 0, True, True),
    ((.06, 0), 0, 0, True, False),
    ((0, 0), .16, 0, True, False),
    ((0, 0), 0, 11, True, False),
    ((0, 0), 0, 0, False, False),
])
def test_standing_uses_speed_drift_yaw_and_reliable_contact(velocity, drift, yaw, contact, expected):
    data = trace(velocity)
    data['position'][:] = 0
    data['position'][700:, 0] = drift
    data['yaw'][700:] = np.deg2rad(yaw)
    data['contact'][:] = contact
    result = evaluator().aggregate_trial({'id': 'stand', 'command': [0, 0, 0]}, data, dt=.02)
    assert result['success'] is expected
    assert result['segments'][0]['kind'] == 'stand'


def test_missing_contact_is_explicit_not_invented():
    data = trace((0, 0))
    data.pop('contact')
    result = evaluator().aggregate_trial({'id': 'stand', 'command': [0, 0, 0]}, data, dt=.02)
    assert result['success'] is True
    assert result['segments'][0]['contact_coverage'] is None


def test_stop_go_requires_each_segment_and_records_stopping_evidence():
    case = {'id': 'stop_go', 'command': [.5, 0, 0],
            'sequence': [[0, [.5, 0, 0]], [300, [0, 0, 0]], [650, [.5, 0, 0]]]}
    data = trace()
    data['velocity'][300:650] = 0
    data['position'][1:] = np.cumsum(data['velocity'] * .02, axis=0)
    result = evaluator().aggregate_trial(case, data, dt=.02)
    assert result['success'] is True
    assert [s['kind'] for s in result['segments']] == ['move', 'stand', 'move']
    stop = result['segments'][1]
    assert stop['window_start_step'] == 400
    assert stop['stopped'] is True
    assert stop['stop_latency_seconds'] == 0
    rolling = evaluator().aggregate_trial(case, trace(), dt=.02)
    assert rolling['success'] is False
    assert rolling['segments'][1]['stopped'] is False


def test_traversal_threshold_is_absolute_world_x():
    case = {'id': 'steep', 'command': [.5, 0, 0], 'min_finish_x': 12.0}
    result = evaluator().aggregate_trial(case, trace(), dt=.02)
    assert result['success'] is False
    assert result['finish_x_m'] == pytest.approx(10.)
    data = trace()
    data['position'][:, 0] += 3
    assert evaluator().aggregate_trial(case, data, dt=.02)['success'] is True


@pytest.mark.parametrize('command', [[0, 0, 1], [float('nan'), 0, 0], [0, 0], [True, 0, 0]])
def test_command_validation_fails_closed(command):
    with pytest.raises(ValueError, match='command'):
        evaluator().aggregate_trial({'id': 'bad', 'command': command}, trace(), dt=.02)


def test_smoke_sequence_keeps_all_segments_with_shortened_settling():
    module = evaluator()
    case = {'id': 'stop_go', 'sequence': [[0, [.5, 0, 0]], [300, [0, 0, 0]], [650, [.5, 0, 0]]]}
    schedule = module.command_schedule(case, horizon=32, nominal_horizon=1000, smoke=True)
    assert schedule.shape == (32, 3)
    assert np.any(np.all(schedule == [0, 0, 0], axis=1))
    data = trace(steps=32)
    data['velocity'] = schedule[:, :2]
    data['position'][1:] = np.cumsum(data['velocity'] * .02, axis=0)
    result = module.aggregate_trial(case, data, dt=.02, smoke=True, nominal_horizon=1000)
    assert len(result['segments']) == 3
    assert all(s['end_step'] > s['window_start_step'] for s in result['segments'])


def stage():
    return {'id': 'flat_foundation', 'terrain': 'flat', 'difficulty': 0,
            'categories': ['flat'], 'category_weights': [1.0], 'category_difficulties': {'flat': 0},
            'command': {'zero_probability': .3, 'speed_bins': [[.1, .4]],
                        'headings_deg': [0.0], 'resample_steps': 200},
            'eval_cases': [{'id': 'forward', 'category': None, 'command': [.5, 0, 0]}]}


def report(module, *, count=100, horizon=1000, smoke=False, successes=100, metadata=None, results=None):
    trial = module.aggregate_trial(stage()['eval_cases'][0], trace(steps=horizon), dt=.02,
                                   smoke=smoke)
    failed = {**trial, 'success': False}
    records = results if results is not None else [{'id': 'forward', 'per_trial':
               [trial] * min(successes, count) + [failed] * max(0, count - successes)}]
    return module.build_report(stage(), records, checkpoint='/checkpoint', checkpoint_sha256='a' * 64,
                               stage_config_sha256='b' * 64, trials=count, horizon=horizon,
                               smoke=smoke, checkpoint_metadata=metadata if metadata is not None else
                               {'smoke': False, 'actor_observation_dim': 103, 'action_dim': 29})


def test_promotion_counts_joint_successes_and_requires_90_of_exactly_100():
    module = evaluator()
    assert report(module, successes=90)['passed'] is True
    result = report(module, successes=89)
    assert result['passed'] is False
    assert result['cases'][0]['successes'] == 89
    assert result['command_frame'] == 'world_xy'
    assert result['stage_id'] == 'flat_foundation'
    assert report(module, horizon=1200)['passed'] is True


@pytest.mark.parametrize('count,horizon,smoke', [(2, 32, True), (99, 1000, False),
                                                (101, 1000, False), (100, 999, False)])
def test_smoke_and_underpowered_or_wrong_trial_count_never_promote(count, horizon, smoke):
    result = report(evaluator(), count=count, horizon=horizon, smoke=smoke)
    assert result['passed'] is False
    assert result['gate_errors']


@pytest.mark.parametrize('metadata', [{}, {'smoke': True}, {'smoke': 'false'},
                                      {'smoke': False, 'actor_observation_dim': 102, 'action_dim': 29}])
def test_checkpoint_metadata_must_explicitly_prove_non_smoke_compatible_policy(metadata):
    assert report(evaluator(), metadata=metadata)['passed'] is False


@pytest.mark.parametrize('ids', [[], ['forward', 'forward'], ['other']])
def test_exact_case_coverage_is_mandatory(ids):
    module = evaluator()
    trial = module.aggregate_trial(stage()['eval_cases'][0], trace(), dt=.02)
    with pytest.raises(ValueError, match='coverage'):
        report(module, results=[{'id': name, 'per_trial': [trial] * 100} for name in ids])


def test_nonfinite_metric_in_even_one_trial_is_stage_hard_failure():
    module = evaluator()
    trial = module.aggregate_trial(stage()['eval_cases'][0], trace(), dt=.02)
    bad = {**trial, 'success': False, 'finite': False}
    result = report(module, results=[{'id': 'forward', 'per_trial': [trial] * 99 + [bad]}])
    assert result['passed'] is False
    assert 'nonfinite_trial:forward' in result['gate_errors']


@pytest.mark.parametrize('defect', ['duplicate', 'no_cases', 'unknown_category', 'nonfinite', 'yaw', 'late_sequence'])
def test_stage_contract_rejects_invalid_evaluation_specs(defect):
    value = stage()
    if defect == 'duplicate':
        value['eval_cases'] *= 2
    elif defect == 'no_cases':
        value['eval_cases'] = []
    elif defect == 'unknown_category':
        value['eval_cases'][0]['category'] = 'moon'
    elif defect == 'nonfinite':
        value['difficulty'] = float('nan')
    elif defect == 'yaw':
        value['eval_cases'][0]['command'][2] = 1
    else:
        value['eval_cases'][0]['sequence'] = [[0, [.5, 0, 0]], [999, [0, 0, 0]]]
    with pytest.raises(ValueError):
        evaluator().validate_stage(value, horizon=1000, dt=.02)


def test_rollout_freezes_first_termination_and_injects_world_command_before_policy():
    import jax
    import jax.numpy as jnp
    from collections import namedtuple

    Data = namedtuple('Data', 'qpos qvel')
    State = namedtuple('State', 'data obs info reward done metrics')
    State.replace = State._replace

    class Env:
        dt = .02

        def reset(self, key):
            return State(Data(jnp.array([0., 0., 1., 1., 0., 0., 0.]), jnp.zeros(6)),
                         {'state': jnp.zeros(103)}, {'step': jnp.int32(0)}, jnp.float32(0),
                         jnp.float32(0), {})

        def set_world_command(self, state, command):
            return state.replace(obs={'state': state.obs['state'].at[:3].set(command)})

        def get_global_linvel(self, data, name):
            return data.qvel[:3]

        def step(self, state, action):
            step = state.info['step'] + 1
            pos = state.data.qpos.at[:2].add(action[:2] * self.dt)
            return state.replace(data=Data(pos, state.data.qvel.at[:2].set(action[:2])),
                                 info={'step': step}, done=(step == 2).astype(jnp.float32))

    def policy(obs, key):
        return jnp.zeros(29).at[:3].set(obs['state'][:3]), {}

    rollout = evaluator().make_trial_rollout(Env(), policy, horizon=8)
    commands = jnp.tile(jnp.array([.5, .2, 0]), (8, 1))
    result = jax.jit(rollout)(jax.random.PRNGKey(3), commands, jnp.int32(0))
    assert np.asarray(result['done']).tolist() == [False, True, True, True, True, True, True, True]
    np.testing.assert_allclose(result['position'][1], [.01, .004])
    np.testing.assert_allclose(result['position'][2:], np.tile([.02, .008], (7, 1)))
    assert 'contact' not in result


def test_cli_contract_has_safe_defaults_without_loading_physics():
    import subprocess
    import sys
    output = subprocess.check_output([sys.executable, str(ROOT / 'scripts/evaluate_campaign.py'), '--help'], text=True)
    for flag in ('--stage-config', '--restore', '--output-dir', '--trials', '--horizon', '--seed', '--smoke'):
        assert flag in output
    args = evaluator().parse_args(['--stage-config', '/stage', '--restore', '/checkpoint', '--output-dir', '/new'])
    assert (args.trials, args.horizon, args.seed, args.smoke) == (100, 1000, 76123, False)


def test_main_refuses_to_overwrite_nonempty_output(tmp_path):
    module = evaluator()
    output = tmp_path / 'occupied'
    output.mkdir()
    (output / 'sentinel').write_text('do not touch')
    with pytest.raises((ValueError, SystemExit), match='nonempty'):
        module.main(['--stage-config', '/not-loaded', '--restore', '/not-loaded', '--output-dir', str(output)])
    assert (output / 'sentinel').read_text() == 'do not touch'


def test_metadata_loading_preserves_smoke_evidence_and_missing_is_not_non_smoke(tmp_path):
    import json
    module = evaluator()
    checkpoint = tmp_path / 'run/checkpoints/000000000032'
    checkpoint.mkdir(parents=True)
    assert module.load_checkpoint_metadata(checkpoint) == {}
    metadata = {'smoke': True, 'actor_observation_dim': 103, 'action_dim': 29, 'reward_profile': 'humanlike'}
    (checkpoint.parent.parent / 'm1_config.json').write_text(json.dumps(metadata))
    assert module.load_checkpoint_metadata(checkpoint) == metadata


def test_terrain_loading_uses_existing_geometry_and_only_stage_categories(tmp_path):
    import yaml
    module = evaluator()
    config = {'terrain': {'stages': ['flat', 'gentle_slopes'], 'horizontal_scale': .08,
                           'categories': {'flat': {}, 'gentle_slopes': {'slope_max': .18}}}}
    path = tmp_path / 'terrain.yaml'
    path.write_text(yaml.safe_dump(config))
    value = stage()
    value.update(terrain='mixed', terrain_config_path=str(path))
    result = module.load_terrain_config(value)
    assert result['terrain']['stages'] == ['flat']
    assert result['terrain']['horizontal_scale'] == .08
    assert result['terrain']['categories'] == config['terrain']['categories']


@pytest.mark.parametrize('terrain', ['flat', 'mixed'])
def test_real_checkpoint_smoke_pipeline_when_explicitly_enabled(tmp_path, terrain):
    import json
    import os
    import subprocess
    import sys
    checkpoint = os.environ.get('CAMPAIGN_INTEGRATION_CHECKPOINT')
    if not checkpoint:
        pytest.skip('Set CAMPAIGN_INTEGRATION_CHECKPOINT for a real CPU checkpoint rollout')
    value = stage()
    value['eval_cases'] += [{'id': 'stand', 'category': None, 'command': [0, 0, 0]},
                           {'id': 'stop_go', 'category': None, 'command': [.5, 0, 0],
                            'sequence': [[0, [.5, 0, 0]], [300, [0, 0, 0]], [650, [.5, 0, 0]]]}]
    if terrain == 'mixed':
        value.update(terrain='mixed', categories=['flat', 'gentle_slopes'], category_weights=[.5, .5],
                     category_difficulties={'flat': 0., 'gentle_slopes': 0.})
        for index, case in enumerate(value['eval_cases']):
            case['category'] = value['categories'][index % 2]
    config = tmp_path / 'stage.json'
    config.write_text(json.dumps(value))
    output = tmp_path / 'output'
    subprocess.run([sys.executable, str(ROOT / 'scripts/evaluate_campaign.py'), '--stage-config', str(config),
                    '--restore', checkpoint, '--output-dir', str(output), '--smoke'], check=True, timeout=600)
    result = json.loads((output / 'report.json').read_text())
    assert result['passed'] is False
    assert result['smoke'] is True
    assert result['trials'] == 2
    assert result['horizon_steps'] == 32
    assert {case['id'] for case in result['cases']} == {'forward', 'stand', 'stop_go'}
    assert len(result['cases'][2]['per_trial'][0]['segments']) == 3
    from scripts.train_kaggle import checkpoint_sha256
    assert result['checkpoint_sha256'] == checkpoint_sha256(Path(checkpoint))


@pytest.mark.parametrize('distance', [0., -10., 6.9])
def test_matching_velocity_does_not_substitute_for_real_signed_displacement(distance):
    data = trace()
    data['position'][:, 0] = np.linspace(0., distance, 1001)
    result = evaluator().aggregate_trial({'id': 'forward', 'command': [.5, 0, 0]}, data, dt=.02)
    assert result['success'] is False


@pytest.mark.parametrize('command', [[-.5, 0, 0], [0, -.5, 0], [.3, .4, 0]])
def test_signed_progress_uses_declared_world_direction_not_positive_x(command):
    result = evaluator().aggregate_trial({'id': 'direction', 'command': command}, trace(command[:2]), dt=.02)
    assert result['success'] is True


def test_nonfinite_report_dt_is_not_promotable():
    module = evaluator()
    trial = module.aggregate_trial(stage()['eval_cases'][0], trace(), dt=.02)
    with pytest.raises(ValueError, match='dt'):
        module.build_report(stage(), [{'id': 'forward', 'per_trial': [trial] * 100}], checkpoint='/checkpoint',
                            checkpoint_sha256='a' * 64, stage_config_sha256='b' * 64, trials=100,
                            horizon=1000, smoke=False, checkpoint_metadata={'smoke': False,
                            'actor_observation_dim': 103, 'action_dim': 29}, dt=float('nan'))


def test_nonfinite_numeric_metric_is_serialized_as_null_but_never_promotes():
    import json
    module = evaluator()
    trial = module.aggregate_trial(stage()['eval_cases'][0], trace(), dt=.02)
    trial['segments'][0]['mean_tracking_error_mps'] = float('nan')
    result = report(module, results=[{'id': 'forward', 'per_trial': [trial] * 100}])
    assert result['passed'] is False
    assert result['cases'][0]['per_trial'][0]['segments'][0]['mean_tracking_error_mps'] is None
    json.dumps(result, allow_nan=False)


def test_real_mixed_lane_rollout_contract_when_explicitly_enabled():
    import os
    if not os.environ.get('CAMPAIGN_INTEGRATION_CHECKPOINT'):
        pytest.skip('Set CAMPAIGN_INTEGRATION_CHECKPOINT for the real mixed-lane API probe')
    import jax
    import jax.numpy as jnp
    from src.envs.g1_campaign import make_campaign_env
    module = evaluator()
    value = stage()
    value.update(terrain='mixed', categories=['flat', 'gentle_slopes'], category_weights=[.5, .5],
                 category_difficulties={'flat': 0., 'gentle_slopes': 0.})
    env = make_campaign_env(value, module.load_terrain_config(value))
    rollout = module.make_trial_rollout(env, lambda obs, key: (jnp.zeros(29), {}), horizon=32)
    result = jax.eval_shape(rollout, jax.random.PRNGKey(0),
                            jnp.tile(jnp.array([.5, 0., 0.]), (32, 1)), jnp.int32(1))
    assert result['position'].shape == (33, 2)
    assert result['done'].shape == (32,)
