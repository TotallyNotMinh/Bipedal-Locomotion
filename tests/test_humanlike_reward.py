"""Behavioral checks for optional gait shaping, not evidence of a learned gait."""

import importlib

import jax
from jax import numpy as jnp
import numpy as np
import pytest


def rewards():
    try:
        return importlib.import_module('src.envs.humanlike_reward')
    except ModuleNotFoundError as exc:
        pytest.fail(f'Optional humanlike reward feature is missing: {exc}')


def test_swing_target_increases_with_speed_and_upcoming_terrain_but_is_capped():
    mod = rewards()
    phase = jnp.array([1.6 * jnp.pi, 0.6 * jnp.pi])
    slow = mod.gait_targets(phase, jnp.array([0.3, 0., 0.]), jnp.zeros(2))
    fast = mod.gait_targets(phase, jnp.array([1.8, 0., 0.]), jnp.zeros(2))
    uphill = mod.gait_targets(phase, jnp.array([0.3, 0., 0.]), jnp.array([0.12, 0.12]))
    extreme = mod.gait_targets(phase, jnp.array([10., 0., 0.]), jnp.array([10., 10.]))
    assert np.all(np.asarray(fast['swing_peak']) > np.asarray(slow['swing_peak']))
    assert np.all(np.asarray(uphill['swing_peak']) > np.asarray(slow['swing_peak']))
    assert np.all(np.asarray(extreme['swing_peak']) <= mod.DEFAULT_CONFIG.max_clearance + 1e-6)
    assert float(fast['frequency_hz']) > float(slow['frequency_hz'])
    assert float(fast['duty_factor']) < float(slow['duty_factor'])
    # Yaw-only motion should step, but must not select a running gait.
    turning = mod.gait_targets(phase, jnp.array([0., 0., 2.]), jnp.zeros(2))
    assert bool(turning['moving']) and float(turning['run_blend']) == 0.
    standing = mod.gait_targets(phase, jnp.zeros(3), jnp.ones(2))
    np.testing.assert_array_equal(standing['clearance'], 0.)
    np.testing.assert_array_equal(standing['stance'], True)


def sample_inputs(mod, command=(0.5, 0., 0.)):
    phase = jnp.array([1.6 * jnp.pi, 0.6 * jnp.pi])
    command = jnp.asarray(command)
    target = mod.gait_targets(phase, command, jnp.zeros(2))
    return dict(phase=phase, command=command, terrain_rise=jnp.zeros(2),
                foot_clearance=target['clearance'], foot_velocity=jnp.zeros((2, 3)),
                contact=target['stance'], base_velocity=command[:2], yaw_rate=command[2],
                joint_velocity=jnp.zeros(29), action=jnp.zeros(29), last_action=jnp.zeros(29),
                lateral_separation=jnp.float32(0.2), hip_pitch=jnp.array([0.2, -0.2]),
                shoulder_pitch=jnp.array([-0.1, 0.1]), done=jnp.bool_(False))


def weighted(mod, inputs):
    terms = mod.humanlike_terms(**inputs)
    return sum(value * mod.HUMANLIKE_SCALES[name] for name, value in terms.items())


def test_style_prefers_correct_clearance_over_dragging_overlifting_and_idle():
    mod = rewards()
    good = sample_inputs(mod)
    score = weighted(mod, good)
    assert score > weighted(mod, {**good, 'foot_clearance': jnp.zeros(2)})
    assert score > weighted(mod, {**good, 'foot_clearance': good['foot_clearance'] + 0.30})
    assert score > weighted(mod, {**good, 'base_velocity': jnp.zeros(2), 'contact': jnp.ones(2, bool),
                                 'foot_clearance': jnp.zeros(2)})
    assert score > weighted(mod, {**good, 'shoulder_pitch': jnp.array([0.1, -0.1])})
    assert score > weighted(mod, {**good, 'lateral_separation': jnp.float32(-0.1)})
    assert score > weighted(mod, {**good, 'action': jnp.ones(29)})
    assert score > weighted(mod, {**good, 'foot_velocity': jnp.ones((2, 3))})
    assert all(float(x) <= 0 for x in mod.humanlike_terms(**{**good, 'done': jnp.bool_(True)}).values())


def test_zero_command_prefers_quiet_double_support_over_high_stepping():
    mod = rewards()
    quiet = sample_inputs(mod, (0., 0., 0.))
    restless = {**quiet, 'foot_clearance': jnp.array([0.15, 0.]),
                'contact': jnp.array([False, True]), 'joint_velocity': jnp.ones(29),
                'base_velocity': jnp.array([0.1, 0.]), 'yaw_rate': jnp.float32(0.2)}
    assert weighted(mod, quiet) > weighted(mod, restless)
    quiet_terms = mod.humanlike_terms(**quiet)
    assert float(quiet_terms['human_clearance']) == 0.
    assert float(quiet_terms['human_contact']) == 0.


def test_reward_is_jittable_vmappable_finite_and_uses_local_terrain_clearance():
    mod = rewards()
    inputs = sample_inputs(mod)
    scalar = jax.jit(mod.humanlike_terms)(**inputs)
    batched = jax.tree.map(lambda x: jnp.stack([x, x]), inputs)
    output = jax.jit(jax.vmap(lambda x: mod.humanlike_terms(**x)))(batched)
    assert set(output) == set(mod.HUMANLIKE_SCALES)
    for key, value in output.items():
        assert np.isfinite(np.asarray(value)).all()
        np.testing.assert_allclose(value, scalar[key], atol=1e-6)
    # An ascent changes the requested clearance, not an absolute world-Z target.
    rise = jnp.array([0.1, 0.1])
    target = mod.gait_targets(inputs['phase'], inputs['command'], rise)
    adapted = {**inputs, 'terrain_rise': rise, 'foot_clearance': target['clearance']}
    assert float(mod.humanlike_terms(**adapted)['human_clearance']) > 0.99


def test_profile_is_opt_in_and_reference_contract_is_unchanged():
    from src.envs.g1_m1 import G1M1
    reference = G1M1()
    human = G1M1(fixed_command=(0., 0., 0.), reward_profile='humanlike')
    assert reference.reward_profile == 'reference'
    assert 'human_clearance' not in reference._config.reward_config.scales
    assert reference._config.reward_config.scales.feet_phase == 1.
    assert human._config.reward_config.scales.feet_phase == 0.
    assert human._config.reward_config.scales.feet_air_time == 0.
    assert human._config.reward_config.scales.feet_slip == 0.
    state = human.reset(jax.random.PRNGKey(1))
    assert tuple(state.obs['state'].shape) == (103,) and human.action_size == 29
    assert float(state.info['phase_dt'][0]) == 0.
    features = human._humanlike_inputs(state.data, state.info)
    terms = human.humanlike_reward(state.data, jnp.zeros(29), state.info, False, jnp.ones(2, bool))
    assert set(terms) == set(rewards().HUMANLIKE_SCALES)
    assert all(np.isfinite(np.asarray(x)).all() for x in features.values())
    with pytest.raises(ValueError, match='reward_profile'):
        G1M1(reward_profile='unknown')


def test_mixed_profile_uses_world_heading_for_upcoming_terrain():
    from pathlib import Path
    import yaml
    from src.envs.g1_m1_terrain import G1TerrainM1
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/terrain.yaml').read_text())
    config['terrain']['stages'] = ['gentle_slopes']
    env = G1TerrainM1(config, 0.25, fixed_command=(0.5, 0., 0.), world_eval=True,
                      reward_profile='humanlike')
    state = env.reset(jax.random.PRNGKey(3))
    features = env._humanlike_inputs(state.data, state.info)
    # Rotation of the random reset yaw must not reverse the world +X probe.
    assert np.all(np.asarray(features['terrain_rise']) > 0.01)
    assert np.all(np.asarray(features['terrain_rise']) < 0.05)
    assert np.all(np.asarray(features['foot_clearance']) > -0.01)
    expected = jnp.abs(state.info['command'][0]) / jnp.maximum(jnp.linalg.norm(state.info['command'][:2]), 1e-6)
    np.testing.assert_allclose(features['forward_fraction'], expected, atol=1e-6)


def test_reward_profile_cli_is_explicit_and_rejects_unknown_values():
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / 'scripts/train_kaggle.py'
    help_text = subprocess.check_output([sys.executable, str(script), '--help'], text=True)
    assert '--reward-profile' in help_text and 'humanlike' in help_text
    invalid = subprocess.run([sys.executable, str(script), '--smoke', '--reward-profile', 'bad',
                              '--output-dir', 'unused'], capture_output=True, text=True)
    assert invalid.returncode == 2 and 'invalid choice' in invalid.stderr


def test_running_targets_allow_short_flight_but_walking_targets_keep_support():
    mod = rewards()
    phase = 2 * jnp.pi * jnp.array([0.46, 0.96])
    walk = mod.gait_targets(phase, jnp.array([0.5, 0., 0.]), jnp.zeros(2))
    run = mod.gait_targets(phase, jnp.array([1.8, 0., 0.]), jnp.zeros(2))
    assert bool(jnp.any(walk['stance']))
    assert not bool(jnp.any(run['stance']))


@pytest.mark.parametrize('kwargs', [dict(run_full_speed=1.), dict(max_clearance=0.01),
                                    dict(walk_duty=1.), dict(height_sigma=0.),
                                    dict(lookahead=float('nan'))])
def test_invalid_gait_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        rewards().HumanlikeConfig(**kwargs)


def test_restore_inherits_recorded_profile_and_eval_rejects_silent_mismatch(tmp_path):
    import json
    from scripts.train_kaggle import resolve_reward_profile
    checkpoint = tmp_path / 'checkpoints' / '000000000032'
    checkpoint.mkdir(parents=True)
    (tmp_path / 'm1_config.json').write_text(json.dumps({'reward_profile': 'humanlike'}))
    assert resolve_reward_profile(None, checkpoint, eval_only=True) == 'humanlike'
    assert resolve_reward_profile(None, None, eval_only=False) == 'reference'
    # An explicit profile change is legitimate for a new warm-start training stage.
    assert resolve_reward_profile('reference', checkpoint, eval_only=False) == 'reference'
    with pytest.raises(ValueError, match='profile'):
        resolve_reward_profile('reference', checkpoint, eval_only=True)
