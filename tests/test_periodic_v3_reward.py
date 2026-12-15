"""periodic_v3 shaping contracts (plan section 4.7). Not evidence of learned gait."""

import math

import jax
from jax import numpy as jnp
import numpy as np
import pytest

from src.envs import periodic_v3_reward as v3

DT, W = 0.02, 327.0
NOMINAL_KNEE, NOMINAL_ELBOW = 0.669, 0.6


def ideal(command=(0., 0., 0.), mode=v3.MODE_STAND, phase=(0.3, 0.3 + math.pi), **overrides):
    """A state that follows the clock exactly and tracks the command."""
    command = jnp.asarray(command, jnp.float32)
    phase = jnp.asarray(phase, jnp.float32)
    sched = v3.gait_schedule(command, mode)
    stance, height = v3.clock(phase, sched['duty'], sched['swing_peak'])
    contact = stance > 0.5
    n = jnp.maximum(jnp.sum(contact), 1)
    inputs = dict(
        command=command, mode=jnp.int32(mode), phase=phase, base_velocity=command[:2],
        base_vz=jnp.float32(0.), yaw_rate=command[2], torso_angvel_xy=jnp.zeros(2),
        contact=contact, first_contact=jnp.zeros(2, bool),
        foot_force=jnp.where(contact, W / n, 0.), foot_velocity_xy=jnp.zeros((2, 2)),
        last_foot_vz=jnp.zeros(2), foot_clearance=height, foot_tilt=jnp.zeros(2),
        foot_yaw_error=jnp.zeros(2), lateral_separation=jnp.float32(0.13),
        torso_pitch=jnp.float32(0.073 + min(0.04 * float(command[0]), 0.12) if command[0] > 0 else 0.073),
        torso_roll=jnp.float32(0.), pelvis_roll=jnp.float32(0.),
        pelvis_height=jnp.float32(0.755 - 0.03 * float(sched['run_blend'])), nominal_height=0.755,
        nominal_torso_pitch=0.073, hip_pitch=jnp.array([0.2, -0.2]), hip_roll=jnp.zeros(2),
        hip_yaw=jnp.zeros(2), knee=jnp.full(2, NOMINAL_KNEE),
        shoulder_pitch=jnp.where(mode == v3.MODE_HOP, jnp.zeros(2),
                                 -(0.5 + 0.3 * sched['run_blend']) * jnp.array([0.2, -0.2])),
        shoulder_roll=jnp.zeros(2), shoulder_yaw=jnp.zeros(2),
        elbow=jnp.full(2, NOMINAL_ELBOW + 0.8 * float(sched['run_blend'])), waist=jnp.zeros(3),
        pose_offset=jnp.zeros(29), pose_weights=jnp.ones(29), joint_velocity=jnp.zeros(29),
        joint_acc=jnp.zeros(29), torque=jnp.zeros(29), torque_limit=jnp.full(29, 88.),
        action=jnp.zeros(29), last_action=jnp.zeros(29), last_last_action=jnp.zeros(29),
        limit_violation=jnp.float32(0.), collision=jnp.float32(0.), done=jnp.bool_(False),
        body_weight=W)
    inputs.update(overrides)
    return inputs


def total(inputs):
    return float(v3.weighted_sum(v3.periodic_v3_terms(**inputs)))


def terms(inputs):
    return {k: float(v) for k, v in v3.periodic_v3_terms(**inputs).items()}


def walk_phase(fraction_left):
    left = 2 * math.pi * fraction_left
    return (left, left + math.pi)


# -------------------------------------------------------------- schedule/clock
def test_schedule_modes_follow_biomechanical_targets():
    stand = v3.gait_schedule(jnp.zeros(3), v3.MODE_STAND)
    walk = v3.gait_schedule(jnp.array([1.0, 0., 0.]), v3.MODE_LOCO)
    run = v3.gait_schedule(jnp.array([2.2, 0., 0.]), v3.MODE_LOCO)
    hop = v3.gait_schedule(jnp.zeros(3), v3.MODE_HOP)
    turn = v3.gait_schedule(jnp.array([0., 0., 0.5]), v3.MODE_LOCO)
    assert bool(stand['stand']) and float(stand['duty']) == 1. and float(stand['frequency_hz']) == 0.
    assert 0.55 <= float(walk['duty']) <= 0.62 and float(walk['run_blend']) == 0.
    assert float(run['duty']) < 0.5 and float(run['run_blend']) == 1.
    assert float(run['frequency_hz']) > float(walk['frequency_hz'])
    assert bool(hop['hop']) and not bool(hop['stand']) and float(hop['offset_target']) == 0.
    assert not bool(turn['stand']) and float(turn['frequency_hz']) > 0
    assert math.isclose(float(walk['offset_target']), math.pi, rel_tol=1e-6)


@pytest.mark.parametrize('duty', [0.62, 0.40, 0.45])
def test_clock_stance_fraction_matches_duty(duty):
    phase = jnp.linspace(-math.pi, math.pi, 2001)[:-1]
    stance, height = jax.vmap(lambda p: v3.clock(p, duty, 0.1))(phase)
    assert abs(float(jnp.mean(stance)) - duty) < 0.02
    assert float(jnp.max(height)) == pytest.approx(0.1, abs=1e-3)
    assert float(jnp.max(jnp.where(stance > 0.9, height, 0.))) < 0.01


def test_phase_offset_converges_to_hop_within_half_second_without_jumps():
    phase = jnp.array([0.0, math.pi])
    steps = int(0.5 / DT)
    for _ in range(steps):
        new = v3.advance_phase(phase, 1.8, 0., DT)
        jump = abs(float(v3.wrap_angle((new[1] - new[0]) - (phase[1] - phase[0]))))
        assert jump <= 2 * math.pi * DT + 1e-5
        phase = new
    assert abs(float(v3.wrap_angle(phase[1] - phase[0]))) < 1e-4
    frozen = v3.advance_phase(phase, 0., 0., DT)
    np.testing.assert_allclose(frozen, phase, atol=1e-5)


# ----------------------------------------------------------- ranking (4.7)
def test_1_stand_quiet_beats_stomping_beats_drifting_beats_falling():
    still = ideal()
    stomp = ideal(contact=jnp.array([True, False]), foot_force=jnp.array([W, 0.]),
                  foot_clearance=jnp.array([0., 0.05]), foot_velocity_xy=jnp.array([[0., 0.], [0.3, 0.]]),
                  joint_velocity=jnp.full(29, 1.0))
    drift = ideal(base_velocity=jnp.array([0.1, 0.]), foot_velocity_xy=jnp.full((2, 2), 0.07))
    fallen = ideal(done=jnp.bool_(True))
    assert total(still) > total(stomp) > total(fallen)
    assert total(still) > total(drift) > total(fallen)
    assert total(still) > 0, 'quiet standing must have a positive per-step reward'


def test_2_surviving_badly_beats_dying_early():
    gamma = 0.99
    good, bad = ideal(), ideal(torso_pitch=jnp.float32(0.4), base_velocity=jnp.array([0.2, 0.1]),
                               knee=jnp.full(2, 1.2), waist=jnp.array([0.3, 0.2, 0.2]))
    dead = ideal(done=jnp.bool_(True))
    die_early = sum(gamma**t * total(good) * DT for t in range(20)) + gamma**20 * total(dead) * DT
    survive_bad = sum(gamma**t * total(bad) * DT for t in range(100))
    assert survive_bad > die_early


@pytest.mark.parametrize('fraction', [0.1, 0.3, 0.7, 0.9])
def test_3_walk_correct_beats_idle_reverse_lateral_and_hop(fraction):
    cmd = (0.5, 0., 0.)
    correct = ideal(cmd, v3.MODE_LOCO, walk_phase(fraction))
    both_down = dict(contact=jnp.ones(2, bool), foot_force=jnp.full(2, W / 2), foot_clearance=jnp.zeros(2))
    idle = ideal(cmd, v3.MODE_LOCO, walk_phase(fraction), base_velocity=jnp.zeros(2), **both_down)
    reverse = ideal(cmd, v3.MODE_LOCO, walk_phase(fraction), base_velocity=jnp.array([-0.5, 0.]))
    lateral = ideal(cmd, v3.MODE_LOCO, walk_phase(fraction), base_velocity=jnp.array([0., 0.5]))
    hop_pattern = ideal((0.5, 0., 0.), v3.MODE_HOP, (2 * math.pi * fraction,) * 2)
    hop_like = ideal(cmd, v3.MODE_LOCO, walk_phase(fraction), contact=hop_pattern['contact'],
                     foot_force=hop_pattern['foot_force'], foot_clearance=hop_pattern['foot_clearance'])
    for worse in (idle, reverse, lateral, hop_like):
        assert total(correct) > total(worse)


def test_4_slow_walk_beats_standing_still_over_a_cycle():
    cmd = (0.1, 0., 0.)
    fractions = np.linspace(0, 1, 50, endpoint=False)
    walk = np.mean([total(ideal(cmd, v3.MODE_LOCO, walk_phase(f))) for f in fractions])
    idle = np.mean([total(ideal(cmd, v3.MODE_LOCO, walk_phase(f), base_velocity=jnp.zeros(2),
                                contact=jnp.ones(2, bool), foot_force=jnp.full(2, W / 2),
                                foot_clearance=jnp.zeros(2))) for f in fractions])
    assert walk > idle + 0.3


def test_5_run_with_flight_beats_fast_walk_without_flight():
    cmd = (2.0, 0., 0.)
    sched = v3.gait_schedule(jnp.array(cmd), v3.MODE_LOCO)
    duty = float(sched['duty'])
    # Both clocks in swing (flight window) exists only when duty < 0.5.
    left = 2 * math.pi * (duty + 0.5 * (0.5 - duty) + 0.5)
    phase = (left, left + math.pi)
    flying = ideal(cmd, v3.MODE_LOCO, phase)
    assert not bool(jnp.any(flying['contact']))
    grounded = ideal(cmd, v3.MODE_LOCO, phase, contact=jnp.array([True, False]),
                     foot_force=jnp.array([W, 0.]), foot_clearance=jnp.array([0., flying['foot_clearance'][1]]))
    assert terms(flying)['flight'] > 0.5 and terms(grounded)['flight'] == 0.
    assert total(flying) > total(grounded)


@pytest.mark.parametrize('fraction', [0.2, 0.7])
def test_6_hop_synchronized_beats_alternating(fraction):
    phase = (2 * math.pi * fraction,) * 2
    sync = ideal((0.3, 0., 0.), v3.MODE_HOP, phase)
    alternating = ideal((0.3, 0., 0.), v3.MODE_HOP, phase, contact=jnp.array([True, False]),
                        foot_force=jnp.array([W, 0.]), foot_clearance=jnp.array([0., 0.05]))
    if bool(sync['contact'][0]):
        assert total(sync) > total(alternating)
    else:
        alternating = ideal((0.3, 0., 0.), v3.MODE_HOP, phase, contact=jnp.array([False, True]),
                            foot_force=jnp.array([0., W]))
        assert total(sync) > total(alternating)
    assert terms(sync)['contact_sync'] > 0.95  # v3.5: clock-weighted (smooth stance window)


def test_7_gait_reward_does_not_wait_for_tracking():
    cmd = (0.5, 0., 0.)
    poor_tracking = ideal(cmd, v3.MODE_LOCO, walk_phase(0.3), base_velocity=jnp.array([0.2, 0.]))
    t = terms(poor_tracking)
    assert t['gait_clock'] > 0.5 and t['swing_height'] > 0.2
    assert t['track_lin'] < 0.5


def test_8_nominal_pose_has_no_style_costs():
    t = terms(ideal())
    for name in ('feet_width', 'knee_stance', 'foot_flat', 'foot_yaw', 'arm_tuck', 'waist', 'hip_dev',
                 'stand_pose', 'stand_still', 'impact', 'touchdown_vel', 'landing_knee'):
        assert t[name] == pytest.approx(0., abs=1e-6), name


def test_9_terms_are_finite_under_extreme_states_and_jit_vmap():
    weird = ideal((2.5, 0.3, 0.5), v3.MODE_LOCO, walk_phase(0.6), pelvis_height=jnp.float32(-0.2),
                  base_velocity=jnp.array([30., -40.]), foot_force=jnp.array([1e5, 0.]),
                  joint_acc=jnp.full(29, 1e4), torque=jnp.full(29, 500.), last_foot_vz=jnp.array([-50., 0.]),
                  torso_pitch=jnp.float32(1.5), done=jnp.bool_(True))
    out = v3.periodic_v3_terms(**weird)
    assert all(np.isfinite(float(v)) for v in out.values())
    base = ideal((0.8, 0., 0.), v3.MODE_LOCO)
    batched = jax.jit(jax.vmap(lambda p: v3.weighted_sum(v3.periodic_v3_terms(
        **{**base, 'phase': jnp.stack([p, p + jnp.pi])}))))
    values = batched(jnp.linspace(-3, 3, 16))
    assert values.shape == (16,) and bool(jnp.all(jnp.isfinite(values)))


def test_scales_and_terms_share_keys_and_curriculum_lambdas_apply():
    base = v3.periodic_v3_terms(**ideal((0.5, 0., 0.), v3.MODE_LOCO, walk_phase(0.2)))
    assert set(base) == set(v3.SCALES)
    scaled = v3.periodic_v3_terms(**ideal((0.5, 0., 0.), v3.MODE_LOCO, walk_phase(0.2),
                                          torque=jnp.full(29, 40.)), lambda_style=0.5, lambda_reg=0.25)
    unscaled = v3.periodic_v3_terms(**ideal((0.5, 0., 0.), v3.MODE_LOCO, walk_phase(0.2),
                                            torque=jnp.full(29, 40.)))
    assert float(scaled['torso_upright']) == pytest.approx(0.5 * float(unscaled['torso_upright']))
    assert float(scaled['torque']) == pytest.approx(0.25 * float(unscaled['torque']))
    assert float(scaled['track_lin']) == pytest.approx(float(unscaled['track_lin']))


def test_gait_config_rejects_inconsistent_values():
    with pytest.raises(ValueError):
        v3.GaitConfig(run_duty_start=0.6)
    with pytest.raises(ValueError):
        v3.GaitConfig(kappa=float('nan'))


# ------------------------------------------------------------ v3.1 regressions
def test_v31_bowed_freeze_under_backward_command_is_unprofitable():
    """Seen in S2: for vx=-0.4 the policy bowed ~43 deg, stood still in double
    support and farmed alive/clock/height bonuses. Must score well below a
    tracking backward walk, and below standing upright doing nothing."""
    cmd = (-0.4, 0., 0.)
    walk = np.mean([total(ideal(cmd, v3.MODE_LOCO, walk_phase(f))) for f in np.linspace(0, 1, 20, endpoint=False)])
    both = jnp.ones(2, bool)
    still = dict(base_velocity=jnp.zeros(2), contact=both, foot_force=jnp.full(2, W / 2),
                 foot_clearance=jnp.zeros(2))
    bowed = np.mean([total(ideal(cmd, v3.MODE_LOCO, walk_phase(f), torso_pitch=jnp.float32(0.75), **still))
                     for f in np.linspace(0, 1, 20, endpoint=False)])
    upright = np.mean([total(ideal(cmd, v3.MODE_LOCO, walk_phase(f), **still))
                       for f in np.linspace(0, 1, 20, endpoint=False)])
    assert walk > upright + 1.5 > bowed + 1.5
    t = terms(ideal(cmd, v3.MODE_LOCO, walk_phase(0.3), torso_pitch=jnp.float32(0.75), **still))
    assert t['torso_tilt'] > 0.3


def test_v31_half_speed_lateral_is_penalised_more_than_v30_sigma():
    cmd = (0., 0.3, 0.)
    half = ideal(cmd, v3.MODE_LOCO, walk_phase(0.2), base_velocity=jnp.array([0., 0.15]))
    assert terms(half)['track_lin'] < 0.45  # v3.0 sigma=0.25 gave ~0.70


def test_v31_task_gate_leaves_standing_untouched():
    t = terms(ideal())
    assert t['gait_clock'] > 0.99 and t['torso_upright'] > 0.99 and t['torso_tilt'] == 0.


def test_v32_tracking_uses_filtered_velocity_when_given():
    c = (0.5, 0., 0.)
    honest = terms(ideal(c, v3.MODE_LOCO, track_velocity=jnp.array([0.5, 0., 0.])))
    rocking = terms(ideal(c, v3.MODE_LOCO, track_velocity=jnp.array([0.0, 0., 0.])))
    assert honest['track_lin'] > 0.99 and rocking['track_lin'] < 0.05


def test_v32_pelvis_rocking_sawtooth_earns_little_after_ema():
    # Observed S1 exploit: ~4 Hz sawtooth, vx pinned at +0.5 for ~60% then -1.0.
    cycle = [0.31, 0.51, 0.45, 0.46, 0.49, 0.5, 0.36, -0.14, -0.74, -0.99, -0.89, -0.49]
    vx = jnp.asarray(cycle * 60, jnp.float32)
    cfg = v3.DEFAULT_GAIT
    alpha = 0.02 / cfg.track_filter_tau
    filt, out = 0., []
    for v in vx.tolist():
        filt += alpha * (v - filt)
        out.append(filt)
    filt = jnp.asarray(out[200:])
    sigma = max(cfg.track_sigma_min, cfg.track_sigma_gain * 0.5)
    instant = float(jnp.mean(jnp.exp(-jnp.square(vx[200:] - 0.5) / sigma**2)))
    filtered = float(jnp.mean(jnp.exp(-jnp.square(filt - 0.5) / sigma**2)))
    assert instant > 0.4 and filtered < 0.05


def test_v33_run_shaping_penalises_double_support_only_when_running():
    cfg = v3.GaitConfig(flight_gain=5., run_ds_cost=3.)
    both = dict(contact=jnp.ones(2, bool), foot_force=jnp.full(2, W / 2), foot_clearance=jnp.zeros(2))
    run = v3.periodic_v3_terms(**{**ideal((2.0, 0., 0.), v3.MODE_LOCO, (0., math.pi), **both), 'config': cfg})
    walk = v3.periodic_v3_terms(**{**ideal((0.8, 0., 0.), v3.MODE_LOCO, (0., math.pi), **both), 'config': cfg})
    hop = v3.periodic_v3_terms(**{**ideal((0.3, 0., 0.), v3.MODE_HOP, (0., 0.), **both), 'config': cfg})
    assert float(run['flight']) < -2.9 and float(walk['flight']) == 0. and float(hop['flight']) == 0.


def test_v33_defaults_keep_flight_term_and_airborne_run_keeps_height_bonus():
    cmd = (2.0, 0., 0.)
    sched = v3.gait_schedule(jnp.array(cmd), v3.MODE_LOCO)
    duty = float(sched['duty'])
    left = 2 * math.pi * (duty + 0.5 * (0.5 - duty) + 0.5)
    flying = ideal(cmd, v3.MODE_LOCO, (left, left + math.pi))
    base = terms(flying)
    boosted = v3.periodic_v3_terms(**{**flying, 'config': v3.GaitConfig(flight_gain=5.)})
    assert float(boosted['flight']) == pytest.approx(5 * float(base['flight']))
    assert float(base['pelvis_height']) > 0.5


def test_v34_flight_bonus_needs_tracking():
    cmd = (2.0, 0., 0.)
    duty = float(v3.gait_schedule(jnp.array(cmd), v3.MODE_LOCO)['duty'])
    left = 2 * math.pi * (duty + 0.5 * (0.5 - duty) + 0.5)
    cfg = v3.GaitConfig(flight_gain=15.)
    moving = ideal(cmd, v3.MODE_LOCO, (left, left + math.pi))
    in_place = {**moving, 'base_velocity': jnp.zeros(2)}
    fly = float(v3.periodic_v3_terms(**{**moving, 'config': cfg})['flight'])
    jump = float(v3.periodic_v3_terms(**{**in_place, 'config': cfg})['flight'])
    assert fly > 5. and jump < 0.1 * fly


def test_v35_standing_in_hop_mode_loses_to_hopping():
    cfg = v3.GaitConfig(hop_air_cost=3., flight_gain=15.)
    duty = float(v3.gait_schedule(jnp.zeros(3), v3.MODE_HOP)['duty'])
    fractions = np.linspace(0, 1, 40, endpoint=False)
    def avg(**over):
        return np.mean([float(v3.weighted_sum(v3.periodic_v3_terms(**{**ideal((0., 0., 0.), v3.MODE_HOP,
                        (2 * math.pi * f,) * 2, **over), 'config': cfg}))) for f in fractions])
    hop = avg()
    stand = avg(contact=jnp.ones(2, bool), foot_force=jnp.full(2, W / 2), foot_clearance=jnp.zeros(2))
    assert hop > stand + 0.3
    # Standing earns no synchrony bonus during the airborne window.
    air = 2 * math.pi * (duty + 0.5 * (1 - duty))
    still = v3.periodic_v3_terms(**{**ideal((0., 0., 0.), v3.MODE_HOP, (air, air), contact=jnp.ones(2, bool),
                                           foot_force=jnp.full(2, W / 2), foot_clearance=jnp.zeros(2)), 'config': cfg})
    assert float(still['contact_sync']) < 0.05 and float(still['flight']) < -2.


def test_v36_single_support_costs_only_in_hop_mode():
    cfg = v3.GaitConfig(hop_single_cost=3.)
    one = dict(contact=jnp.array([True, False]), foot_force=jnp.array([W, 0.]), foot_clearance=jnp.array([0., 0.05]))
    hop = v3.periodic_v3_terms(**{**ideal((0.3, 0., 0.), v3.MODE_HOP, (0.5, 0.5), **one), 'config': cfg})
    walk = v3.periodic_v3_terms(**{**ideal((0.5, 0., 0.), v3.MODE_LOCO, (0.5, 0.5 + math.pi), **one), 'config': cfg})
    assert float(hop['flight']) <= -2.9 and float(walk['flight']) == 0.


# ---------------------------------------------------------------- v3.7 single leg
def _single(mode, lift, contact, clearance, phase=(0., 0.), **over):
    force = jnp.where(jnp.asarray(contact), W / max(int(np.sum(contact)), 1), 0.)
    return ideal((0., 0., 0.), mode, phase, contact=jnp.asarray(contact), foot_force=force,
                 foot_clearance=jnp.asarray(clearance, jnp.float32), lift=jnp.asarray(lift, jnp.float32),
                 pose_offset=jnp.zeros(29), **over)


def test_v37_one_leg_stand_beats_two_leg_stand_in_stand1_mode():
    up = _single(v3.MODE_STAND1, (0., 1.), [True, False], [0., 0.18])
    both = _single(v3.MODE_STAND1, (0., 1.), [True, True], [0., 0.])
    assert total(up) > total(both) + 0.5
    assert terms(both)['flight'] < -2.9  # lifted foot touching


def test_v37_lift_is_ignored_outside_single_leg_modes():
    base = ideal((0.5, 0., 0.), v3.MODE_LOCO, walk_phase(0.3))
    with_lift = {**base, 'lift': jnp.array([1., 0.])}
    assert total(with_lift) == pytest.approx(total(base))


def test_v37_high_one_leg_hop_beats_low_hop():
    cfg = v3.GaitConfig(flight_gain=15.)
    duty = v3.GaitConfig().hop1_duty
    fractions = np.linspace(0, 1, 40, endpoint=False)

    def avg(peak_scale):
        out = []
        for f in fractions:
            phase = (2 * math.pi * f, 2 * math.pi * f)
            stance, height = v3.clock(jnp.asarray(phase), duty, cfg.hop1_clearance)
            c = [bool(stance[0] > 0.5), False]
            out.append(float(v3.weighted_sum(v3.periodic_v3_terms(**{**_single(
                v3.MODE_HOP1, (0., 1.), c, [float(height[0]) * peak_scale, 0.18], phase=phase), 'config': cfg}))))
        return np.mean(out)
    assert avg(1.0) > avg(0.3) + 0.05


def test_v37_schedule_for_single_leg_modes():
    s = v3.gait_schedule(jnp.zeros(3), v3.MODE_STAND1)
    assert float(s['duty']) == 1. and float(s['frequency_hz']) == 0. and not bool(s['stand'])
    h = v3.gait_schedule(jnp.zeros(3), v3.MODE_HOP1)
    assert float(h['swing_peak']) == pytest.approx(v3.GaitConfig().hop1_clearance) and bool(h['single'])


def test_v38_lift_shaping_rewards_partial_lift():
    cfg = v3.GaitConfig(lift_gain=5.)
    low = v3.periodic_v3_terms(**{**_single(v3.MODE_STAND1, (0., 1.), [True, False], [0., 0.03]), 'config': cfg})
    mid = v3.periodic_v3_terms(**{**_single(v3.MODE_STAND1, (0., 1.), [True, False], [0., 0.09]), 'config': cfg})
    assert float(mid['flight']) > float(low['flight']) + 1.


def test_v39_swing_lift_shaping_rewards_higher_hop_and_step():
    cfg = v3.GaitConfig(swing_lift_gain=1.)
    hop_low = v3.periodic_v3_terms(**{**_single(v3.MODE_HOP1, (0., 1.), [False, False], [0.03, 0.18],
                                                phase=(4.0, 4.0)), 'config': cfg})
    hop_high = v3.periodic_v3_terms(**{**_single(v3.MODE_HOP1, (0., 1.), [False, False], [0.09, 0.18],
                                                 phase=(4.0, 4.0)), 'config': cfg})
    assert float(hop_high['swing_height']) > float(hop_low['swing_height']) + 0.1
    walk = ideal((0.5, 0., 0.), v3.MODE_LOCO, walk_phase(0.8))
    low = v3.periodic_v3_terms(**{**walk, 'foot_clearance': jnp.array([0.02, 0.]), 'config': cfg})
    high = v3.periodic_v3_terms(**{**walk, 'foot_clearance': jnp.array([0.08, 0.]), 'config': cfg})
    assert float(high['swing_height']) > float(low['swing_height'])


def test_v39_stand1_support_foot_must_stay_planted():
    cfg = v3.GaitConfig(stand1_air_cost=3.)
    planted = v3.periodic_v3_terms(**{**_single(v3.MODE_STAND1, (0., 1.), [True, False], [0., 0.18]), 'config': cfg})
    hopping = v3.periodic_v3_terms(**{**_single(v3.MODE_STAND1, (0., 1.), [False, False], [0.03, 0.18]), 'config': cfg})
    assert float(planted['flight']) > float(hopping['flight']) + 2.9


def test_v311_lifted_foot_touchdown_event_cost():
    cfg = v3.GaitConfig(lift_touchdown_cost=30.)
    base = _single(v3.MODE_HOP1, (0., 1.), [False, True], [0.05, 0.])
    still = v3.periodic_v3_terms(**{**base, 'config': cfg})
    event = v3.periodic_v3_terms(**{**base, 'first_contact': jnp.array([False, True]), 'config': cfg})
    assert float(still['flight']) - float(event['flight']) == pytest.approx(30.)


def test_v312_skip_gets_no_flight_bonus_in_single_leg_modes():
    cfg = v3.GaitConfig(flight_gain=15.)
    duty = v3.GaitConfig().hop1_duty
    air = 2 * math.pi * (duty + 0.5 * (1 - duty))
    flying = _single(v3.MODE_HOP1, (0., 1.), [False, False], [0.12, 0.18], phase=(air, air))
    clean = v3.periodic_v3_terms(**{**flying, 'config': cfg, 'lift_clean': 1.})
    skip = v3.periodic_v3_terms(**{**flying, 'config': cfg, 'lift_clean': 0.})
    assert float(clean['flight']) > 5. and float(skip['flight']) == pytest.approx(0., abs=1e-5)
    # Running/two-foot hop are unaffected by lift_clean.
    run = ideal((2.0, 0., 0.), v3.MODE_LOCO, (air, air))
    assert total({**run, 'lift_clean': 0.}) == pytest.approx(total(run))


def test_v313_hop_height_bonus_only_for_single_leg_hops():
    cfg = v3.GaitConfig(hop1_lift_gain=6.)
    duty = cfg.hop1_duty
    air = 2 * math.pi * (duty + 0.5 * (1 - duty))
    low = v3.periodic_v3_terms(**{**_single(v3.MODE_HOP1, (0., 1.), [False, False], [0.03, 0.18],
                                            phase=(air, air)), 'config': cfg})
    high = v3.periodic_v3_terms(**{**_single(v3.MODE_HOP1, (0., 1.), [False, False], [0.12, 0.18],
                                             phase=(air, air)), 'config': cfg})
    assert float(high['swing_height']) - float(low['swing_height']) > 3.
    walk = ideal((0.5, 0., 0.), v3.MODE_LOCO, walk_phase(0.8))
    assert total({**walk, 'config': cfg}) == pytest.approx(total({**walk, 'config': v3.GaitConfig()}))
