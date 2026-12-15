"""periodic_v3: clock-based reward for stand / walk / run / hop on flat ground.

Design: docs/TRAINING-PLAN-BASELINE-MLP512-VI.md, section 4; docs/REWARD_AND_CURRICULUM.md. A per-foot gait clock
(periodic reward composition, Siekmann et al. 2021) selects the gait: the
left/right phase offset (pi for walk/run, 0 for hop) and the stance duty factor
(a function of commanded speed). Gait rewards are dense and depend only on the
clock, never on tracking quality, so they give gradient before tracking is
learned. No motion capture is used: "human-like" means biomechanical targets.

All functions are pure JAX; inputs use SI units, feet ordered left/right.
Weights in ``SCALES`` are applied by the upstream task, which then multiplies
the weighted sum by ctrl dt exactly once.
"""

from dataclasses import asdict, dataclass
import math

from jax import numpy as jnp


REWARD_VERSION = 'periodic_v3'
REWARD_REVISION = '3.13'  # 3.12 in backups/v3_12; 3.11 in backups/v3_11; 3.10 in backups/v3_10; 3.9 in backups/v3_9; 3.8 in backups/v3_8; 3.7 in backups/v3_7; 3.6 in backups/v3_6; 3.2-3.5 in backups/v3_2  # 3.0 backed up in backups/v3_0
MODE_STAND, MODE_LOCO, MODE_HOP = 0, 1, 2
# v3.7 single-leg modes; ``lift`` (2,) marks the foot held off the ground.
MODE_STAND1, MODE_HOP1 = 3, 4
TWO_PI = 2 * math.pi


@dataclass(frozen=True)
class GaitConfig:
    # Walk: duty 0.62 -> 0.55, stride frequency 1.0 + 0.3 v (Hz).
    walk_duty_slow: float = 0.62
    walk_duty_fast: float = 0.55
    walk_freq_base: float = 1.0
    walk_freq_gain: float = 0.3
    # Walk->run blend between these speeds (Froude ~0.5 for a 0.68 m leg).
    run_blend_start: float = 1.4
    run_blend_end: float = 1.8
    # Run: duty 0.40 -> 0.33, frequency 1.5 -> 1.8 Hz up to run_speed_top.
    run_duty_start: float = 0.40
    run_duty_fast: float = 0.33
    run_freq_start: float = 1.5
    run_freq_top: float = 1.8
    run_speed_top: float = 2.5
    # Two-legged periodic hop.
    hop_duty: float = 0.45
    hop_freq: float = 1.8
    # Swing apex of the sole above the floor (m).
    walk_clearance: float = 0.08
    run_clearance: float = 0.12
    hop_clearance: float = 0.10
    clearance_sigma: float = 0.03
    # Smooth stance indicator width, as a fraction of the cycle.
    kappa: float = 0.04
    # Maximum phase-offset change rate (rad/s): pi in 0.5 s.
    offset_rate: float = 2 * math.pi
    # Tracking tolerance sigma_v = max(min, gain * |c|) (m/s).
    # v3.1: tighter at low speed (0.25 let a half-speed gait keep ~76%).
    track_sigma_min: float = 0.15
    track_sigma_gain: float = 0.25
    # v3.2: tracking uses an EMA of pelvis velocity / yaw rate with this time
    # constant (s). Instantaneous tracking let S1 policies rock the pelvis at
    # ~4 Hz (vx sawtooth +0.5/-1.0, zero net motion) for ~50% of track_lin.
    track_filter_tau: float = 0.5
    # v3.3 run shaping (defaults keep v3.2 behaviour): flight bonus multiplier and
    # a double-support cost scaled by the run blend, so a fast walk loses to a run.
    flight_gain: float = 1.0
    run_ds_cost: float = 0.0
    # v3.5 hop: cost for both feet planted while the clock says both should be airborne.
    hop_air_cost: float = 0.0
    # v3.6 hop: cost for single support (feet must take off and land together).
    hop_single_cost: float = 0.0
    # v3.7 single-leg stand / hop (S4): the lifted foot is held at lift_height
    # (sole clearance) and must not touch; the support foot hops with its own clock.
    hop1_duty: float = 0.5
    hop1_freq: float = 1.5
    hop1_clearance: float = 0.15
    lift_height: float = 0.18
    lift_touch_cost: float = 3.0
    hop1_air_cost: float = 3.0
    force_cap_hop1: float = 4.0
    # v3.8: linear shaping for the lifted foot (the clearance kernel is only 3 cm wide,
    # so a foot just off the floor earned nothing and the policy never started lifting).
    lift_gain: float = 0.0
    # v3.9: linear swing-height shaping for non-lifted swing feet (walk/run steps and
    # the hopping foot) toward the schedule apex; the 3 cm kernel gave no gradient
    # below ~8 cm. Plus a cost for the support foot leaving the floor in stand1.
    swing_lift_gain: float = 0.0
    stand1_air_cost: float = 0.0
    # v3.11: one-off cost per touchdown of the lifted foot (per-step cost plateaued at
    # ~14% touch: brief landings on the lifted foot between hops).
    lift_touchdown_cost: float = 0.0
    # v3.12: in single-leg modes the flight bonus only pays once the lifted foot has been
    # off the floor for lift_clean_s (block11 hop_l 'skipped': it pushed off the lifted
    # foot every cycle because the extra push earned more flight bonus). 0 disables.
    lift_clean_s: float = 0.0
    # v3.13: hop-specific linear height bonus for the hopping (support) foot in its
    # swing window, up to hop1_clearance (blocks 12-14: clean hops but 3-5 cm apex).
    hop1_lift_gain: float = 0.0
    # Yaw-rate kernel exp(-err^2 / track_yaw_sigma_sq). 0.25 let S2 under-turn
    # by 25% (0.38 of 0.5 rad/s) for ~94% of the term.
    track_yaw_sigma_sq: float = 0.25
    # Style targets.
    lean_gain: float = 0.04
    lean_max: float = 0.12
    upright_sigma: float = 0.08
    # v3.1: hinge cost on torso tilt beyond the lean target (rad).
    tilt_deadband: float = 0.10
    # v3.1: fraction of gait/style rewards kept when tracking fails (moving only).
    task_gate_floor: float = 0.5
    run_height_drop: float = 0.03
    height_sigma: float = 0.04
    arm_gain_walk: float = 0.5
    arm_gain_run: float = 0.8
    elbow_walk: float = 0.6
    elbow_run: float = 1.4
    feet_width_min: float = 0.10
    feet_width_max: float = 0.28
    knee_stance_min: float = 0.10
    knee_stance_max: float = 1.0
    landing_knee_min: float = 0.35
    foot_yaw_deadband: float = 0.2
    arm_deadband: float = 0.15
    waist_yaw_deadband: float = 0.15
    # Contact force caps as multiples of body weight.
    force_cap_walk: float = 1.5
    force_cap_run: float = 2.8
    force_cap_hop: float = 3.5
    swing_force_fraction: float = 0.15
    stance_speed_scale: float = 0.10

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('GaitConfig values must be finite')
        if not (0.5 < self.walk_duty_fast <= self.walk_duty_slow < 1
                and 0 < self.run_duty_fast <= self.run_duty_start < 0.5
                and 0 < self.hop_duty < 1
                and 0 < self.run_blend_start < self.run_blend_end < self.run_speed_top
                and self.kappa > 0 and self.clearance_sigma > 0
                and min(self.walk_clearance, self.run_clearance, self.hop_clearance) > 0
                and self.feet_width_min < self.feet_width_max):
            raise ValueError('Inconsistent gait duty, speed, clearance or width settings')


DEFAULT_GAIT = GaitConfig()

# Weights before ctrl dt. Groups: task, gait, style (x lambda_style),
# landing (x lambda_style), regularisation (x lambda_reg), stand, limits.
SCALES = dict(
    track_lin=1.5, track_yaw=0.8, alive=0.5, termination=-100.0,
    lin_vel_z=-0.5, ang_vel_xy=-0.15, torso_tilt=-3.0,
    gait_clock=1.0, swing_height=0.5, contact_sync=0.3, flight=0.3,
    torso_upright=0.6, pelvis_height=0.4, pelvis_level=-0.3, arm_swing=0.3,
    elbow_pose=0.15, arm_tuck=-0.3, waist=-0.5, hip_dev=-0.25, knee_stance=-0.3,
    foot_flat=-0.5, foot_yaw=-0.2, feet_width=-1.0,
    stand_pose=-0.5, stand_still=-1.0,
    impact=-0.5, touchdown_vel=-1.0, landing_knee=-0.5,
    action_rate=-0.02, action_smooth=-0.01, dof_acc=-2.5e-7, torque=-0.05,
    energy=-0.02, dof_pos_limits=-1.0, collision=-0.1,
)
STYLE_TERMS = ('torso_upright', 'pelvis_height', 'pelvis_level', 'arm_swing', 'elbow_pose',
               'arm_tuck', 'waist', 'hip_dev', 'knee_stance', 'foot_flat', 'foot_yaw',
               'feet_width', 'impact', 'touchdown_vel', 'landing_knee')
REG_TERMS = ('action_rate', 'action_smooth', 'dof_acc', 'torque', 'energy')


def wrap_angle(x):
    return jnp.mod(x + jnp.pi, TWO_PI) - jnp.pi


def gait_schedule(command, mode, config=DEFAULT_GAIT):
    """Duty factor, stride frequency, run blend and swing apex for one command."""
    command = jnp.asarray(command)
    speed = jnp.linalg.norm(command[:2])
    mode = jnp.asarray(mode)
    hop = mode == MODE_HOP
    stand1, hop1 = mode == MODE_STAND1, mode == MODE_HOP1
    single = stand1 | hop1
    stand = ~hop & ~single & (speed < 1e-4) & (jnp.abs(command[2]) < 1e-4)
    walk_frac = jnp.clip(speed / config.run_blend_start, 0., 1.)
    blend = jnp.clip((speed - config.run_blend_start) /
                     (config.run_blend_end - config.run_blend_start), 0., 1.)
    run_frac = jnp.clip((speed - config.run_blend_end) /
                        (config.run_speed_top - config.run_blend_end), 0., 1.)
    walk_duty = config.walk_duty_slow + walk_frac * (config.walk_duty_fast - config.walk_duty_slow)
    run_duty = config.run_duty_start + run_frac * (config.run_duty_fast - config.run_duty_start)
    walk_freq = config.walk_freq_base + config.walk_freq_gain * jnp.minimum(speed, config.run_blend_start)
    run_freq = config.run_freq_start + run_frac * (config.run_freq_top - config.run_freq_start)
    loco_duty = (1 - blend) * walk_duty + blend * run_duty
    loco_freq = (1 - blend) * walk_freq + blend * run_freq
    loco_peak = config.walk_clearance + blend * (config.run_clearance - config.walk_clearance)
    return dict(
        stand=stand, hop=hop, stand1=stand1, hop1=hop1, single=single,
        duty=jnp.where(stand | stand1, 1., jnp.where(hop, config.hop_duty,
                                                     jnp.where(hop1, config.hop1_duty, loco_duty))),
        frequency_hz=jnp.where(stand | stand1, 0., jnp.where(hop, config.hop_freq,
                                                             jnp.where(hop1, config.hop1_freq, loco_freq))),
        run_blend=jnp.where(stand | hop | single, 0., blend),
        swing_peak=jnp.where(stand | stand1, 0., jnp.where(hop, config.hop_clearance,
                                                           jnp.where(hop1, config.hop1_clearance, loco_peak))),
        offset_target=jnp.where(hop | single, 0., jnp.pi),
    )


def clock(phase, duty, peak, config=DEFAULT_GAIT):
    """Smooth stance probability and swing-height target per foot.

    The cycle fraction p = phase / 2pi (mod 1); stance occupies [0, duty).
    """
    p = jnp.mod(jnp.asarray(phase) / TWO_PI, 1.)
    centre = duty / 2
    distance = jnp.abs(jnp.mod(p - centre + 0.5, 1.) - 0.5)
    stance = 1. / (1. + jnp.exp(-(centre - distance) / config.kappa))
    stance = jnp.where(duty >= 1., 1., stance)
    in_swing = (p >= duty) & (duty < 1.)
    progress = jnp.clip((p - duty) / jnp.maximum(1. - duty, 1e-6), 0., 1.)
    height = jnp.where(in_swing, peak * jnp.square(jnp.sin(jnp.pi * progress)), 0.)
    return stance, height


def advance_phase(phase, frequency_hz, offset_target, dt, config=DEFAULT_GAIT):
    """Advance the left clock; steer the right clock's offset at a bounded rate."""
    left = phase[0] + TWO_PI * frequency_hz * dt
    offset = wrap_angle(phase[1] - phase[0])
    delta = wrap_angle(offset_target - offset)
    max_step = config.offset_rate * dt
    offset = offset + jnp.clip(delta, -max_step, max_step)
    return wrap_angle(jnp.stack([left, left + offset]))


def _relu(x):
    return jnp.maximum(x, 0.)


def periodic_v3_terms(*, command, mode, phase, base_velocity, base_vz, yaw_rate, torso_angvel_xy,
                      contact, first_contact, foot_force, foot_velocity_xy, last_foot_vz,
                      foot_clearance, foot_tilt, foot_yaw_error, lateral_separation,
                      torso_pitch, torso_roll, pelvis_roll, pelvis_height, nominal_height,
                      nominal_torso_pitch, hip_pitch, hip_roll, hip_yaw, knee, shoulder_pitch,
                      shoulder_roll, shoulder_yaw, elbow, waist, pose_offset, pose_weights,
                      joint_velocity, joint_acc, torque, torque_limit, action, last_action,
                      last_last_action, limit_violation, collision, done, body_weight,
                      lambda_style=1., lambda_reg=1., config=DEFAULT_GAIT, track_velocity=None, lift=None,
                      lift_clean=1.):
    """Unweighted bounded terms. Positive terms vanish on the terminal step.

    Joint inputs: hip/shoulder pitch, hip roll/yaw, shoulder roll/yaw and waist
    (yaw, roll, pitch) are offsets from the default pose; knee and elbow are
    absolute angles. ``base_velocity`` is pelvis-frame XY; ``foot_tilt`` is the
    squared horizontal part of each sole normal.
    """
    command = jnp.asarray(command)
    sched = gait_schedule(command, mode, config)
    stand, hop, blend = sched['stand'], sched['hop'], sched['run_blend']
    stand1, hop1, single = sched['stand1'], sched['hop1'], sched['single']
    lift = jnp.zeros(2) if lift is None else jnp.asarray(lift, jnp.float32)
    lift = jnp.where(single, lift, 0.)
    support = jnp.where(single, 1. - lift, 0.)
    moving = ~stand
    dynamic = jnp.maximum(blend, (hop | hop1).astype(jnp.float32))
    stance_p, height_target = clock(phase, sched['duty'], sched['swing_peak'], config)
    # v3.7: a lifted foot is always in swing, held at lift_height.
    stance_p = jnp.where(lift > 0, 0., stance_p)
    height_target = jnp.where(lift > 0, config.lift_height, height_target)
    swing_p = 1. - stance_p
    contact = jnp.asarray(contact).astype(jnp.float32)
    first_contact = jnp.asarray(first_contact).astype(jnp.float32)
    alive = 1. - jnp.asarray(done).astype(jnp.float32)
    speed = jnp.linalg.norm(command[:2])

    # Task.
    sigma = jnp.maximum(config.track_sigma_min, config.track_sigma_gain * speed)
    tv = base_velocity if track_velocity is None else jnp.asarray(track_velocity)[:2]
    ty = yaw_rate if track_velocity is None else jnp.asarray(track_velocity)[2]
    track_lin = jnp.exp(-jnp.sum(jnp.square(tv - command[:2])) / sigma**2)
    track_yaw = jnp.exp(-jnp.square(ty - command[2]) / config.track_yaw_sigma_sq)
    lin_vel_z = (1. - dynamic) * jnp.square(base_vz)
    ang_vel_xy = jnp.sum(jnp.square(torso_angvel_xy))

    # Gait clock: no load in swing, no foot motion while loaded in stance.
    swing_term = jnp.exp(-jnp.square(foot_force / (config.swing_force_fraction * body_weight)))
    stance_term = contact * jnp.exp(-jnp.sum(jnp.square(foot_velocity_xy), axis=-1) /
                                    config.stance_speed_scale**2)
    gait_clock = 0.5 * jnp.sum(swing_p * swing_term + stance_p * stance_term)
    swing_height = 0.5 * jnp.sum(swing_p * jnp.exp(-jnp.square(foot_clearance - height_target) /
                                                    config.clearance_sigma**2))
    peak = jnp.maximum(sched['swing_peak'], 1e-3)
    swing_height = swing_height + config.swing_lift_gain * 0.5 * jnp.sum(
        swing_p * (1. - lift) * jnp.clip(foot_clearance / peak, 0., 1.))
    swing_height = swing_height + config.hop1_lift_gain * hop1 * jnp.sum(
        support * swing_p * jnp.clip(foot_clearance / config.hop1_clearance, 0., 1.))
    swing_height = jnp.where(stand, 0., swing_height)
    # v3.4: the flight bonus only pays while the command is tracked (no jumping in place).
    clean = jnp.where(single, jnp.asarray(lift_clean, jnp.float32), 1.)
    flight = (config.flight_gain * clean * track_lin * dynamic * swing_p[0] * swing_p[1] * (1. - contact[0]) * (1. - contact[1])
              - config.run_ds_cost * blend * contact[0] * contact[1]
              - config.hop_air_cost * hop * swing_p[0] * swing_p[1] * contact[0] * contact[1]
              - config.hop_single_cost * hop * jnp.abs(contact[0] - contact[1])
              # v3.7: lifted foot touching, or the hopping foot planted in its airborne window.
              - config.lift_touch_cost * jnp.sum(lift * contact)
              + config.lift_gain * jnp.sum(lift * jnp.clip(foot_clearance / config.lift_height, 0., 1.))
              - config.hop1_air_cost * hop1 * jnp.sum(support * swing_p * contact)
              - config.stand1_air_cost * stand1 * jnp.sum(support * (1. - contact))
              - config.lift_touchdown_cost * jnp.sum(lift * first_contact))
    # v3.5: synchrony only pays when it matches the hop clock (standing still no longer earns it).
    contact_sync = hop * (contact[0] * contact[1] * 0.5 * (stance_p[0] + stance_p[1]) +
                          (1. - contact[0]) * (1. - contact[1]) * 0.5 * (swing_p[0] + swing_p[1]))

    # Style.
    lean = nominal_torso_pitch + jnp.clip(config.lean_gain * command[0], 0., config.lean_max)
    torso_tilt = (jnp.square(_relu(jnp.abs(torso_pitch - lean) - config.tilt_deadband)) +
                  jnp.square(_relu(jnp.abs(torso_roll) - config.tilt_deadband)))
    torso_upright = jnp.exp(-(jnp.square(torso_pitch - lean) + jnp.square(torso_roll)) /
                            config.upright_sigma**2)
    height_goal = nominal_height - config.run_height_drop * blend
    # v3.3: the height bonus no longer vanishes in a run's flight phase.
    pelvis_height_r = (jnp.maximum(jnp.max(contact), dynamic) * jnp.exp(-jnp.square(pelvis_height - height_goal) /
                                                   config.height_sigma**2))
    pelvis_level = jnp.square(pelvis_roll)
    forward_fraction = jnp.abs(command[0]) / jnp.maximum(speed, 1e-6)
    arm_gain = config.arm_gain_walk + blend * (config.arm_gain_run - config.arm_gain_walk)
    contralateral = jnp.exp(-jnp.sum(jnp.square(shoulder_pitch + arm_gain * hip_pitch)) / 0.04)
    synchronous = jnp.exp(-jnp.square(shoulder_pitch[0] - shoulder_pitch[1]) / 0.04)
    arm_swing = moving * jnp.where(hop | single, synchronous, forward_fraction * contralateral)
    elbow_goal = config.elbow_walk + blend * (config.elbow_run - config.elbow_walk)
    elbow_pose = jnp.mean(jnp.exp(-jnp.square(elbow - elbow_goal) / 0.1))
    arm_tuck = jnp.sum(jnp.square(_relu(jnp.abs(shoulder_roll) - config.arm_deadband)) +
                       jnp.square(_relu(jnp.abs(shoulder_yaw) - config.arm_deadband)))
    waist_cost = (jnp.square(waist[1]) + jnp.square(waist[2]) +
                  jnp.square(_relu(jnp.abs(waist[0]) - config.waist_yaw_deadband)))
    roll_weight = jnp.where(jnp.abs(command[1]) > 0.1, 0.2, 1.)
    hip_dev = jnp.sum(roll_weight * jnp.square(hip_roll) + jnp.square(hip_yaw))
    knee_stance = jnp.sum(contact * (_relu(config.knee_stance_min - knee) +
                                     _relu(knee - config.knee_stance_max)))
    foot_flat = jnp.sum(contact * foot_tilt)
    foot_yaw = jnp.sum(jnp.square(_relu(jnp.abs(foot_yaw_error) - config.foot_yaw_deadband)))
    width = (jnp.square(_relu(config.feet_width_min - lateral_separation)) +
             jnp.square(_relu(lateral_separation - config.feet_width_max)))
    # v3.10: single-leg modes keep the width limits too, so the lifted foot stays
    # under the hip (stair-like knee lift) instead of being held out to the side.
    feet_width = jnp.minimum(width / 0.05**2, 4.)

    # Landing.
    cap = jnp.where(hop, config.force_cap_hop, jnp.where(hop1, config.force_cap_hop1,
                    config.force_cap_walk + blend * (config.force_cap_run - config.force_cap_walk)))
    impact = jnp.sum(jnp.minimum(_relu(foot_force - cap * body_weight) / body_weight, 5.))
    touchdown_vel = jnp.sum(first_contact * jnp.minimum(jnp.square(last_foot_vz), 25.))
    landing_knee = dynamic * jnp.sum(first_contact * _relu(config.landing_knee_min - knee))

    # Standing.
    stand_pose = stand * jnp.sum(pose_weights * jnp.square(pose_offset))
    still = (jnp.sum(jnp.square(base_velocity)) / 0.1**2 + jnp.square(yaw_rate) / 0.3**2 +
             0.01 * jnp.sum(jnp.square(joint_velocity)))
    stand_still = (stand | stand1) * still / (1. + still)

    # Regularisation.
    action_rate = jnp.sum(jnp.square(action - last_action))
    action_smooth = jnp.sum(jnp.square(action - 2 * last_action + last_last_action))
    dof_acc = jnp.sum(jnp.square(joint_acc))
    torque_cost = jnp.sum(jnp.square(torque / torque_limit))
    energy = jnp.sum(jnp.abs(torque * joint_velocity)) / (body_weight * speed + 30.)

    # v3.1 task gate: while moving, gait/style bonuses shrink when the command
    # is not tracked, so a frozen or bowed posture cannot farm them.
    gate = jnp.where(moving, config.task_gate_floor + (1. - config.task_gate_floor) * track_lin, 1.)
    gait_clock, swing_height = gate * gait_clock, gate * swing_height
    torso_upright, pelvis_height_r = gate * torso_upright, gate * pelvis_height_r
    arm_swing, elbow_pose = gate * arm_swing, gate * elbow_pose

    terms = dict(
        track_lin=alive * track_lin, track_yaw=alive * track_yaw, alive=alive,
        termination=1. - alive, lin_vel_z=lin_vel_z, ang_vel_xy=ang_vel_xy, torso_tilt=torso_tilt,
        gait_clock=alive * gait_clock, swing_height=alive * swing_height,
        contact_sync=alive * contact_sync, flight=alive * flight,
        torso_upright=alive * torso_upright, pelvis_height=alive * pelvis_height_r,
        pelvis_level=pelvis_level, arm_swing=alive * arm_swing,
        elbow_pose=alive * elbow_pose, arm_tuck=arm_tuck, waist=waist_cost, hip_dev=hip_dev,
        knee_stance=knee_stance, foot_flat=foot_flat, foot_yaw=foot_yaw, feet_width=feet_width,
        stand_pose=stand_pose, stand_still=stand_still,
        impact=impact, touchdown_vel=touchdown_vel, landing_knee=landing_knee,
        action_rate=action_rate, action_smooth=action_smooth, dof_acc=dof_acc,
        torque=torque_cost, energy=energy, dof_pos_limits=limit_violation, collision=collision,
    )
    for name in STYLE_TERMS:
        terms[name] = lambda_style * terms[name]
    for name in REG_TERMS:
        terms[name] = lambda_reg * terms[name]
    return {name: jnp.asarray(value, jnp.float32) for name, value in terms.items()}


def weighted_sum(terms, scales=SCALES):
    return sum(terms[name] * scales[name] for name in scales)
