"""Experimental recovery/gait shaping; no mocap or learned-gait guarantee."""

from dataclasses import asdict, dataclass
import math

from jax import numpy as jnp


REWARD_VERSION = 'heuristic_v2_recovery'


@dataclass(frozen=True)
class HumanlikeConfig:
    walk_clearance: float = 0.06
    run_clearance: float = 0.12
    max_clearance: float = 0.22
    terrain_gain: float = 0.8
    lookahead: float = 0.30
    run_start_speed: float = 1.0
    run_full_speed: float = 1.8
    walk_frequency: float = 1.3
    run_frequency: float = 2.2
    walk_duty: float = 0.62
    run_duty: float = 0.45
    moving_threshold: float = 0.02
    height_sigma: float = 0.035
    recovery_tracking_scale: float = 0.25
    stand_velocity_scale: float = 0.2
    stand_yaw_scale: float = 0.5
    balance_height_sigma: float = 0.25
    minimum_height_ratio: float = 0.6

    def __post_init__(self):
        if not all(math.isfinite(value) for value in asdict(self).values()):
            raise ValueError('Gait configuration must be finite')
        if not (0 < self.walk_clearance <= self.run_clearance <= self.max_clearance
                and 0 <= self.run_start_speed < self.run_full_speed
                and 0 < self.walk_frequency <= self.run_frequency
                and 0 < self.run_duty < 0.5 < self.walk_duty < 1
                and self.lookahead > 0 and self.height_sigma > 0
                and self.recovery_tracking_scale > 0 and self.stand_velocity_scale > 0
                and self.stand_yaw_scale > 0 and self.balance_height_sigma > 0
                and 0 < self.minimum_height_ratio < 1
                and self.moving_threshold > 0 and self.terrain_gain >= 0):
            raise ValueError('Invalid gait clearance, speed, frequency, duty or scale')


DEFAULT_CONFIG = HumanlikeConfig()

# Upstream multiplies the weighted sum by control dt exactly once.
HUMANLIKE_SCALES = dict(human_clearance=0.5, human_contact=0.25,
                       human_arm_swing=0.05, human_stance_slip=-0.15,
                       human_feet_width=-1.0, human_action_rate=-0.01,
                       human_stand=-0.5, human_balance=2., human_height=-3.)


def gait_targets(phase, command, terrain_rise, config=DEFAULT_CONFIG):
    """Targets use sole clearance, in meters above the local supporting terrain.

    Phase is a per-foot angle; the environment keeps left/right half a cycle
    apart. Duty factor describes the fraction of a cycle assigned to stance.
    Running is only a speed-conditioned target, not evidence of learned flight.
    """
    speed = jnp.linalg.norm(command[:2])
    moving = (speed > config.moving_threshold) | (jnp.abs(command[2]) > config.moving_threshold)
    blend = jnp.clip((speed - config.run_start_speed) /
                     (config.run_full_speed - config.run_start_speed), 0., 1.)
    duty = config.walk_duty + blend * (config.run_duty - config.walk_duty)
    frequency = config.walk_frequency + blend * (config.run_frequency - config.walk_frequency)
    peak = jnp.minimum(config.max_clearance, config.walk_clearance +
                       blend * (config.run_clearance - config.walk_clearance) +
                       config.terrain_gain * jnp.maximum(terrain_rise, 0.))
    fraction = jnp.mod(phase / (2 * jnp.pi), 1.)
    progress = jnp.clip((fraction - duty) / (1. - duty), 0., 1.)
    clearance = jnp.where(moving, peak * jnp.square(jnp.sin(jnp.pi * progress)), 0.)
    return dict(clearance=clearance, swing_peak=jnp.where(moving, peak, 0.),
                stance=(fraction < duty) | ~moving, moving=moving, run_blend=blend,
                duty_factor=duty, frequency_hz=jnp.where(moving, frequency, 0.))


def humanlike_terms(*, phase, command, terrain_rise, foot_clearance, foot_velocity,
                    contact, base_velocity, yaw_rate, joint_velocity, action,
                    last_action, lateral_separation, hip_pitch, shoulder_pitch,
                    done, forward_fraction=None, base_height=0.8, nominal_height=0.8,
                    upright=1., config=DEFAULT_CONFIG):
    """Unweighted bounded shaping terms; all velocities must use the command frame.

    No mocap/reference motion is used. Style rewards require useful command
    progress, velocity tracking, positive height and uprightness. Balance is
    command-independent. All positive terms vanish on termination; costs remain.
    Heights are pelvis meters above local terrain and its nominal reset height;
    their defaults preserve standalone fixture compatibility, not environment
    measurements. These incentives do not change physics or termination gates.
    Feet inputs are ordered left/right. Hip/shoulder pitch are pose offsets.
    """
    target = gait_targets(phase, command, terrain_rise, config)
    speed = jnp.linalg.norm(command[:2])
    tracking_scale = jnp.maximum(config.recovery_tracking_scale, 0.5 * speed)
    tracking = jnp.exp(-jnp.sum(jnp.square(base_velocity - command[:2])) /
                       jnp.square(tracking_scale) - jnp.square(yaw_rate - command[2]) / 0.25)
    # A wider recovery tolerance must not pay for idle/reverse/orthogonal motion.
    translation_progress = jnp.sum(base_velocity * command[:2]) / jnp.maximum(speed**2, 1e-6)
    yaw_denominator = jnp.where(jnp.abs(command[2]) > config.moving_threshold, command[2], 1.)
    yaw_progress = jnp.where(jnp.abs(command[2]) > config.moving_threshold,
                             yaw_rate / yaw_denominator, 0.)
    progress = jnp.clip(jnp.where(speed > config.moving_threshold,
                                  translation_progress, yaw_progress), 0., 1.)
    alive = ~jnp.asarray(done, bool)
    above_floor = jnp.asarray(base_height) > 0.
    active = (target['moving'].astype(jnp.float32) * alive * above_floor *
              (jnp.asarray(upright) > 0.) * tracking * progress)
    balance = (alive * above_floor * jnp.clip(upright, 0., 1.)**2 *
               jnp.exp(-jnp.square((base_height - nominal_height) / config.balance_height_sigma)))
    minimum_height = config.minimum_height_ratio * nominal_height
    height = jnp.clip((minimum_height - base_height) / jnp.maximum(minimum_height, 1e-6), 0., 1.)
    clearance_error = jnp.mean(jnp.square(foot_clearance - target['clearance']))
    clearance = jnp.exp(-clearance_error / config.height_sigma**2)
    contact_match = 1. - jnp.mean(jnp.not_equal(contact, target['stance']).astype(jnp.float32))
    # Homolateral arm and leg swing in opposition; fade on sideways/turn commands.
    if forward_fraction is None:
        forward_fraction = jnp.abs(command[0]) / jnp.maximum(speed, 1e-6)
    arm_match = jnp.exp(-jnp.mean(jnp.square(shoulder_pitch + 0.5 * hip_pitch)) / 0.04)
    slip = jnp.mean(contact * jnp.sum(jnp.square(foot_velocity[:, :2]), axis=-1))
    width = jnp.square(jnp.maximum(0.15 - lateral_separation, 0.)) + \
        jnp.square(jnp.maximum(lateral_separation - 0.40, 0.))
    # Keep every quiet-stance component dense instead of clipping the sum early.
    stand = (jnp.sum(jnp.square(base_velocity)) / config.stand_velocity_scale**2 +
             jnp.square(yaw_rate) / config.stand_yaw_scale**2 +
             0.02 * jnp.mean(jnp.square(joint_velocity)) +
             jnp.mean(jnp.square(foot_clearance)) / 0.03**2 +
             jnp.mean(~jnp.asarray(contact, bool)))
    return dict(human_clearance=active * clearance,
                human_contact=active * contact_match,
                human_arm_swing=active * forward_fraction * arm_match,
                human_stance_slip=jnp.minimum(slip, 4.),
                human_feet_width=jnp.minimum(width / 0.1**2, 4.),
                human_action_rate=jnp.minimum(jnp.mean(jnp.square(action - last_action)), 4.),
                human_stand=jnp.where(target['moving'], 0., stand / (1. + stand)),
                human_balance=balance, human_height=height)
