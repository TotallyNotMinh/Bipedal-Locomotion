"""PLAN-v2 M1 on the pinned Playground G1 flat-ground task."""

from dataclasses import asdict

import jax
from jax import numpy as jnp
import mujoco
from mujoco import mjx
from brax.envs.wrappers import training
from mujoco_playground._src import wrapper
from mujoco_playground._src.locomotion.g1 import joystick

from src.envs.humanlike_reward import (
    DEFAULT_CONFIG, HUMANLIKE_SCALES, REWARD_VERSION, gait_targets, humanlike_terms,
)


EPISODE_LENGTH = 1000
FALL_ERROR_MPS = 1.5
STATE = 'state'
FINAL = 'timeout_state'


class G1M1(joystick.Joystick):
    def __init__(self, fixed_command=None, reward_profile='reference'):
        if reward_profile not in ('reference', 'humanlike'):
            raise ValueError('reward_profile must be reference or humanlike')
        self.reward_profile = reward_profile
        config = joystick.default_config()
        config.impl = 'jax'
        config.push_config.enable = False
        if reward_profile == 'humanlike':
            # Replace conflicting gait/duplicate stand costs; retain task gates.
            config.reward_config.scales.feet_phase = 0.
            config.reward_config.scales.feet_air_time = 0.
            config.reward_config.scales.feet_slip = 0.
            config.reward_config.scales.stand_still = 0.
            config.reward_config.scales.update(HUMANLIKE_SCALES)
            config.humanlike_reward = dict(version=REWARD_VERSION, **asdict(DEFAULT_CONFIG),
                                          scales=config.reward_config.scales.to_dict())
        self.fixed_command = fixed_command
        super().__init__(task='flat_terrain', config=config)
        self.foot_pair_ids = tuple(
            mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_PAIR, name)
            for name in ('left_foot_floor', 'right_foot_floor')
        )
        if min(self.foot_pair_ids) < 0 or self.action_size != 29:
            raise ValueError('Unexpected G1 asset: expected 29 actuators and named foot-floor pairs')
        self.mj_model.pair_friction[list(self.foot_pair_ids), :2] = 1.0
        self._mjx_model = mjx.put_model(self.mj_model, impl='jax')
        if reward_profile == 'humanlike':
            self._gait_pelvis_id = self.mj_model.body('pelvis').id
            self._gait_hip_pitch = jnp.array([int(self.mj_model.joint(f'{side}_hip_pitch_joint').qposadr[0]) - 7
                                            for side in ('left', 'right')])
            self._gait_shoulder_pitch = jnp.array([
                int(self.mj_model.joint(f'{side}_shoulder_pitch_joint').qposadr[0]) - 7
                for side in ('left', 'right')])
            self._gait_sole_points = jnp.asarray(self.mj_model.geom_size[self._feet_geom_id, None, :]) * jnp.array(
                [(x, y, -1.) for x in (-1., 0., 1.) for y in (-1., 0., 1.)])

    def ground_height(self, x, y):
        """Flat baseline; mixed terrain overrides this with its collision heightfield."""
        return jnp.zeros_like(x + y)

    def _set_gait_cadence(self, state):
        targets = gait_targets(state.info['phase'], state.info['command'], jnp.zeros(2))
        info = {**state.info, 'phase_dt': jnp.ones_like(state.info['phase_dt']) *
                (2 * jnp.pi * self.dt * targets['frequency_hz'])}
        return state.replace(info=info)

    def reset(self, rng):
        state = super().reset(rng)
        return self._set_gait_cadence(state) if self.reward_profile == 'humanlike' else state

    def _humanlike_inputs(self, data, info):
        feet = data.geom_xpos[self._feet_geom_id]
        corners = feet[:, None, :] + jnp.einsum('fij,fpj->fpi',
                    data.geom_xmat[self._feet_geom_id], self._gait_sole_points)
        clearance = jnp.min(corners[..., 2] - self.ground_height(corners[..., 0], corners[..., 1]), axis=1)
        forward = data.xmat[self._gait_pelvis_id, :2, 0]
        forward = forward / jnp.maximum(jnp.linalg.norm(forward), 1e-6)
        lateral = jnp.array([-forward[1], forward[0]])
        local_command = info['command']
        world_command = forward * local_command[0] + lateral * local_command[1]
        use_world = info.get('world_cmd_enabled', False)
        world_command = jnp.where(use_world, info.get('world_cmd', world_command), world_command)
        direction = world_command / jnp.maximum(jnp.linalg.norm(world_command), 1e-6)
        probes = feet[:, None, :2] + jnp.array([0.5, 1.])[None, :, None] * DEFAULT_CONFIG.lookahead * direction
        floor = self.ground_height(feet[:, 0], feet[:, 1])
        rise = jnp.maximum(jnp.max(self.ground_height(probes[..., 0], probes[..., 1]), axis=1) - floor, 0.)
        command = jnp.where(use_world, local_command.at[:2].set(world_command), local_command)
        velocity = jnp.where(use_world, self.get_global_linvel(data, 'pelvis')[:2],
                             self.get_local_linvel(data, 'pelvis')[:2])
        pose_offset = data.qpos[7:] - self._default_pose
        pelvis = data.xpos[self._gait_pelvis_id]
        return dict(phase=info['phase'], command=command, terrain_rise=rise,
                    foot_clearance=clearance, foot_velocity=data.sensordata[self._foot_linvel_sensor_adr],
                    base_velocity=velocity, yaw_rate=self.get_gyro(data, 'pelvis')[2],
                    base_height=pelvis[2] - self.ground_height(pelvis[0], pelvis[1]),
                    nominal_height=self._init_q[2], upright=self.get_gravity(data, 'torso')[-1],
                    joint_velocity=data.qvel[6:], last_action=info['last_act'],
                    forward_fraction=jnp.abs(local_command[0]) /
                        jnp.maximum(jnp.linalg.norm(local_command[:2]), 1e-6),
                    lateral_separation=jnp.dot(feet[0, :2] - feet[1, :2], lateral),
                    hip_pitch=pose_offset[self._gait_hip_pitch],
                    shoulder_pitch=pose_offset[self._gait_shoulder_pitch])

    def humanlike_reward(self, data, action, info, done, contact):
        return humanlike_terms(**self._humanlike_inputs(data, info), action=action, done=done, contact=contact)

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        reward = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        if self.reward_profile == 'humanlike':
            reward.update(self.humanlike_reward(data, action, info, done, contact))
        return reward

    def sample_command(self, rng):
        if self.fixed_command is not None:
            return jnp.asarray(self.fixed_command, dtype=jnp.float32)
        return super().sample_command(rng)

    def _get_obs(self, data, info, contact):
        obs = super()._get_obs(data, info, contact)
        return {STATE: obs[STATE]}

    def step(self, state, action):
        if self.reward_profile == 'humanlike':
            state = self._set_gait_cadence(state)
        state = super().step(state, action)
        # Upstream computes the observation before updating these info fields.
        # The next decision sees the action just executed and its own command.
        obs = state.obs[STATE]
        obs = obs.at[9:12].set(state.info['command'])
        obs = obs.at[70:99].set(action)
        if self.reward_profile == 'humanlike':
            obs = obs.at[99:103].set(jnp.concatenate([jnp.cos(state.info['phase']), jnp.sin(state.info['phase'])]))
        bad = (~jnp.isfinite(obs).all() | ~jnp.isfinite(state.reward)
               | ~jnp.isfinite(state.data.qpos).all() | ~jnp.isfinite(state.data.qvel).all())
        metrics = jax.tree.map(lambda x: jnp.where(jnp.isfinite(x), x, 0.0), state.metrics)
        return state.replace(obs={STATE: jnp.where(bad, 0.0, obs)}, metrics=metrics,
                             reward=jnp.where(bad, -2.0, state.reward),
                             done=jnp.maximum(state.done, bad.astype(state.done.dtype)))


class TimeoutAutoReset(wrapper.Wrapper):
    """Preserve the real pre-reset final observation for the PPO loss only."""

    @staticmethod
    def _live(obs):
        return {k: v for k, v in obs.items() if not k.startswith('timeout_')}

    def reset(self, keys):
        keys = jax.vmap(jax.random.split)(keys)
        state = self.env.reset(keys[:, 0])
        finals = {timeout_key(k): jnp.zeros_like(v) for k, v in state.obs.items()}
        return state.replace(obs={**state.obs, **finals},
                             info={**state.info, 'reset_key': keys[:, 1]})

    def step(self, state, action):
        state = state.replace(obs=self._live(state.obs), done=jnp.zeros_like(state.done))
        transition = self.env.step(state, action)
        final_obs = {timeout_key(k): v for k, v in transition.obs.items()}
        done = transition.done.astype(bool)

        def reset_finished(s):
            keys = jax.vmap(jax.random.split)(s.info['reset_key'])
            # Terrain curriculum (src.envs.g1_v3): the env picks the next level from the
            # finished episode; EpisodeWrapper's step counter is restarted here.
            curriculum = getattr(self.env, 'curriculum_reset', None)
            if curriculum is not None:
                fresh = jax.vmap(curriculum)(keys[:, 0], s)
                fresh.info['steps'] = jnp.zeros_like(s.info['steps'])
            else:
                fresh = self.env.reset(keys[:, 0])

            def select(new, old):
                mask = done.reshape((done.shape[0],) + (1,) * (old.ndim - 1))
                return jnp.where(mask, new, old)

            info = {key: select(fresh.info[key], value) if key in fresh.info and key not in (
                'truncation', 'episode_done', 'episode_metrics') else value
                for key, value in s.info.items()}
            info['reset_key'] = select(keys[:, 1], s.info['reset_key'])
            return s.replace(data=jax.tree.map(select, fresh.data, s.data),
                             obs=jax.tree.map(select, fresh.obs, s.obs), info=info)

        next_state = jax.lax.cond(jnp.any(done), reset_finished, lambda s: s, transition)
        return next_state.replace(obs={**next_state.obs, **final_obs})


def timeout_key(key):
    """'state' -> 'timeout_state' (== FINAL); 'privileged_state' -> 'timeout_privileged_state'."""
    return 'timeout_' + key


def training_wrapper(env, episode_length, action_repeat, randomization_fn=None):
    if action_repeat != 1 or randomization_fn is not None:
        raise ValueError('The M1 reference uses action_repeat=1 and nominal dynamics')
    return TimeoutAutoReset(training.EpisodeWrapper(training.VmapWrapper(env), episode_length, 1))


def timeout_rewards(reward, truncated, final_value, gamma):
    return reward + gamma * jnp.where(truncated.astype(bool), jax.lax.stop_gradient(final_value), 0.0)


def with_timeout_targets(base_loss):
    """Turn timeout bootstrap into a reward term; done then cuts the GAE trace."""
    def loss(params, normalizer, data, rng, *, ppo_network, discounting, reward_scaling, **kwargs):
        extras = data.extras['state_extras']
        nxt = data.next_observation
        final_obs = {k[len('timeout_'):]: v for k, v in nxt.items() if k.startswith('timeout_')}
        final_value = ppo_network.value_network.apply(normalizer, params.value, final_obs)
        rewards = timeout_rewards(data.reward, extras['truncation'], final_value / reward_scaling, discounting)
        data = data._replace(reward=rewards, extras={**data.extras, 'state_extras': {
            **extras, 'truncation': jnp.zeros_like(extras['truncation'])}})
        return base_loss(params, normalizer, data, rng, ppo_network=ppo_network,
                         discounting=discounting, reward_scaling=reward_scaling, **kwargs)
    return loss


def evaluate_trial(env, policy, rng, horizon, reset=None, window_steps=None, recovery_from_step=None,
                   recovery_threshold=None, track_distance=False):
    """Returns (survived_steps, mean_error); with ``window_steps`` also the mean
    error of the velocity averaged over the last ``window_steps`` steps (about one
    gait cycle), which ignores intra-stride sway. Falls count as FALL_ERROR_MPS.

    When the env exposes ``_foot_contact`` the windowed variant also returns a
    gait vector over surviving steps: [flight steps, double-support steps,
    lifted-foot-touch steps, sum of swing apex heights, number of swings].
    The apex is the highest sole clearance of a non-lifted foot during an airborne
    phase of at least 0.1 s, recorded at its touchdown (step / hop height).

    With ``recovery_from_step`` (and a window) it also returns, last, the number of
    steps from that step until the windowed error is back at or below
    ``recovery_threshold`` for good (the last step at which it exceeded the
    threshold, plus one; 0 if it never did). Falls return ``horizon``.

    With ``track_distance`` (and a window) it returns, very last, the horizontal distance (m)
    from the start position to the last position before a fall or the end (terrain study)."""
    reset_key, action_key = jax.random.split(rng)
    state = (reset or env.reset)(reset_key)
    window = int(window_steps or 1)
    gait = hasattr(env, '_foot_contact')
    min_air = int(round(0.1 / env.dt)) if gait else 0

    def step(carry, t):
        s, alive, length, total_error, total_avg, buf, stats, amax, air, prev, last_bad, pos = carry
        action, _ = policy(s.obs, action_key)
        command = s.info['command'][:2]
        candidate = env.step(s, action)
        diff = env.get_local_linvel(candidate.data, 'pelvis')[:2] - command
        if 'world_cmd' in candidate.info:
            world_diff = env.get_global_linvel(candidate.data, 'pelvis')[:2] - candidate.info['world_cmd']
            diff = jnp.where(candidate.info['world_cmd_enabled'], world_diff, diff)
        error = jnp.linalg.norm(diff)
        buf = buf.at[t % window].set(diff)
        avg_error = jnp.linalg.norm(jnp.sum(buf, axis=0) / jnp.minimum(t + 1, window))
        active = alive & ~candidate.done.astype(bool) & jnp.isfinite(error)
        error = jnp.where(active, jnp.minimum(error, FALL_ERROR_MPS), FALL_ERROR_MPS)
        avg_error = jnp.where(active & jnp.isfinite(avg_error), jnp.minimum(avg_error, FALL_ERROR_MPS), FALL_ERROR_MPS)
        if recovery_from_step is not None:
            bad = (t >= recovery_from_step) & ~(active & (avg_error <= recovery_threshold))
            last_bad = jnp.where(bad, t, last_bad)
        if gait:
            contact = env._foot_contact(candidate.data).astype(bool)
            lift = candidate.info.get('v3_lift', jnp.zeros(2))
            height = env._sole_heights(candidate.data)
            airborne = ~contact
            amax = jnp.where(airborne, jnp.maximum(amax, height), amax)
            touchdown = contact & ~prev & (air >= min_air)  # air = airborne steps before this one
            air = jnp.where(airborne, air + 1, 0)
            w = touchdown.astype(jnp.float32) * (1. - lift) * active
            stats = stats + jnp.stack([
                (active & airborne.all()).astype(jnp.float32),
                (active & contact.all()).astype(jnp.float32),
                (active & jnp.any((lift > 0) & contact)).astype(jnp.float32),
                jnp.sum(w * amax), jnp.sum(w)])
            amax = jnp.where(contact, 0., amax)
            prev = contact
        pos = jnp.where(active, candidate.data.qpos[:2], pos)
        return (candidate, active, length + active.astype(jnp.int32), total_error + error,
                total_avg + avg_error, buf, stats, amax, air, prev, last_bad, pos), None

    init = (state, jnp.bool_(True), jnp.int32(0), jnp.float32(0), jnp.float32(0), jnp.zeros((window, 2)),
            jnp.zeros(5), jnp.zeros(2), jnp.zeros(2, jnp.int32), jnp.ones(2, bool),
            jnp.int32(-1 if recovery_from_step is None else recovery_from_step - 1), state.data.qpos[:2])
    (_, _, length, error, avg, _, stats, _, _, _, last_bad, pos), _ = jax.lax.scan(step, init, jnp.arange(horizon))
    if window_steps is None:
        return length, error / horizon
    out = (length, error / horizon, avg / horizon) + ((stats,) if gait else ())
    if recovery_from_step is not None:
        recovery = jnp.where(length < horizon, horizon, last_bad + 1 - recovery_from_step)
        out = out + (recovery,)
    if track_distance:
        out = out + (jnp.linalg.norm(pos - state.data.qpos[:2]),)
    return out
