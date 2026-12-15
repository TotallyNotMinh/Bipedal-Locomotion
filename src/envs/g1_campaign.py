"""Opt-in staged curriculum environments; the reference M1 is never modified."""
from copy import deepcopy

import jax
from jax import numpy as jnp
import numpy as np

from mujoco import mjx

from src.envs.g1_m1 import G1M1, STATE
from src.envs.g1_m1_terrain import G1TerrainM1, SUPPORTED


def _validate_commands(stage):
    cmd = stage['command']
    for name in ('speed_bins', 'forward_speed_bins'):
        if name == 'forward_speed_bins' and name not in cmd:
            continue
        bins = np.asarray(cmd[name], dtype=float)
        if (bins.ndim != 2 or bins.shape[1:] != (2,) or not len(bins)
                or not np.isfinite(bins).all() or np.any(bins[:, 0] <= 0)
                or np.any(bins[:, 1] < bins[:, 0])):
            raise ValueError(f'{name} must be nonempty positive finite [min,max] pairs')
    anchor = float(cmd.get('forward_anchor_probability', 0.))
    if not 0 <= anchor <= 1 or (anchor > 0 and 'forward_speed_bins' not in cmd):
        raise ValueError('forward_anchor_probability must be in [0,1], with forward_speed_bins when positive')
    headings = np.asarray(cmd['headings_deg'], dtype=float)
    if headings.ndim != 1 or not len(headings) or not np.isfinite(headings).all():
        raise ValueError('headings_deg must be a nonempty finite vector')
    if not 0 <= float(cmd['zero_probability']) <= 1:
        raise ValueError('zero_probability must be in [0,1]')
    steps = cmd['resample_steps']
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps <= 0:
        raise ValueError('resample_steps must be a positive integer')


def _validate_world_command(command):
    value = np.asarray(command, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all() or value[2] != 0:
        raise ValueError('Campaign world command must be finite (vx,vy,0)')


class _CampaignCommands:
    """World commands without adding actor features or replacing inherited gait."""

    def _local_world_command(self, data, world):
        forward = data.xmat[self._gait_pelvis_id, :2, 0]
        yaw = jnp.arctan2(forward[1], forward[0])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        return jnp.array([c * world[0] + s * world[1],
                          -s * world[0] + c * world[1], 0.])

    def set_world_command(self, state, command3):
        """Override the next decision's world target and refresh command age.

        Reject nonfinite/nonzero-yaw commands and invalid steep targets rather
        than silently substituting. JIT rejection surfaces as an XLA callback
        error; normal campaign reset/step does not use host callbacks.
        """
        value = jnp.asarray(command3, dtype=jnp.float32)
        if value.shape != (3,):
            raise ValueError('Campaign world command must be finite (vx,vy,0)')
        lane = state.info.get('terrain_id', 0)
        leaves = jax.tree.leaves((command3, lane))
        if not any(isinstance(x, jax.core.Tracer) for x in leaves):
            _validate_world_command(command3)
            if getattr(self, 'uphill_id', -1) >= 0 and int(lane) == self.uphill_id:
                vx, vy, _ = command3
                if vx <= 0 or abs(np.arctan2(vy, vx)) > self.uphill_angle + 1e-7:
                    raise ValueError('Steep command must point uphill inside the configured cone')
        else:
            invalid = ~jnp.isfinite(value).all() | (value[2] != 0)
            if getattr(self, 'uphill_id', -1) >= 0:
                outside = (value[0] <= 0) | (jnp.abs(jnp.arctan2(value[1], value[0])) > self.uphill_angle + 1e-7)
                invalid = invalid | ((lane == self.uphill_id) & outside)

            def reject(bad):
                def check(flag):
                    if bool(flag):
                        raise ValueError('Campaign world command must be finite, zero-yaw, and uphill within the steep cone')
                jax.debug.callback(check, bad)

            jax.lax.cond(invalid, reject, lambda bad: None, invalid)
        return self._apply_world_command(state, value)

    def _apply_world_command(self, state, command3):
        world = jnp.asarray(command3, dtype=jnp.float32)[:2]
        command = self._local_world_command(state.data, world)
        info = {**state.info, 'world_cmd': world, 'world_cmd_enabled': jnp.bool_(True),
                'command': command, 'command_age': jnp.int32(0)}
        return state.replace(info=info, obs={**state.obs, STATE: state.obs[STATE].at[9:12].set(command)})

    def reset(self, rng):
        base_key, yaw_key, cmd_key = jax.random.split(rng, 3)
        state = super().reset(base_key)
        return self._finish_reset(state, yaw_key, cmd_key)

    def _finish_reset(self, state, yaw_key, cmd_key):
        lo, hi = self._config.campaign_stage.reset_yaw_range_deg
        yaw = jnp.deg2rad(jax.random.uniform(yaw_key, (), minval=float(lo), maxval=float(hi)))
        qpos = state.data.qpos.at[3:7].set(jnp.array([jnp.cos(yaw / 2), 0., 0., jnp.sin(yaw / 2)]))
        posed = mjx.kinematics(self.mjx_model, state.data.replace(qpos=qpos))
        feet = posed.geom_xpos[self._feet_geom_id]
        points = feet[:, None, :] + jnp.einsum('fij,fpj->fpi',
                    posed.geom_xmat[self._feet_geom_id], self._gait_sole_points)
        clearance = jnp.min(points[..., 2] - self.ground_height(points[..., 0], points[..., 1]))
        data = mjx.forward(self.mjx_model, posed.replace(qpos=qpos.at[2].add(0.025 - clearance)))
        info = {**state.info, 'terrain_id': state.info.get('terrain_id', jnp.int32(0))}
        state = self._apply_world_command(state.replace(data=data, info=info), self.sample_campaign_command(cmd_key, info['terrain_id']))
        state = self._set_gait_cadence(state)
        contact = jnp.stack([data.sensordata[self.mj_model.sensor_adr[i]] > 0 for i in self._feet_floor_found_sensor])
        return state.replace(obs=self._get_obs(data, state.info, contact))

    def step(self, state, action):
        # The upstream counter also drives its >500 random command schedule.
        # Isolate that counter during physics, then restore the episode clock.
        old_step = state.info['step']
        state = state.replace(info={**state.info, 'step': jnp.int32(0)}, metrics=dict(state.metrics))
        state = super().step(state, action)
        age = state.info['command_age'] + 1
        stage = self._config.campaign_stage
        period = jnp.int32(stage.command.resample_steps)
        for name, spec in stage.get('category_commands', {}).items():
            period = jnp.where(state.info['terrain_id'] == self.categories.index(name), spec.resample_steps, period)
        due = age >= period
        rng, key = jax.random.split(state.info['rng'])
        candidate = self.sample_campaign_command(key, state.info['terrain_id'])[:2]
        if self.fixed_command is not None:
            due = jnp.bool_(False)
        world = jnp.where(due, candidate, state.info['world_cmd'])
        command = self._local_world_command(state.data, world)
        info = {**state.info, 'rng': rng, 'step': jnp.where(state.done.astype(bool), 0, old_step + 1),
                'command_age': jnp.where(due, 0, age), 'world_cmd': world, 'command': command}
        return state.replace(info=info, obs={**state.obs, STATE: state.obs[STATE].at[9:12].set(command)})

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        rewards = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        # The actor's yaw-only command encoding is not a full 3-D body rotation.
        # Track the actual world XY objective, including while the robot tilts.
        if 'world_cmd' in info:
            delta = self.get_global_linvel(data, 'pelvis')[:2] - info['world_cmd']
            tracking = jnp.exp(-jnp.sum(jnp.square(delta)) / self._config.reward_config.tracking_sigma)
            rewards['tracking_lin_vel'] = jnp.where(info['world_cmd_enabled'], tracking, rewards['tracking_lin_vel'])
        return rewards

    def sample_campaign_command(self, rng, terrain_id):
        """Sample after the episode lane is known; steep never uses zero/anchors."""
        command = self.sample_command(rng)
        if self.fixed_command is not None:
            return command
        stage = self._config.campaign_stage
        for name, spec in stage.get('category_commands', {}).items():
            command = jnp.where(terrain_id == self.categories.index(name), self._sample_spec(rng, spec), command)
        if getattr(self, 'uphill_id', -1) >= 0:
            speed_key, angle_key = jax.random.split(rng)
            speed = jax.random.uniform(speed_key, (), minval=0.25, maxval=0.7)
            angle = jax.random.uniform(angle_key, (), minval=-self.uphill_angle, maxval=self.uphill_angle)
            uphill = jnp.array([speed * jnp.cos(angle), speed * jnp.sin(angle), 0.])
            command = jnp.where(terrain_id == self.uphill_id, uphill, command)
        return command

    def sample_command(self, rng):
        if self.fixed_command is not None:
            return jnp.asarray(self.fixed_command, dtype=jnp.float32)
        return self._sample_spec(rng, self._config.campaign_stage.command)

    def _sample_spec(self, rng, cmd):
        zero_key, bin_key, speed_key, heading_key = jax.random.split(rng, 4)
        bins = jnp.asarray(cmd['speed_bins'], dtype=jnp.float32)
        bounds = bins[jax.random.randint(bin_key, (), 0, len(cmd['speed_bins']))]
        speed = jax.random.uniform(speed_key, (), minval=bounds[0], maxval=bounds[1])
        headings = jnp.deg2rad(jnp.asarray(cmd['headings_deg'], dtype=jnp.float32))
        angle = headings[jax.random.randint(heading_key, (), 0, len(cmd['headings_deg']))]
        world = jnp.array([speed * jnp.cos(angle), speed * jnp.sin(angle), 0.])
        anchor_probability = cmd.get('forward_anchor_probability', 0.)
        if anchor_probability > 0:
            mix_key, anchor_bin_key, anchor_speed_key = jax.random.split(jax.random.fold_in(rng, 711), 3)
            bins = jnp.asarray(cmd['forward_speed_bins'], dtype=jnp.float32)
            bounds = bins[jax.random.randint(anchor_bin_key, (), 0, len(bins))]
            anchor_speed = jax.random.uniform(anchor_speed_key, (), minval=bounds[0], maxval=bounds[1])
            anchor = jnp.array([anchor_speed, 0., 0.])
            world = jnp.where(jax.random.uniform(mix_key) < anchor_probability, anchor, world)
        # Zero is an outer atom, not part of the moving-command mixture.
        return jnp.where(jax.random.uniform(zero_key) < cmd['zero_probability'], jnp.zeros(3), world)


class G1CampaignM1(_CampaignCommands, G1M1):
    """Flat campaign environment, with the existing M1 observation contract."""


class G1CampaignTerrainM1(_CampaignCommands, G1TerrainM1):
    """Terrain atlas with per-episode weighted campaign category selection."""

    def reset(self, rng):
        return self.reset_on_lane(rng, self.eval_lane)

    def reset_on_lane(self, rng, category_id):
        base_key, yaw_key, cmd_key = jax.random.split(rng, 3)
        state = G1TerrainM1.reset_on_lane(self, base_key, category_id)
        return self._finish_reset(state, yaw_key, cmd_key)


def make_campaign_env(stage: dict, terrain_config: dict | None = None,
                      fixed_command: tuple | None = None,
                      eval_category: str | None = None) -> G1M1:
    """Build an opt-in humanlike flat/weighted-terrain campaign environment.

    Commands are fixed world XY with zero yaw. Probabilities in category_weights
    must sum to one. Category command specs optionally override base command
    fields (including resample_steps); steep sampling always uses its own
    0.25--0.7 m/s positive-uphill cone, without zero atoms or forward anchors.
    Fixed evaluation commands bypass training bins but not safety validation.
    The effective stage, including yaw defaults, is recorded with version=1.
    """
    stage = deepcopy(stage)
    if stage['terrain'] not in ('flat', 'mixed'):
        raise ValueError('terrain must be flat or mixed')
    categories = tuple(stage['categories'])
    if not categories or len(set(categories)) != len(categories) or set(categories) - SUPPORTED:
        raise ValueError('categories must be nonempty unique supported terrain names')
    if stage['terrain'] == 'flat' and categories != ('flat',):
        raise ValueError('flat terrain requires categories=[flat]')
    if eval_category is not None and eval_category not in categories:
        raise ValueError('eval_category must be in the stage categories')
    if not 0 <= float(stage['difficulty']) <= 1:
        raise ValueError('difficulty must be finite and in [0,1]')
    weights = np.asarray(stage['category_weights'], dtype=float)
    if (weights.shape != (len(categories),) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1., rtol=0., atol=1e-6)):
        raise ValueError('category_weights must be finite nonnegative probabilities summing to 1')
    difficulties = stage.get('category_difficulties', {})
    if (set(difficulties) - set(categories)
            or any(not 0 <= float(d) <= 1 for d in difficulties.values())):
        raise ValueError('category_difficulties must map stage categories to finite values in [0,1]')
    _validate_commands(stage)
    category_commands = stage.get('category_commands', {})
    if set(category_commands) - set(stage['categories']):
        raise ValueError('category_commands must use stage categories')
    for name, override in category_commands.items():
        category_commands[name] = {**stage['command'], **override}
        _validate_commands({'command': category_commands[name]})
    bounds = np.asarray(stage.setdefault('reset_yaw_range_deg', [-10., 10.]), dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        raise ValueError('reset_yaw_range_deg must be finite [min,max]')
    if fixed_command is not None:
        _validate_world_command(fixed_command)
    if stage['terrain'] == 'mixed':
        if terrain_config is None:
            from pathlib import Path
            import yaml
            terrain_config = yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs/terrain.yaml').read_text())
        config = deepcopy(terrain_config)
        config['terrain']['stages'] = list(stage['categories'])
        env = G1CampaignTerrainM1(config, stage['difficulty'], fixed_command=fixed_command,
                                 world_eval=True, eval_category=eval_category, reward_profile='humanlike',
                                 category_weights=stage['category_weights'],
                                 category_difficulties=stage.get('category_difficulties'))
    else:
        env = G1CampaignM1(fixed_command=fixed_command, reward_profile='humanlike')
        env.categories = categories
    with env._config.unlocked():
        env._config.campaign_stage = dict(deepcopy(stage), version=1)
    return env
