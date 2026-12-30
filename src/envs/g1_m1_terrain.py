"""One command-conditioned M1 policy on all terrain stages in terrain.yaml."""

import xml.etree.ElementTree as ET
import math
from pathlib import Path

import jax
from jax import numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from src.envs.g1_m1 import G1M1, STATE
from src.envs.terrain import TerrainGenerator

SUPPORTED = {'flat', 'gentle_slopes', 'rolling_hills', 'rough_terrain', 'steep_slopes_obstacles'}


class G1TerrainM1(G1M1):
    """Use one compiled heightfield with separate lanes, one lane per episode."""

    def __init__(self, config, difficulty, fixed_command=None, world_eval=False, eval_category=None,
                 reward_profile='reference', category_weights=None, category_difficulties=None,
                 shin_termination=True):
        self.categories = tuple(config['terrain']['stages'])
        self.category_weights = None
        if category_weights is not None:
            weights = np.asarray(category_weights, dtype=float)
            if (weights.shape != (len(self.categories),) or not np.isfinite(weights).all()
                    or np.any(weights < 0) or not np.isclose(weights.sum(), 1., rtol=0., atol=1e-6)):
                raise ValueError('category_weights must be finite nonnegative probabilities summing to 1')
            self.category_weights = tuple(float(x) for x in weights)
        self.category_difficulties = dict(category_difficulties or {})
        if (set(self.category_difficulties) - set(self.categories)
                or any(not np.isfinite(d) or not 0 <= d <= 1 for d in self.category_difficulties.values())):
            raise ValueError('category_difficulties must map configured categories to finite values in [0,1]')
        super().__init__(fixed_command=fixed_command, reward_profile=reward_profile)
        generator = TerrainGenerator(config)
        if (not self.categories or len(set(self.categories)) != len(self.categories)
                or set(self.categories) - (SUPPORTED & generator.categories_cfg.keys())):
            raise ValueError('terrain.stages must contain unique configured categories')
        self.world_eval = world_eval
        self.uphill_id = self.categories.index('steep_slopes_obstacles') if 'steep_slopes_obstacles' in self.categories else -1
        angle = float(generator.categories_cfg.get('steep_slopes_obstacles', {}).get('max_heading_deviation_deg', 45.))
        if not 0. <= angle < 90.:
            raise ValueError('max_heading_deviation_deg must be in [0,90)')
        self.uphill_angle = math.radians(angle)
        self.fixed_uphill_valid = fixed_command is None or (fixed_command[0] > 0 and fixed_command[2] == 0
            and abs(math.atan2(fixed_command[1], fixed_command[0])) <= self.uphill_angle + 1e-7)
        if self.uphill_id >= 0 and eval_category in (None, 'steep_slopes_obstacles') and not self.fixed_uphill_valid:
            raise ValueError(f'Steep obstacle command must point uphill within ±{angle:g}° and have zero yaw')
        self.eval_lane = None if eval_category is None else self.categories.index(eval_category)
        cell = generator.horizontal_scale
        # Keep the center 48 m of each map and the full X extent. Episode
        # boundaries sit inside the lanes, not on their abrupt seams.
        strips = []
        for name in self.categories:
            height = generator.generate(name, difficulty=self.category_difficulties.get(name, difficulty)).heights
            width = min(height.shape[1], round(48 / cell) + 1)
            start = (height.shape[1] - width) // 2
            strips.append(height[:, start:start + width])
        nx, width = strips[0].shape
        if min(nx, width) < 4:
            raise ValueError('Terrain maps must have at least four cells per axis')
        atlas = np.concatenate(strips, axis=1).T.copy()
        self.cell = cell
        self.lane_spacing = width * cell
        self.half_lane = (width - 1) * cell / 2
        self.spawn_y = (np.arange(len(strips)) * width + (width - 1) / 2) * cell
        zone = config['terrain'].get('spawn_zone', {})
        uphill_spawn = (float(zone.get('x_min', 5.0)) + float(zone.get('x_max', 12.0))) / 2
        self.span_x = (nx - 1) * cell
        self.spawn_x = self.span_x / 2
        self.uphill_spawn_x = float(np.clip(uphill_spawn, 1., self.span_x - 1.))
        minimum = float(atlas.min())
        amplitude = max(float(atlas.max()) - minimum, 0.01)
        scene = ET.fromstring(Path(self.xml_path).read_text())
        asset = scene.find('asset')
        ET.SubElement(asset, 'hfield', name='repo_terrain', nrow=str(atlas.shape[0]), ncol=str(nx),
                      size=f'{self.span_x / 2} {(atlas.shape[0] - 1) * cell / 2} {amplitude} 1')
        floor = scene.find(".//geom[@name='floor']")
        floor.attrib.pop('size', None)
        floor.attrib.update(type='hfield', hfield='repo_terrain', pos=f'{self.span_x / 2} {(atlas.shape[0] - 1) * cell / 2} {minimum}')
        assets = dict(self._model_assets)
        robot_file = scene.find('include').get('file')
        robot = ET.fromstring(assets[robot_file])
        sensors = ET.SubElement(scene, 'sensor')
        nonfeet = {
            'terrain_left_shin': ('left_knee_link', '0.02 0 -0.03 0.02 0 -0.18', '0.035'),
            'terrain_right_shin': ('right_knee_link', '0.02 0 -0.03 0.02 0 -0.18', '0.035'),
            'terrain_torso': ('torso_link', '0 0 0.08 0 0 0.22', '0.09'),
        }
        for name, (body, endpoints, radius) in nonfeet.items():
            ET.SubElement(robot.find(f".//body[@name='{body}']"), 'geom', name=name, type='capsule',
                          fromto=endpoints, size=radius, mass='0', contype='0', conaffinity='0', rgba='0 0 0 0')
            ET.SubElement(robot.find('contact'), 'pair', name=name + '_floor', geom1=name, geom2='floor', condim='1')
            ET.SubElement(sensors, 'contact', name=name + '_strike', geom1=name, geom2='floor',
                          num='1', reduce='mindist', data='found')
        assets[robot_file] = ET.tostring(robot)
        self._model_assets = assets
        model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'), assets=assets)
        model.opt.timestep = self.sim_dt
        if self._config.restricted_joint_range:
            model.jnt_range[:] = self.mj_model.jnt_range
            model.actuator_ctrlrange[:] = self.mj_model.actuator_ctrlrange
        model.hfield_data[:] = ((atlas - minimum) / amplitude).ravel()
        model.pair_friction[list(self.foot_pair_ids), :2] = 1.0
        self._mj_model = model
        self._mjx_model = mjx.put_model(model, impl='jax')
        self._post_init()
        self._shin_termination = bool(shin_termination)
        self._strike_sensors = tuple(int(model.sensor_adr[model.sensor(name + '_strike').id]) for name in nonfeet)
        self._active_strike_sensors = (self._strike_sensors if self._shin_termination
                                       else (int(model.sensor_adr[model.sensor('terrain_torso_strike').id]),))
        self._sole_geoms = np.array([model.geom('left_foot').id, model.geom('right_foot').id])
        self._sole_points = model.geom_size[self._sole_geoms, None, :] * np.array([
            (x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 1)])
        floor_id = model.geom('floor').id
        self._pelvis_id = model.body('pelvis').id
        self._ground_min = minimum
        self._ground_scale = amplitude
        self._ground_shape = atlas.shape
        assert model.geom_type[floor_id] == mujoco.mjtGeom.mjGEOM_HFIELD

    def ground_height(self, x, y):
        ny, nx = self._ground_shape
        ax = jnp.clip(x / self.cell, 0., nx - 1.)
        ay = jnp.clip(y / self.cell, 0., ny - 1.)
        ix = jnp.minimum(ax.astype(jnp.int32), nx - 2)
        iy = jnp.minimum(ay.astype(jnp.int32), ny - 2)
        u, v = ax - ix, ay - iy
        h = self.mjx_model.hfield_data.reshape(ny, nx)
        lo = h[iy, ix] + u * (h[iy, ix + 1] - h[iy, ix]) + v * (h[iy + 1, ix + 1] - h[iy, ix + 1])
        hi = h[iy, ix] + v * (h[iy + 1, ix] - h[iy, ix]) + u * (h[iy + 1, ix + 1] - h[iy + 1, ix])
        return self._ground_min + self._ground_scale * jnp.where(u >= v, lo, hi)

    def _local_uphill(self, data, command):
        forward = data.xmat[self._pelvis_id, :2, 0]
        yaw = jnp.arctan2(forward[1], forward[0])
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        vx, vy = command
        return jnp.array([c * vx + s * vy, -s * vx + c * vy, 0.])

    def reset(self, rng):
        return self.reset_on_lane(rng, self.eval_lane)

    def sole_clearance(self, data):
        points = data.geom_xpos[self._sole_geoms, None, :] + jnp.einsum(
            'fij,fpj->fpi', data.geom_xmat[self._sole_geoms], self._sole_points)
        return jnp.min(points[..., 2] - self.ground_height(points[..., 0], points[..., 1]))

    def _sample_lane(self, rng):
        if self.category_weights is None:
            return jax.random.randint(rng, (), 0, len(self.categories))
        return jax.random.choice(rng, len(self.categories), p=jnp.asarray(self.category_weights, dtype=jnp.float32))

    def reset_on_lane(self, rng, category_id):
        base_key, lane_key, cmd_key = jax.random.split(rng, 3)
        state = super().reset(base_key)
        lane = (self._sample_lane(lane_key) if category_id is None
                else jnp.int32(category_id))
        uphill = lane == self.uphill_id
        center = jnp.asarray(self.spawn_y, dtype=jnp.float32)[lane]
        qpos = state.data.qpos
        x = qpos[0] + jnp.where(uphill, self.uphill_spawn_x, self.spawn_x)
        y = qpos[1] + center
        qpos = qpos.at[:2].set(jnp.array([x, y]))
        qpos = qpos.at[3:7].set(jnp.where(uphill, jnp.array([1., 0., 0., 0.]), qpos[3:7]))
        posed = mjx.kinematics(self.mjx_model, state.data.replace(qpos=qpos))
        qpos = posed.qpos.at[2].add(0.025 - self.sole_clearance(posed))
        data = mjx.forward(self.mjx_model, state.data.replace(qpos=qpos))
        # For steep obstacles, target stays in the world uphill cone even if the robot turns.
        draws = jax.random.uniform(cmd_key, (2,))
        speed = 0.25 + 0.45 * draws[0]
        angle = (2 * draws[1] - 1) * self.uphill_angle
        world = speed * jnp.array([jnp.cos(angle), jnp.sin(angle)])
        if self.fixed_command is not None:
            world = jnp.where(uphill & (not self.fixed_uphill_valid), world,
                              jnp.asarray(self.fixed_command[:2], dtype=jnp.float32))
        use_world = uphill | self.world_eval
        info = {**state.info, 'terrain_id': lane, 'world_cmd': world, 'world_cmd_enabled': use_world,
                'command': jnp.where(use_world, self._local_uphill(data, world), state.info['command'])}
        contact = jnp.stack([data.sensordata[self.mj_model.sensor_adr[i]] > 0 for i in self._feet_floor_found_sensor])
        return state.replace(data=data, info=info, obs=self._get_obs(data, info, contact))

    def _get_termination(self, data):
        x, y = data.qpos[:2]
        lane_offset = jnp.abs(y - jnp.round((y - self.half_lane) / self.lane_spacing)
                              * self.lane_spacing - self.half_lane)
        outside = ((x < 0.7) | (x > self.span_x - 0.7) | (y < 0.7)
                   | (y > self.spawn_y[-1] + self.half_lane - 0.7)
                   | (lane_offset > self.half_lane - 0.7))
        strike = jnp.any(data.sensordata[jnp.asarray(self._active_strike_sensors)] > 0)
        return super()._get_termination(data) | outside | strike

    def step(self, state, action):
        state = super().step(state, action)
        info = state.info
        command = jnp.where(info['world_cmd_enabled'], self._local_uphill(state.data, info['world_cmd']), info['command'])
        command = jnp.nan_to_num(command)
        return state.replace(info={**info, 'command': command},
                             obs={STATE: state.obs[STATE].at[9:12].set(command)})

    def _reward_feet_phase(self, data, phase, foot_height, command):
        feet = data.site_xpos[self._feet_site_id]
        ground = self.ground_height(feet[:, 0], feet[:, 1])
        relative = data.site_xpos.at[self._feet_site_id, 2].add(-ground)
        return super()._reward_feet_phase(data.replace(site_xpos=relative), phase, foot_height, command)

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        reward = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        delta = self.get_global_linvel(data, 'pelvis')[:2] - info['world_cmd']
        tracking = jnp.exp(-jnp.sum(jnp.square(delta)) / self._config.reward_config.tracking_sigma)
        reward['tracking_lin_vel'] = jnp.where(info['world_cmd_enabled'], tracking, reward['tracking_lin_vel'])
        return reward
