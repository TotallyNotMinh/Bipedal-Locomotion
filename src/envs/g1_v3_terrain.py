"""periodic_v3 G1 on the repository's existing mixed terrain (fine-tuning / evaluation).

The terrain is NOT rebuilt here: ``G1TerrainM1`` builds it exactly as before from
``configs/terrain.yaml`` (its own fixed seed, one lane per category, one compiled
heightfield) and this class only borrows that MuJoCo model. On top of it we keep
everything of ``G1PeriodicV3``: the 106-dim actor observation, commands / modes,
gait clock and reward. Only three things are terrain-specific:

* ground height (sole clearance, pelvis height) comes from the terrain heightfield;
* spawns are placed on a sampled terrain lane (``info['terrain_id']``);
* episodes also end when the robot leaves its lane or a shin / torso hits the
  ground (the terrain env's own termination).

Spawns: training uses a random x along the lane and a random heading; on the steep
slopes / obstacles lane the robot starts low and faces uphill (within ±45°). For
evaluation (``eval_category``) the robot starts at ``eval_spawn_x`` facing +x (uphill
on the steep lane), so a 20 s command stays inside the 80 m lane.
"""

import jax
from jax import numpy as jnp
from mujoco import mjx

from src.envs.g1_m1_terrain import G1TerrainM1
from src.envs.g1_v3 import G1PeriodicV3, V3Stage
from src.envs import periodic_v3_reward as v3


class G1PeriodicV3Terrain(G1PeriodicV3):
    def __init__(self, stage, terrain_config, difficulty, fixed_command=None, fixed_mode=None,
                 eval_category=None, eval_spawn_x=20.0, gait=v3.DEFAULT_GAIT, history=0,
                 shin_termination=True):
        # Existing terrain, unchanged: same config, same seed, same lanes.
        self.terrain = G1TerrainM1(terrain_config, difficulty, shin_termination=shin_termination)
        self.categories = self.terrain.categories
        self.difficulty = float(difficulty)
        self.eval_lane = None if eval_category is None else self.categories.index(eval_category)
        self.eval_spawn_x = float(eval_spawn_x)
        if not isinstance(stage, V3Stage):
            stage = V3Stage.from_dict(stage)
        super().__init__(stage, fixed_command=fixed_command, fixed_mode=fixed_mode, gait=gait, history=history)
        # Swap in the terrain model (heightfield floor + shin/torso strike sensors) and
        # redo the model-derived setup, exactly as G1TerrainM1 does for M1.
        self._model_assets = self.terrain._model_assets
        self._mj_model = self.terrain.mj_model
        self._mjx_model = mjx.put_model(self._mj_model, impl='jax')
        self._post_init()
        self._setup_model()
        with self._config.unlocked():
            self._config.periodic_v3 = {**self._v3_record(), 'terrain': {
                'categories': list(self.categories), 'difficulty': self.difficulty,
                'seed': int(terrain_config['terrain'].get('seed', 42)),
                'eval_category': eval_category,
                'shin_termination': bool(shin_termination)}}

    def ground_height(self, x, y):
        return self.terrain.ground_height(x, y)

    def _get_termination(self, data):
        # v3 (low pelvis, tilt) | terrain env (base falls, left lane, shin/torso strike).
        return super()._get_termination(data) | self.terrain._get_termination(data)

    def _spawn_pose(self, key, dxy, yaw):
        t = self.terrain
        k_lane, k_x, k_yaw = jax.random.split(jax.random.fold_in(key, 11), 3)
        if self.eval_lane is None:
            lane = t._sample_lane(k_lane)
        else:
            lane = jnp.int32(self.eval_lane)
        uphill = lane == t.uphill_id
        if self.eval_lane is None:
            x = jnp.where(uphill, jax.random.uniform(k_x, minval=t.uphill_spawn_x, maxval=30.),
                          jax.random.uniform(k_x, minval=15., maxval=t.span_x - 15.))
            steep_yaw = jax.random.uniform(k_yaw, (1,), minval=-t.uphill_angle, maxval=t.uphill_angle)
            yaw = jnp.where(uphill, steep_yaw, yaw)
        else:
            x = jnp.float32(self.eval_spawn_x)
            yaw = 0.1 * yaw / 3.14  # face +x (uphill on the steep lane), ±0.1 rad
        y = jnp.asarray(t.spawn_y, jnp.float32)[lane]
        offset = jnp.stack([x + dxy[0], y + dxy[1]])
        return offset, yaw, {'terrain_id': lane}
