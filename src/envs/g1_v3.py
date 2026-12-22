"""G1 flat environment for the periodic_v3 baseline (stand / walk / run / hop).

Keeps the 103-dim actor observation and 29-dim action of G1M1. Differences from
the reference task, all recorded in the env config under ``periodic_v3``:

* E1: terminate when the pelvis is < ``min_pelvis_height`` above the floor or
  the pelvis/torso tilt exceeds ``max_tilt_deg`` (feet-only floor collisions
  previously let the pelvis sink below the floor with ``done = False``).
* E2: right hip-roll range mirrored to [-2.9671, 0.5236] (Menagerie PR196).
* E3: reset noise is a stage parameter in [0, 1]; 1 reproduces upstream.
* Commands, gait mode and the per-foot gait clock are owned by this class;
  obs[9:12] is the command and obs[99:103] = [cos phiL, cos phiR, sin phiL, sin phiR].
* v3.7: obs[103:106] = [lift left, lift right, single-leg hop] for the single-leg
  stand / hop modes (the actor would otherwise not know which foot to hold up).
* Temporal-context study (docs/TEMPORAL_STUDY.md): optional observation history
  obs[106:106 + 93 K] (``HistoryConfig``; source 'noise' is the uninformative
  capacity control), per-env foot friction with an optional mid-episode switch
  (``V3Stage.friction_range`` / ``friction_switch_prob``) and deterministic
  evaluation perturbations (``EvalPerturbation``: friction switch, push).
* Terrain study (docs/PLAN.md, phase 4): ``V3Stage.terrain`` replaces the flat floor
  by a heightfield of terrain tiles (src.envs.terrain_v3). The actor stays blind;
  the critic gets a height scan around the pelvis at the end of the privileged
  observation. ``HistoryConfig.scan`` also gives the actor that scan (oracle model),
  appended after the history inputs.
"""

from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import jax
from jax import numpy as jnp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math
import numpy as np
from mujoco_playground._src import mjx_env

from src.envs.g1_m1 import G1M1, STATE
from src.envs import periodic_v3_reward as v3
from src.envs import terrain_v3 as tv3


RIGHT_HIP_ROLL_RANGE = (-2.9671, 0.5236)
PRIVILEGED = 'privileged_state'
STATE_DIM = 106
PRIVILEGED_DIM = 224
# One history frame: gyro + gravity (obs[3:9]) and joint pos/vel + last action (obs[12:99]).
HISTORY_SOURCE = tuple(range(3, 9)) + tuple(range(12, 99))
FRAME_DIM = len(HISTORY_SOURCE)  # 93
HISTORY_SOURCES = ('real', 'noise')
MODE_NAMES = ('stand', 'walk', 'run', 'hop', 'stand1', 'hop1')
# Height-scan points in the pelvis heading frame (m): 7 along x, 5 along y.
SCAN_X = (-0.5, -0.25, 0., 0.25, 0.5, 0.75, 1.0)
SCAN_Y = (-0.4, -0.2, 0., 0.2, 0.4)
SCAN_DIM = len(SCAN_X) * len(SCAN_Y)  # 35
# fixed_mode values for evaluation; single-leg names give the SUPPORT foot.
FIXED_MODES = ('stand', 'walk', 'run', 'hop', 'stand_left', 'stand_right', 'hop_left', 'hop_right')


def _pair(value, name, low=-math.inf):
    value = tuple(float(x) for x in value)
    if len(value) != 2 or not all(math.isfinite(x) for x in value) or not low <= value[0] <= value[1]:
        raise ValueError(f'{name} must be a finite [min, max] pair with min >= {low}')
    return value


@dataclass(frozen=True)
class HistoryConfig:
    """Actor observation history. ``steps`` frames t-1..t-K are appended after obs[:106].

    ``source='noise'`` appends fresh N(0, 1) values of the same size instead: same
    network inputs and parameter count, no information (capacity control M2).
    ``scan=True`` appends the terrain height scan (SCAN_DIM values) after the history:
    the oracle model of the terrain study.
    """
    steps: int = 0
    source: str = 'real'
    scan: bool = False

    def __post_init__(self):
        if int(self.steps) != self.steps or not 0 <= self.steps <= 64:
            raise ValueError('history steps must be an integer in [0, 64]')
        if self.source not in HISTORY_SOURCES:
            raise ValueError(f'history source must be one of {HISTORY_SOURCES}')
        object.__setattr__(self, 'steps', int(self.steps))
        object.__setattr__(self, 'scan', bool(self.scan))

    @property
    def dim(self):
        return self.steps * FRAME_DIM + (SCAN_DIM if self.scan else 0)


@dataclass(frozen=True)
class EvalPerturbation:
    """Deterministic evaluation scenario (overrides the stage's friction sampling).

    Foot-floor friction is ``friction`` until ``switch_s`` and ``friction_after``
    afterwards (if given). ``push_vel`` (m/s, pelvis heading frame: x forward,
    y left) is added to the base velocity once, at ``push_s``.
    """
    friction: float = 1.0
    friction_after: float = None
    switch_s: float = 5.0
    push_s: float = None
    push_vel: tuple = (0., 0.)

    def __post_init__(self):
        object.__setattr__(self, 'push_vel', tuple(float(x) for x in self.push_vel))
        values = [self.friction, self.switch_s, *self.push_vel]
        values += [x for x in (self.friction_after, self.push_s) if x is not None]
        if len(self.push_vel) != 2 or not all(math.isfinite(x) for x in values):
            raise ValueError('EvalPerturbation values must be finite; push_vel has two entries')
        if self.friction <= 0 or (self.friction_after is not None and self.friction_after <= 0) \
                or self.switch_s < 0 or (self.push_s is not None and self.push_s < 0):
            raise ValueError('friction must be positive and times nonnegative')


@dataclass(frozen=True)
class V3Stage:
    """Sampler / curriculum parameters for one training stage."""
    id: str = 'S1'
    mode_probabilities: dict = field(default_factory=lambda: dict(stand=0.4, walk=0.6, run=0., hop=0.))
    walk_speed_bins: tuple = ((0.1, 0.3), (0.3, 0.6))
    walk_direction_probabilities: dict = field(default_factory=lambda: dict(forward=1., backward=0., lateral=0.))
    walk_backward_max: float = 0.6
    walk_lateral_max: float = 0.5
    walk_yaw_probability: float = 0.
    walk_yaw_max: float = 1.0
    run_vx: tuple = (1.8, 2.5)
    run_vy_max: float = 0.3
    run_yaw_max: float = 0.5
    hop_vx: tuple = (0., 0.8)
    hop1_vx: tuple = (0., 0.3)
    # Probability that a single-leg segment lifts the LEFT foot (supports on the right);
    # >0.5 gives the weaker right-support side more practice.
    single_lift_left_prob: float = 0.5
    segment_seconds: tuple = (4., 8.)
    linear_accel: float = 2.0
    yaw_accel: float = 4.0
    reset_noise: float = 0.
    lambda_style: float = 0.3
    lambda_reg: float = 0.2
    push: bool = False
    push_magnitude: tuple = (0.1, 1.0)
    min_pelvis_height: float = 0.40
    max_tilt_deg: float = 60.
    # Foot-floor friction per episode ~ U(friction_range); with friction_switch_prob it
    # switches once to a second draw at a uniform time in [1 s, 19 s].
    friction_range: tuple = (1.0, 1.0)
    friction_switch_prob: float = 0.
    # Per-stage overrides of reward GaitConfig fields (e.g. a looser tracking
    # sigma in S1 so a from-scratch policy gets gradient toward moving).
    gait_overrides: dict = field(default_factory=dict)
    # Pelvis-height target (m above the ground) for the pelvis_height reward. None keeps the
    # 'knees_bent' keyframe height (0.755 m, knees at 38 deg), which rewards a crouched gait;
    # 0.78 m corresponds to about 23 deg of knee flexion. Observations are unaffected.
    nominal_height: float | None = None
    # Terrain study: TerrainSpec fields (src.envs.terrain_v3); None keeps the flat floor.
    terrain: dict | None = None

    def __post_init__(self):
        # Stages written before v3.7 have no single-leg keys: default them to 0.
        object.__setattr__(self, 'mode_probabilities',
                           {**{n: 0. for n in MODE_NAMES}, **dict(self.mode_probabilities)})
        probs = self.mode_probabilities
        if set(probs) != set(MODE_NAMES) or any(not 0 <= float(p) for p in probs.values()) \
                or not math.isclose(sum(float(p) for p in probs.values()), 1., abs_tol=1e-6):
            raise ValueError(f'mode_probabilities needs keys {MODE_NAMES} with nonnegative sum 1')
        dirs = self.walk_direction_probabilities
        if set(dirs) != {'forward', 'backward', 'lateral'} or any(float(p) < 0 for p in dirs.values()) \
                or not math.isclose(sum(float(p) for p in dirs.values()), 1., abs_tol=1e-6):
            raise ValueError('walk_direction_probabilities needs forward/backward/lateral summing to 1')
        object.__setattr__(self, 'walk_speed_bins',
                           tuple(_pair(b, 'walk_speed_bins', 0.) for b in self.walk_speed_bins))
        bad = set(self.gait_overrides) - set(v3.GaitConfig.__dataclass_fields__)
        if bad:
            raise ValueError(f'Unknown gait_overrides keys: {sorted(bad)}')
        if not self.walk_speed_bins:
            raise ValueError('walk_speed_bins must be nonempty')
        for name, low in (('run_vx', 0.), ('hop_vx', 0.), ('hop1_vx', 0.), ('segment_seconds', 0.02),
                          ('push_magnitude', 0.), ('friction_range', 0.01)):
            object.__setattr__(self, name, _pair(getattr(self, name), name, low))
        scalars = ('walk_backward_max', 'walk_lateral_max', 'walk_yaw_max', 'run_vy_max', 'run_yaw_max',
                   'linear_accel', 'yaw_accel', 'lambda_style', 'lambda_reg', 'min_pelvis_height')
        if any(not math.isfinite(getattr(self, n)) or getattr(self, n) < 0 for n in scalars):
            raise ValueError(f'{scalars} must be finite and nonnegative')
        if not 0 <= self.single_lift_left_prob <= 1:
            raise ValueError('single_lift_left_prob must be in [0, 1]')
        if not 0 <= self.friction_switch_prob <= 1:
            raise ValueError('friction_switch_prob must be in [0, 1]')
        if self.terrain is not None:
            object.__setattr__(self, 'terrain', tv3.TerrainSpec.from_dict(self.terrain).to_dict())
        if self.nominal_height is not None:
            object.__setattr__(self, 'nominal_height', float(self.nominal_height))
            if not 0.5 <= self.nominal_height <= 0.85:
                raise ValueError('nominal_height must be in [0.5, 0.85] m')
        if not (0 <= self.reset_noise <= 1 and 0 <= self.walk_yaw_probability <= 1
                and 0 < self.max_tilt_deg < 90 and self.linear_accel > 0 and self.yaw_accel > 0):
            raise ValueError('reset_noise/yaw probability in [0,1], tilt in (0,90), positive ramps')

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data.pop('profile', None)
        data.pop('description', None)
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'Unknown V3 stage keys: {sorted(unknown)}')
        return cls(**data)

    def to_dict(self):
        out = asdict(self)
        out['walk_speed_bins'] = [list(b) for b in self.walk_speed_bins]
        for name in ('run_vx', 'hop_vx', 'hop1_vx', 'segment_seconds', 'push_magnitude', 'friction_range'):
            out[name] = list(out[name])
        return out


class G1PeriodicV3(G1M1):
    def __init__(self, stage=V3Stage(), fixed_command=None, fixed_mode=None, gait=v3.DEFAULT_GAIT,
                 history=HistoryConfig(), perturbation=None, terrain_eval=None):
        if not isinstance(stage, V3Stage):
            stage = V3Stage.from_dict(stage)
        if not isinstance(history, HistoryConfig):
            history = HistoryConfig(**dict(history))
        if perturbation is not None and not isinstance(perturbation, EvalPerturbation):
            perturbation = EvalPerturbation(**dict(perturbation))
        self.stage = stage
        self.history = history
        self.perturbation = perturbation
        # Terrain: the stage's arena, or for evaluation one large tile (type, difficulty).
        self.terrain = None if stage.terrain is None else tv3.TerrainSpec.from_dict(stage.terrain)
        if terrain_eval is not None:
            kind, difficulty = terrain_eval
            self.terrain = self.terrain or tv3.TerrainSpec(types={'flat': 1.})
            self.terrain_eval = (str(kind), float(difficulty))
        else:
            self.terrain_eval = None
        self.state_dim = STATE_DIM + history.dim
        self.privileged_dim = PRIVILEGED_DIM + history.dim + (SCAN_DIM if self.terrain else 0)
        if stage.gait_overrides:
            gait = replace(gait, **{k: float(v) for k, v in stage.gait_overrides.items()})
        self.gait = gait
        if fixed_mode is not None and fixed_mode not in FIXED_MODES:
            raise ValueError(f'fixed_mode must be one of {FIXED_MODES}')
        if fixed_command is not None:
            fixed_command = tuple(float(x) for x in fixed_command)
            if len(fixed_command) != 3 or not all(math.isfinite(x) for x in fixed_command):
                raise ValueError('fixed_command must be three finite values')
        self.fixed_mode = fixed_mode
        super().__init__(fixed_command=fixed_command, reward_profile='reference')
        if self.terrain is not None:
            self.arena = (tv3.training_arena(self.terrain) if self.terrain_eval is None
                          else tv3.eval_arena(self.terrain, *self.terrain_eval))
            self._build_terrain_model(self.arena)
        self.reward_profile = v3.REWARD_VERSION
        cfg = self._config
        cfg.reward_config.scales = config_dict.ConfigDict(dict(v3.SCALES))
        # An evaluation scenario fixes the perturbation (friction schedule, one scripted push),
        # so the stage's random training pushes are off; otherwise 'nominal' would be pushed too.
        cfg.push_config.enable = bool(stage.push) and self.perturbation is None
        cfg.push_config.magnitude_range = list(stage.push_magnitude)

        m = self._mj_model
        # E2: right hip-roll range (Menagerie PR196), then refresh derived limits.
        jid = m.joint('right_hip_roll_joint').id
        m.jnt_range[jid] = RIGHT_HIP_ROLL_RANGE
        self._lowers, self._uppers = m.jnt_range[1:].T
        c = (self._lowers + self._uppers) / 2
        r = self._uppers - self._lowers
        self._soft_lowers = c - 0.5 * r * cfg.soft_joint_pos_limit_factor
        self._soft_uppers = c + 0.5 * r * cfg.soft_joint_pos_limit_factor
        self._mjx_model = mjx.put_model(m, impl='jax')

        def qidx(name):
            return int(m.joint(name).qposadr[0]) - 7

        def pair(joint):
            return jnp.array([qidx(f'{s}_{joint}_joint') for s in ('left', 'right')])

        self._ix = dict(hip_pitch=pair('hip_pitch'), hip_roll=pair('hip_roll'), hip_yaw=pair('hip_yaw'),
                        knee=pair('knee'), shoulder_pitch=pair('shoulder_pitch'),
                        shoulder_roll=pair('shoulder_roll'), shoulder_yaw=pair('shoulder_yaw'),
                        elbow=pair('elbow'),
                        waist=jnp.array([qidx(f'waist_{j}_joint') for j in ('yaw', 'roll', 'pitch')]))
        self._pelvis_id = m.body('pelvis').id
        self._torso_id = m.body('torso_link').id
        limits = []
        for i in range(m.nu):
            j = m.actuator_trnid[i, 0]
            limits.append(m.jnt_actfrcrange[j, 1] if m.jnt_actfrclimited[j] else 100.)
        self._torque_limit = jnp.asarray(limits, jnp.float32)
        self._sole_points = jnp.asarray(m.geom_size[self._feet_geom_id, None, :]) * jnp.array(
            [(x, y, -1.) for x in (-1., 0., 1.) for y in (-1., 0., 1.)])
        self._body_weight = float(m.body_subtreemass[1] * 9.81)
        self._jnt_lo = jnp.asarray(m.jnt_range[1:, 0])
        self._jnt_hi = jnp.asarray(m.jnt_range[1:, 1])
        self._history_source = jnp.asarray(HISTORY_SOURCE)
        self._foot_pairs = jnp.asarray(self.foot_pair_ids)

        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.keyframe('knees_bent').id)
        mujoco.mj_forward(m, d)
        self.keyframe_height = float(d.xpos[self._pelvis_id][2])
        self.nominal_height = self.keyframe_height if stage.nominal_height is None else stage.nominal_height
        self.nominal_torso_pitch = float(np.arcsin(np.clip(-d.xmat[self._torso_id].reshape(3, 3)[2, 0], -1, 1)))

        probs = stage.mode_probabilities
        self._mode_logits = jnp.log(jnp.asarray([probs[n] for n in MODE_NAMES], jnp.float32) + 1e-12)
        dirs = stage.walk_direction_probabilities
        self._dir_logits = jnp.log(jnp.asarray([dirs['forward'], dirs['backward'], dirs['lateral']],
                                               jnp.float32) + 1e-12)
        self._walk_bins = jnp.asarray(stage.walk_speed_bins, jnp.float32)
        self._scan_points = jnp.asarray([(x, y) for x in SCAN_X for y in SCAN_Y], jnp.float32)
        with cfg.unlocked():
            cfg.periodic_v3 = self._v3_record()

    def _v3_record(self):
        gait, stage = self.gait, self.stage
        return dict(version=v3.REWARD_VERSION, revision=v3.REWARD_REVISION, stage=stage.to_dict(), gait=asdict(gait),
                               scales=dict(v3.SCALES), right_hip_roll_range=list(RIGHT_HIP_ROLL_RANGE),
                               nominal_height=self.nominal_height,
                               nominal_torso_pitch=self.nominal_torso_pitch,
                               body_weight_newton=self._body_weight,
                               history=asdict(self.history),
                               perturbation=None if self.perturbation is None else asdict(self.perturbation),
                               terrain=None if self.terrain is None else self.terrain.to_dict(),
                               terrain_eval=self.terrain_eval)

    # ------------------------------------------------------------------- terrain
    def _build_terrain_model(self, arena):
        """Replace the flat floor by the arena heightfield (same robot, sensors and pairs)."""
        h = arena.heights
        span_x, span_y = arena.span
        low = float(h.min())
        amplitude = max(float(h.max()) - low, 0.01)
        scene = ET.fromstring(Path(self.xml_path).read_text())
        ET.SubElement(scene.find('asset'), 'hfield', name='terrain', nrow=str(h.shape[0]), ncol=str(h.shape[1]),
                      size=f'{span_x / 2} {span_y / 2} {amplitude} 1')
        floor = scene.find(".//geom[@name='floor']")
        floor.attrib.pop('size', None)
        floor.attrib.update(type='hfield', hfield='terrain', pos=f'{span_x / 2} {span_y / 2} {low}')
        flat = self._mj_model
        model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'), assets=self._model_assets)
        model.opt.timestep = self.sim_dt
        model.jnt_range[:] = flat.jnt_range
        model.actuator_ctrlrange[:] = flat.actuator_ctrlrange
        model.vis.global_.offwidth, model.vis.global_.offheight = 3840, 2160
        model.hfield_data[:] = ((h - low) / amplitude).ravel()
        model.pair_friction[list(self.foot_pair_ids), :2] = 1.0
        assert model.geom_type[model.geom('floor').id] == mujoco.mjtGeom.mjGEOM_HFIELD
        self._mj_model = model
        self._mjx_model = mjx.put_model(model, impl='jax')
        self._post_init()
        self._terrain_h = jnp.asarray(h)
        self._tile_centers = jnp.asarray(arena.centers)
        names = arena.type_names
        probs = [self.terrain.types.get(n, 0.) for n in names] if self.terrain_eval is None else [1.]
        self._tile_type_logits = jnp.log(jnp.asarray(probs, jnp.float32) + 1e-12)
        top = len(arena.difficulties) - 1 if self.terrain.max_level is None or self.terrain_eval else \
            self.terrain.max_level
        self._tile_max_level = int(top)
        curriculum = self.terrain.curriculum and self.terrain_eval is None
        self._tile_init_level = min(self.terrain.init_max_level, top) if curriculum else top
        if curriculum:
            # Found by TimeoutAutoReset (src.envs.g1_m1) through the training wrappers.
            self.curriculum_reset = self._curriculum_reset

    def ground_height(self, x, y):
        """Terrain height under (x, y), interpolated on the heightfield triangles like MuJoCo."""
        if self.terrain is None:
            return super().ground_height(x, y)
        h = self._terrain_h
        ny, nx = h.shape
        cell = self.arena.cell
        ax = jnp.clip(x / cell, 0., nx - 1.)
        ay = jnp.clip(y / cell, 0., ny - 1.)
        ix = jnp.minimum(ax.astype(jnp.int32), nx - 2)
        iy = jnp.minimum(ay.astype(jnp.int32), ny - 2)
        u, v = ax - ix, ay - iy
        lo = h[iy, ix] + u * (h[iy, ix + 1] - h[iy, ix]) + v * (h[iy + 1, ix + 1] - h[iy, ix + 1])
        hi = h[iy, ix] + v * (h[iy + 1, ix] - h[iy, ix]) + u * (h[iy + 1, ix + 1] - h[iy + 1, ix])
        return jnp.where(u >= v, lo, hi)

    def _sample_tile(self, rng, tile=None):
        """(type index, level, spawn centre) of a new episode; flat env: zeros."""
        if self.terrain is None:
            return jnp.int32(0), jnp.int32(0), jnp.zeros(2)
        if tile is None:
            k1, k2 = jax.random.split(rng)
            kind = jax.random.categorical(k1, self._tile_type_logits).astype(jnp.int32)
            level = jax.random.randint(k2, (), 0, self._tile_init_level + 1).astype(jnp.int32)
        else:
            kind, level = (jnp.asarray(x, jnp.int32) for x in tile)
        return kind, level, self._tile_centers[kind, level]

    def _curriculum_reset(self, rng, state):
        """Reset after an episode on the same terrain type, one level up or down (legged_gym).

        Up: ended farther than half a tile from the tile centre. Down: covered less than half
        of the commanded distance. Beyond the top level: a random level.
        """
        info = state.info
        kind, level = info['v3_tile'][0], info['v3_tile'][1]
        dist = jnp.linalg.norm(state.data.qpos[:2] - info['v3_origin'])
        up = dist > self.terrain.tile / 2
        down = (dist < 0.5 * info['v3_cmd_dist']) & ~up
        level = level + up.astype(jnp.int32) - down.astype(jnp.int32)
        rng, k = jax.random.split(rng)
        level = jnp.where(level > self._tile_max_level,
                          jax.random.randint(k, (), 0, self._tile_max_level + 1), jnp.maximum(level, 0))
        return self._reset(rng, (kind, level))

    def _outside_arena(self, data):
        if self.terrain is None:
            return jnp.bool_(False)
        span_x, span_y = self.arena.span
        x, y = data.qpos[0], data.qpos[1]
        m = self.arena.margin
        return (x < m) | (x > span_x - m) | (y < m) | (y > span_y - m)

    def _height_scan(self, data):
        """Pelvis height above the ground at SCAN points (heading frame), minus the nominal height."""
        p = data.xpos[self._pelvis_id]
        fwd = data.xmat[self._pelvis_id, :2, 0]
        fwd = fwd / jnp.maximum(jnp.linalg.norm(fwd), 1e-6)
        left = jnp.array([-fwd[1], fwd[0]])
        xy = p[:2] + self._scan_points[:, :1] * fwd + self._scan_points[:, 1:] * left
        scan = p[2] - self.ground_height(xy[:, 0], xy[:, 1]) - self.nominal_height
        return jnp.clip(scan, -1., 1.)

    # ------------------------------------------------------------------ commands
    def sample_mode_command(self, rng):
        """Returns (mode int32, command (3,), segment steps int32, lift (2,))."""
        st = self.stage
        k = jax.random.split(rng, 13)
        name = jax.random.categorical(k[0], self._mode_logits)
        bin_id = jax.random.randint(k[1], (), 0, self._walk_bins.shape[0])
        lo, hi = self._walk_bins[bin_id]
        speed = jax.random.uniform(k[2], minval=lo, maxval=hi)
        direction = jax.random.categorical(k[3], self._dir_logits)
        side = jnp.where(jax.random.bernoulli(k[4]), 1., -1.)
        angle = jnp.where(direction == 0, 0., jnp.where(
            direction == 1, jnp.pi, side * jax.random.uniform(k[5], minval=jnp.pi / 4, maxval=jnp.pi / 2)))
        # v3.1: backward/lateral speeds are uniform up to their cap; clipping the
        # forward bins put ~50% of backward commands exactly at the cap.
        cap = jnp.where(direction == 1, st.walk_backward_max, st.walk_lateral_max)
        capped = jax.random.uniform(k[10], minval=0.1, maxval=cap)
        speed = jnp.where(direction == 0, speed, capped)
        yaw = jnp.where(jax.random.uniform(k[6]) < st.walk_yaw_probability,
                        jax.random.uniform(k[7], minval=-st.walk_yaw_max, maxval=st.walk_yaw_max), 0.)
        walk = jnp.array([speed * jnp.cos(angle), speed * jnp.sin(angle), yaw])
        u = jax.random.uniform(k[8], (3,), minval=-1., maxval=1.)
        run = jnp.array([st.run_vx[0] + (u[0] + 1) / 2 * (st.run_vx[1] - st.run_vx[0]),
                         u[1] * st.run_vy_max, u[2] * st.run_yaw_max])
        hop = jnp.array([st.hop_vx[0] + (u[0] + 1) / 2 * (st.hop_vx[1] - st.hop_vx[0]), 0., 0.])
        hop1 = jnp.array([jax.random.uniform(k[11], minval=st.hop1_vx[0], maxval=st.hop1_vx[1]), 0., 0.])
        command = jnp.select([name == 0, name == 1, name == 2, name == 3, name == 4],
                             [jnp.zeros(3), walk, run, hop, jnp.zeros(3)], hop1)
        mode = jnp.select([name == 0, name == 3, name == 4, name == 5],
                          [v3.MODE_STAND, v3.MODE_HOP, v3.MODE_STAND1, v3.MODE_HOP1], v3.MODE_LOCO)
        lift_left = jax.random.bernoulli(k[12], st.single_lift_left_prob)
        lift = jnp.where(name >= 4, jnp.where(lift_left, jnp.array([1., 0.]), jnp.array([0., 1.])), jnp.zeros(2))
        seconds = jax.random.uniform(k[9], minval=st.segment_seconds[0], maxval=st.segment_seconds[1])
        return (mode.astype(jnp.int32), command.astype(jnp.float32), jnp.int32(jnp.round(seconds / self.dt)),
                lift.astype(jnp.float32))

    def _initial_mode_command(self, rng):
        if self.fixed_command is None:
            return self.sample_mode_command(rng)
        command = jnp.asarray(self.fixed_command, jnp.float32)
        fm = self.fixed_mode or ''
        lift = jnp.zeros(2, jnp.float32)
        if fm == 'hop':
            mode = v3.MODE_HOP
        elif fm.startswith(('stand_', 'hop_')):
            mode = v3.MODE_STAND1 if fm.startswith('stand_') else v3.MODE_HOP1
            lift = jnp.array([0., 1.] if fm.endswith('left') else [1., 0.], jnp.float32)
        elif fm == 'stand' or (not fm and not any(self.fixed_command)):
            mode = v3.MODE_STAND
        else:
            mode = v3.MODE_LOCO
        return jnp.int32(mode), command, jnp.int32(2**30), lift

    # --------------------------------------------------------------------- reset
    def reset(self, rng):
        return self._reset(rng)

    def _reset(self, rng, tile=None):
        st = self.stage
        s = st.reset_noise
        qpos = self._init_q
        rng, k1, k2, k3, k4, k5, k6, k7 = jax.random.split(rng, 8)
        dxy = jax.random.uniform(k1, (2,), minval=-0.5, maxval=0.5)
        # fold_in keeps the flat env's random streams unchanged.
        tile_type, tile_level, center = self._sample_tile(jax.random.fold_in(k1, 7), tile)
        qpos = qpos.at[0:2].set(qpos[0:2] + dxy + center)
        yaw = jax.random.uniform(k2, (1,), minval=-3.14, maxval=3.14)
        quat = mjx_math.axis_angle_to_quat(jnp.array([0., 0., 1.]), yaw)
        qpos = qpos.at[3:7].set(mjx_math.quat_mul(qpos[3:7], quat))
        joints = qpos[7:] * jax.random.uniform(k3, (29,), minval=1 - 0.5 * s, maxval=1 + 0.5 * s)
        joints = joints + jax.random.uniform(k4, (29,), minval=-0.05, maxval=0.05)
        qpos = qpos.at[7:].set(jnp.clip(joints, self._jnt_lo, self._jnt_hi))
        vmax = 0.1 + 0.4 * s
        qvel = jnp.zeros(self.mjx_model.nv).at[0:6].set(jax.random.uniform(k5, (6,), minval=-vmax, maxval=vmax))

        def make(q):
            data = mjx_env.make_data(self.mj_model, qpos=q, qvel=qvel, ctrl=q[7:],
                                     impl=self.mjx_model.impl.value, naconmax=self._config.naconmax,
                                     njmax=self._config.njmax)
            return mjx.forward(self.mjx_model, data)

        data = make(qpos)
        # Put the lowest sole point on the floor so the robot starts supported.
        lowest = jnp.min(self._sole_heights(data))
        data = make(qpos.at[2].add(-lowest + 0.001))

        mode, command, timer, lift = self._initial_mode_command(k6)
        sched = v3.gait_schedule(command, mode, self.gait)
        left = jax.random.uniform(k7, minval=-jnp.pi, maxval=jnp.pi)
        phase = v3.wrap_angle(jnp.stack([left, left + sched['offset_target']]))
        rng, push_rng, fric_rng, hist_key = jax.random.split(rng, 4)
        push_interval = jax.random.uniform(push_rng, minval=self._config.push_config.interval_range[0],
                                           maxval=self._config.push_config.interval_range[1])
        friction, friction_next, switch_step = self._sample_friction(fric_rng)
        info = {
            'rng': rng, 'step': 0, 'command': command,
            'last_act': jnp.zeros(self.mjx_model.nu), 'last_last_act': jnp.zeros(self.mjx_model.nu),
            'motor_targets': jnp.zeros(self.mjx_model.nu), 'feet_air_time': jnp.zeros(2),
            'last_contact': jnp.zeros(2, dtype=bool), 'swing_peak': jnp.zeros(2),
            'phase_dt': jnp.zeros(2), 'phase': phase,
            'push': jnp.zeros(2), 'push_step': 0,
            'push_interval_steps': jnp.round(push_interval / self.dt).astype(jnp.int32),
            'v3_mode': mode, 'v3_command': command, 'v3_target': command, 'v3_timer': timer,
            'v3_key': jax.random.fold_in(k6, 1), 'v3_last_foot_vz': jnp.zeros(2),
            'v3_vel_filt': jnp.zeros(3), 'v3_lift': lift, 'v3_lift_air': jnp.float32(1e4),
            'v3_t': jnp.int32(0), 'v3_friction': friction, 'v3_friction_next': friction_next,
            'v3_switch_step': switch_step, 'v3_hist_key': hist_key,
            'v3_hist': jnp.zeros((self.history.steps, FRAME_DIM)),
            'v3_tile': jnp.stack([tile_type, tile_level]), 'v3_scan': self._height_scan(data),
            'v3_origin': center.astype(jnp.float32), 'v3_cmd_dist': jnp.float32(0.),
        }
        metrics = {f'reward/{k}': jnp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics['swing_peak'] = jnp.zeros(())
        metrics.update(self._v3_metrics(data, info, jnp.zeros(())))
        contact = self._foot_contact(data)
        base_obs = self._get_obs(data, info, contact)[STATE]
        # History starts as copies of the first frame (real) or fresh noise (control).
        info['v3_hist_key'], noise_key = jax.random.split(hist_key)
        info['v3_hist'] = self._initial_history(self._write_obs(base_obs, info), noise_key)
        state_obs = self._write_obs(base_obs, info)
        obs = {STATE: state_obs, PRIVILEGED: self._privileged(data, info, state_obs, contact)}
        reward, done = jnp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    # ------------------------------------------------------------------ features
    def _foot_contact(self, data):
        return jnp.array([data.sensordata[self._mj_model.sensor_adr[sid]] > 0
                          for sid in self._feet_floor_found_sensor])

    def _sole_heights(self, data):
        feet = data.geom_xpos[self._feet_geom_id]
        corners = feet[:, None, :] + jnp.einsum('fij,fpj->fpi', data.geom_xmat[self._feet_geom_id],
                                                self._sole_points)
        return jnp.min(corners[..., 2] - self.ground_height(corners[..., 0], corners[..., 1]), axis=1)

    def _pelvis_height(self, data):
        p = data.xpos[self._pelvis_id]
        return p[2] - self.ground_height(p[0], p[1])

    def _tilted(self, data):
        limit = math.cos(math.radians(self.stage.max_tilt_deg))
        return (data.xmat[self._pelvis_id, 2, 2] < limit) | (data.xmat[self._torso_id, 2, 2] < limit)

    def _get_termination(self, data):
        base = super()._get_termination(data)
        return (base | (self._pelvis_height(data) < self.stage.min_pelvis_height) | self._tilted(data)
                | self._outside_arena(data))

    def _privileged(self, data, info, state_obs, contact):
        """Critic-only features (asymmetric actor-critic); never fed to the actor."""
        sched = v3.gait_schedule(info['command'], info['v3_mode'], self.gait)
        force = jnp.stack([jnp.linalg.norm(mjx_env.get_sensor_data(self.mj_model, data, f'{s}_foot_force'))
                           for s in ('left', 'right')]) / self._body_weight
        priv = jnp.concatenate([
            state_obs,
            self.get_local_linvel(data, 'pelvis'), self.get_gyro(data, 'pelvis'),
            self.get_gravity(data, 'torso'), self.get_global_angvel(data, 'pelvis'),
            self.get_accelerometer(data, 'pelvis') / 10.,
            data.qpos[7:] - self._default_pose, data.qvel[6:],
            self._pelvis_height(data)[None], data.actuator_force / self._torque_limit,
            contact.astype(jnp.float32), force,
            data.sensordata[self._foot_linvel_sensor_adr].ravel(), info['feet_air_time'],
            jnp.stack([sched['duty'], sched['run_blend'], sched['hop'].astype(jnp.float32)]),
            *([info['v3_scan']] if self.terrain is not None else []),
        ])
        return jnp.where(jnp.isfinite(priv), priv, 0.)

    def _write_obs(self, obs, info):
        phase = info['phase']
        obs = obs[:103].at[9:12].set(info['command'])
        obs = obs.at[99:103].set(jnp.concatenate([jnp.cos(phase), jnp.sin(phase)]))
        hop1 = (info['v3_mode'] == v3.MODE_HOP1).astype(jnp.float32)
        scan = [info['v3_scan']] if self.history.scan else []
        return jnp.concatenate([obs, info['v3_lift'], hop1[None], info['v3_hist'].reshape(-1), *scan])

    # ------------------------------------------------------------ study features
    def history_frame(self, obs):
        """The 93 proprioceptive values of one actor observation kept in the history."""
        return obs[self._history_source]

    def _initial_history(self, obs, key):
        k = self.history.steps
        if self.history.source == 'noise':
            return jax.random.normal(key, (k, FRAME_DIM))
        return jnp.tile(self.history_frame(obs)[None], (k, 1))

    def _next_history(self, hist, prev_obs, key):
        """Slot 0 = frame t-1 (the observation the policy just acted on), then older."""
        if self.history.steps == 0:
            return hist
        if self.history.source == 'noise':
            return jax.random.normal(key, hist.shape)
        return jnp.concatenate([self.history_frame(prev_obs)[None], hist[:-1]], axis=0)

    def _sample_friction(self, rng):
        """(friction now, friction after the switch, switch step) for one episode."""
        p = self.perturbation
        if p is not None:
            after = p.friction if p.friction_after is None else p.friction_after
            switch = jnp.int32(round(p.switch_s / self.dt)) if p.friction_after is not None else jnp.int32(2**30)
            return jnp.float32(p.friction), jnp.float32(after), switch
        lo, hi = self.stage.friction_range
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        mu0 = jax.random.uniform(k1, minval=lo, maxval=hi)
        mu1 = jax.random.uniform(k2, minval=lo, maxval=hi)
        switch = jax.random.randint(k3, (), int(1. / self.dt), int(19. / self.dt))
        switch = jnp.where(jax.random.uniform(k4) < self.stage.friction_switch_prob, switch, 2**30)
        return mu0, mu1, switch.astype(jnp.int32)

    def _model_with_friction(self, friction):
        return self._mjx_model.replace(
            pair_friction=self._mjx_model.pair_friction.at[self._foot_pairs, :2].set(friction))

    def _eval_push(self, state):
        """Adds the evaluation push (pelvis heading frame) to the base velocity at push_s."""
        p = self.perturbation
        if p is None or p.push_s is None:
            return state
        fwd = state.data.xmat[self._pelvis_id, :2, 0]
        fwd = fwd / jnp.maximum(jnp.linalg.norm(fwd), 1e-6)
        left = jnp.array([-fwd[1], fwd[0]])
        kick = (fwd * p.push_vel[0] + left * p.push_vel[1]) * (state.info['v3_t'] == round(p.push_s / self.dt))
        return state.replace(data=state.data.replace(qvel=state.data.qvel.at[:2].add(kick)))

    def _lift_clean(self, info):
        """1 once the lifted foot has been off the floor for lift_clean_s (v3.12)."""
        need = self.gait.lift_clean_s / self.dt
        if need <= 0:
            return jnp.float32(1.)
        return (info['v3_lift_air'] >= need).astype(jnp.float32)

    def _track_velocity(self, data, info):
        """EMA of (vx, vy, yaw rate) used only for tracking rewards (v3.2)."""
        cur = jnp.concatenate([self.get_local_linvel(data, 'pelvis')[:2], self.get_gyro(data, 'pelvis')[2:3]])
        tau = self.gait.track_filter_tau
        alpha = 1. if tau <= 0 else min(1., self.dt / tau)
        return info['v3_vel_filt'] + alpha * (cur - info['v3_vel_filt'])

    def reward_inputs(self, data, action, info, done, first_contact, contact):
        q = data.qpos[7:]
        off = q - self._default_pose
        ix = self._ix
        pelvis_x = data.xmat[self._pelvis_id, :2, 0]
        pelvis_x = pelvis_x / jnp.maximum(jnp.linalg.norm(pelvis_x), 1e-6)
        lateral = jnp.array([-pelvis_x[1], pelvis_x[0]])
        torso = data.xmat[self._torso_id]
        pelvis = data.xmat[self._pelvis_id]
        feet_mat = data.geom_xmat[self._feet_geom_id]
        foot_x = feet_mat[:, :2, 0]
        foot_yaw_error = jnp.arctan2(pelvis_x[0] * foot_x[:, 1] - pelvis_x[1] * foot_x[:, 0],
                                     foot_x @ pelvis_x)
        feet = data.geom_xpos[self._feet_geom_id]
        foot_vel = data.sensordata[self._foot_linvel_sensor_adr]
        force = jnp.stack([jnp.linalg.norm(mjx_env.get_sensor_data(self.mj_model, data, f'{s}_foot_force'))
                           for s in ('left', 'right')])
        return dict(
            command=info['command'], mode=info['v3_mode'], phase=info['phase'],
            base_velocity=self.get_local_linvel(data, 'pelvis')[:2],
            base_vz=self.get_global_linvel(data, 'pelvis')[2],
            yaw_rate=self.get_gyro(data, 'pelvis')[2],
            track_velocity=self._track_velocity(data, info),
            torso_angvel_xy=self.get_global_angvel(data, 'torso')[:2],
            contact=contact, first_contact=first_contact, foot_force=force,
            foot_velocity_xy=foot_vel[:, :2], last_foot_vz=info['v3_last_foot_vz'],
            foot_clearance=self._sole_heights(data),
            foot_tilt=jnp.sum(jnp.square(feet_mat[:, :2, 2]), axis=-1),
            foot_yaw_error=foot_yaw_error,
            lateral_separation=jnp.dot(feet[0, :2] - feet[1, :2], lateral),
            torso_pitch=jnp.arcsin(jnp.clip(-torso[2, 0], -1., 1.)),
            torso_roll=jnp.arcsin(jnp.clip(torso[2, 1], -1., 1.)),
            pelvis_roll=jnp.arcsin(jnp.clip(pelvis[2, 1], -1., 1.)),
            pelvis_height=self._pelvis_height(data), nominal_height=self.nominal_height,
            nominal_torso_pitch=self.nominal_torso_pitch,
            hip_pitch=off[ix['hip_pitch']], hip_roll=off[ix['hip_roll']], hip_yaw=off[ix['hip_yaw']],
            knee=q[ix['knee']], shoulder_pitch=off[ix['shoulder_pitch']],
            shoulder_roll=off[ix['shoulder_roll']], shoulder_yaw=off[ix['shoulder_yaw']],
            elbow=q[ix['elbow']], waist=off[ix['waist']], pose_offset=off, pose_weights=self._weights,
            joint_velocity=data.qvel[6:], joint_acc=data.qacc[6:], torque=data.actuator_force,
            torque_limit=self._torque_limit, action=action, last_action=info['last_act'],
            last_last_action=info['last_last_act'],
            limit_violation=self._cost_joint_pos_limits(q),
            collision=self._cost_collision(data).astype(jnp.float32), done=done,
            body_weight=self._body_weight, lambda_style=self.stage.lambda_style,
            lambda_reg=self.stage.lambda_reg, config=self.gait, lift=info['v3_lift'],
            lift_clean=self._lift_clean(info))

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        del metrics
        return v3.periodic_v3_terms(**self.reward_inputs(data, action, info, done, first_contact, contact))

    def _v3_metrics(self, data, info, done):
        sched = v3.gait_schedule(info['command'], info['v3_mode'], self.gait)
        error = jnp.linalg.norm(self.get_local_linvel(data, 'pelvis')[:2] - info['command'][:2])
        done = jnp.asarray(done, bool)
        return {'v3/stand': sched['stand'].astype(jnp.float32),
                'v3/single': sched['single'].astype(jnp.float32),
                'v3/hop': sched['hop'].astype(jnp.float32),
                'v3/run_blend': sched['run_blend'],
                'v3/command_speed': jnp.linalg.norm(info['command'][:2]),
                'v3/tracking_error': error,
                'v3/term_low_pelvis': (done & (self._pelvis_height(data) < self.stage.min_pelvis_height)
                                       ).astype(jnp.float32),
                'v3/term_tilt': (done & self._tilted(data)).astype(jnp.float32),
                'v3/terrain_level': info['v3_tile'][1].astype(jnp.float32),
                'v3/friction': jnp.where(info['v3_t'] >= info['v3_switch_step'], info['v3_friction_next'],
                                         info['v3_friction']).astype(jnp.float32)}

    # ---------------------------------------------------------------------- step
    def step(self, state, action):
        info = dict(state.info)
        prev_command, prev_mode, prev_phase = info['v3_command'], info['v3_mode'], info['phase']
        prev_info = dict(info)
        info['phase_dt'] = jnp.zeros(2)  # this class advances the clock itself
        state = self._eval_push(state.replace(info=info))
        friction = jnp.where(info['v3_t'] >= info['v3_switch_step'], info['v3_friction_next'],
                             info['v3_friction'])
        # Upstream step simulates with self.mjx_model: swap in this env's friction while tracing.
        base_model = self._mjx_model
        self._mjx_model = self._model_with_friction(friction)
        try:
            nxt = super().step(state, action)
        finally:
            self._mjx_model = base_model
        info = dict(nxt.info)
        hist_key, noise_key = jax.random.split(prev_info['v3_hist_key'])
        info.update(v3_t=prev_info['v3_t'] + 1, v3_hist_key=hist_key,
                    v3_hist=self._next_history(prev_info['v3_hist'], state.obs[STATE], noise_key))

        timer = info['v3_timer'] - 1
        key, sample_key = jax.random.split(info['v3_key'])
        mode_s, target_s, timer_s, lift_s = self.sample_mode_command(sample_key)
        resample = (timer <= 0) & (self.fixed_command is None)
        mode = jnp.where(resample, mode_s, prev_mode)
        target = jnp.where(resample, target_s, info['v3_target'])
        timer = jnp.where(resample, timer_s, timer)
        lift = jnp.where(resample, lift_s, info['v3_lift'])
        max_step = jnp.array([self.stage.linear_accel, self.stage.linear_accel, self.stage.yaw_accel]) * self.dt
        command = prev_command + jnp.clip(target - prev_command, -max_step, max_step)

        sched = v3.gait_schedule(prev_command, prev_mode, self.gait)
        new_sched = v3.gait_schedule(command, mode, self.gait)
        phase = v3.advance_phase(prev_phase, sched['frequency_hz'], new_sched['offset_target'], self.dt,
                                 self.gait)
        info.update(command=command, v3_command=command, v3_target=target, v3_mode=mode,
                    v3_timer=timer, v3_key=key, phase=phase, v3_lift=lift,
                    v3_lift_air=jnp.where(jnp.any((prev_info['v3_lift'] > 0) & self._foot_contact(nxt.data)),
                                          0., prev_info['v3_lift_air'] + 1.),
                    v3_last_foot_vz=nxt.data.sensordata[self._foot_linvel_sensor_adr][:, 2],
                    v3_vel_filt=self._track_velocity(nxt.data, prev_info),
                    v3_scan=self._height_scan(nxt.data),
                    v3_cmd_dist=prev_info['v3_cmd_dist'] + jnp.linalg.norm(prev_command[:2]) * self.dt)
        # Metrics describe the step just simulated: its command, mode and friction.
        metrics = {**nxt.metrics, **self._v3_metrics(nxt.data, {**info, 'command': prev_command,
                                                                 'v3_mode': prev_mode, 'v3_t': prev_info['v3_t']},
                                                     nxt.done)}
        obs = self._write_obs(nxt.obs[STATE], info)
        obs = jnp.where(jnp.isfinite(obs).all(), obs, 0.)
        priv = self._privileged(nxt.data, info, obs, self._foot_contact(nxt.data))
        return nxt.replace(obs={STATE: obs, PRIVILEGED: priv}, info=info, metrics=metrics)


# Evaluation scenarios of the temporal-context study (docs/TEMPORAL_STUDY.md).
# Training friction is U(0.3, 1.2) (configs/stages/periodic_v3_T_robust.json), so 0.25 is held out.
EVAL_SCENARIOS = {
    'nominal': EvalPerturbation(friction=1.0),
    'low_friction': EvalPerturbation(friction=0.25),
    'friction_switch': EvalPerturbation(friction=1.0, friction_after=0.3, switch_s=5.0),
    'push': EvalPerturbation(friction=1.0, push_s=5.0, push_vel=(0., 1.0)),
}
