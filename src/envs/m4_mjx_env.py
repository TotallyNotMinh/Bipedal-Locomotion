"""MJX Environment for Unitree G1 Humanoid Locomotion (M4 Data Contract).

This module implements a vectorized JAX/MJX environment reproducing the verified
M4 CPU MuJoCo environment:
    - Same Unitree G1 29-DOF model with 23 controlled actuators (wrists held at 0.0)
    - Same bent-knee nominal pose: hip_pitch: -0.10, knee: +0.30, ankle_pitch: -0.20
    - Same action scale: 0.25 rad
    - Same 58-dimensional observation construction:
        [omega_local (3), proj_gravity (3), cmd (3), v_local (3), joint_pos_err (23), qdot (23)]
    - Same 50 Hz control rate (10 substeps @ dt=0.002s)
    - Same Formulation 1 (F1) continuous upright gated reward + Exp D shaping
    - Same fall height (<0.45m) and excessive tilt (<0.50) terminations
    - Same History Convention B buffer: (current_obs, (obs_history, act_history))
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple, Union
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
import mujoco
from mujoco import mjx

# Default scene XML discovery for MJX G1
def _find_g1_xml(filename: str) -> Path:
    """Finds G1 XML file from local workspace assets or mujoco_playground package."""
    # 1. Project root assets/unitree_g1
    ws_path = Path(__file__).resolve().parent.parent.parent / "assets" / "unitree_g1" / filename
    if ws_path.exists():
        return ws_path

    # 2. CWD assets/unitree_g1 (e.g. /kaggle/working/assets/unitree_g1)
    cwd_path = Path.cwd() / "assets" / "unitree_g1" / filename
    if cwd_path.exists():
        return cwd_path

    # 3. mujoco_menagerie clone in CWD or /kaggle/working
    for candidate in [
        Path.cwd() / "mujoco_menagerie" / "unitree_g1" / filename,
        Path("/kaggle/working/mujoco_menagerie/unitree_g1") / filename,
    ]:
        if candidate.exists():
            return candidate

    # 4. mujoco_playground package
    try:
        import mujoco_playground
        pkg_path = Path(mujoco_playground.__file__).parent / "external_deps" / "mujoco_menagerie" / "unitree_g1" / filename
        if pkg_path.exists():
            return pkg_path
    except (ImportError, AttributeError):
        pass

    # 5. Local development fallback
    fallback = (
        Path(__file__).resolve().parent.parent.parent
        / ".venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_g1"
        / filename
    )
    if fallback.exists():
        return fallback

    return ws_path

DEFAULT_MJX_SCENE_XML = _find_g1_xml("scene_mjx.xml")

# ---------------------------------------------------------------------------
# Constant Actuator Indices Matching CPU MuJoCo Adapter
# ---------------------------------------------------------------------------

CONTROLLED_ACTUATOR_INDICES: Tuple[int, ...] = (
    0, 1, 2, 3, 4, 5,       # Left Leg (6)
    6, 7, 8, 9, 10, 11,     # Right Leg (6)
    12, 13, 14,             # Waist (3)
    15, 16, 17, 18,         # Left Arm non-wrist (4)
    22, 23, 24, 25,         # Right Arm non-wrist (4)
)

EXCLUDED_WRIST_INDICES: Tuple[int, ...] = (
    19, 20, 21,             # Left Wrist (3)
    26, 27, 28,             # Right Wrist (3)
)


@struct.dataclass
class M4MJXConfig:
    """Configuration parameters for M4 MJX G1 Locomotion."""
    control_dt: float = 0.02
    physics_dt: float = 0.002
    substeps: int = 10
    action_scale: float = 0.25
    fall_height_threshold: float = 0.45
    tilt_gravity_threshold: float = 0.50
    obs_dim: int = 58
    action_dim: int = 23
    history_length: int = 5
    # Experiment D reward shaping weights and commands
    command_vx_min: float = 0.20
    command_vx_max: float = 0.30
    foot_clearance_weight: float = 0.0
    target_foot_clearance: float = 0.05
    torso_roll_weight: float = 0.0
    torso_pitch_weight: float = 0.05
    torso_pitch_angle_weight: float = 0.15
    torso_lat_weight: float = 0.0
    pelvis_height_weight: float = 0.0
    alive_bonus: float = 0.50
    # Experiment E: Periodic Gait Clock and Alternating Stepping
    use_gait_clock: bool = False
    gait_frequency: float = 1.25          # 1.25 Hz -> T = 0.8s (40 steps @ 50 Hz)
    use_experiment_e_reward: bool = False
    target_swing_clearance: float = 0.06  # 6 cm
    ground_foot_height: float = 0.036     # Nominal foot ground height
    swing_clearance_weight: float = 0.25
    swing_fwd_weight: float = 0.20
    stance_slip_weight: float = 0.20
    double_support_penalty: float = 0.30
    flight_penalty: float = 0.40
    action_rate_weight: float = 0.002
    # Kinematic Reference Guidance and Anti-Idle Termination
    use_kinematic_reference: bool = False
    kinematic_hip_amplitude: float = 0.20
    kinematic_knee_amplitude: float = 0.30
    enable_anti_idle_termination: bool = False
    # --- Experiment F additions (all default to legacy-compatible values) ---
    # Scale observations to O(1) for the network: ang_vel*0.25, lin_vel*2, cmd*2, qdot*0.05.
    obs_scaling: bool = False
    # Uniform noise (rad) added to controlled joint angles at reset (0 disables).
    reset_noise_scale: float = 0.0
    # Desired forward pitch lean of the pelvis in rad (positive = nose down).
    pitch_lean_target: float = -0.05
    # --- Experiment G: upper-body & gait-style shaping (every weight 0 = disabled / legacy) ---
    kinematic_arm_amplitude: float = 0.0   # shoulder-pitch swing, anti-phase with the same-side leg
    upper_body_pose_weight: float = 0.0    # + exp tracking of waist (x2 weight) & arm joints to the reference
    upper_body_pose_sigma: float = 0.25
    orientation_weight: float = 0.0        # - tilt of pelvis AND torso (|g_xy|^2 of each)
    heading_weight: float = 0.0            # + exp(-yaw^2/sigma): keep the initial heading (walk straight)
    heading_sigma: float = 0.05
    vertical_vel_weight: float = 0.0       # - pelvis vertical velocity^2 (bobbing)
    contact_schedule_weight: float = 0.0   # + fraction of feet whose contact matches the gait clock
    swing_height_weight: float = 0.0       # + exp tracking of a phase-based foot-height trajectory
    swing_height_target: float = 0.08      # apex of the swing-foot trajectory above ground_foot_height
    swing_height_sigma: float = 0.02
    foot_flat_weight: float = 0.0          # - tilt^2 of feet that are on the ground
    feet_distance_weight: float = 0.0      # - lateral foot spacing outside [min, max] (crossing / wide stance)
    feet_min_distance: float = 0.18
    feet_max_distance: float = 0.32
    leg_pose_weight: float = 0.0           # - (hip roll, hip yaw, ankle roll) deviation^2 from the reference
    joint_vel_weight: float = 0.0          # - sum of joint velocity^2 (smoothness)
    torque_weight: float = 0.0             # - sum of actuator torque^2 (effort)
    # --- Experiment H: heading command (legged_gym style) ---
    # When enabled, the yaw-rate command (command[2], part of the observation) is recomputed every
    # step as wz_cmd = clip(heading_kp * wrap(heading_target - yaw), +-heading_max_wz), so the policy
    # can SEE how much it must turn to keep walking straight (yaw itself is not observable).
    heading_command: bool = False
    heading_target: float = 0.0            # world-frame target heading (rad); spawn heading is 0
    heading_kp: float = 1.0                # rad/s per rad of heading error
    heading_max_wz: float = 0.5            # rad/s
    # --- Experiment I: per-terrain training (heightfield grid + difficulty curriculum) ---
    # "flat" keeps the original plane. Any other TerrainGenerator category builds a grid of
    # `terrain_levels` tiles (one row of width terrain_tile_width per difficulty d = l/(L-1)),
    # each terrain_tile_length long in the walking direction (+x). Heights used by the reward
    # and the fall check are measured relative to the terrain under the robot.
    terrain_category: str = "flat"
    terrain_config_path: str = "configs/terrain.yaml"
    terrain_levels: int = 10
    terrain_tile_length: float = 14.0
    terrain_tile_width: float = 6.0
    terrain_seed: int = 42
    terrain_spawn_x: float = 1.0           # spawn distance from the tile entrance (m)
    terrain_spawn_y_range: float = 1.0     # +- lateral spawn noise around the row centre (m)
    # --- Experiment J: one policy for README terrains 1-4 ---
    # terrain_categories (non-empty) builds ONE grid with len(categories) * terrain_levels rows:
    # global row index = category_index * terrain_levels + difficulty_level. The curriculum moves an env
    # only inside its own category block, so each env keeps its terrain type for the whole run.
    terrain_categories: Tuple[str, ...] = ()
    # Height scan: terrain height on a grid in the heading frame, appended to the observation as
    # clip(pelvis_z - ground(p) - nominal_pelvis_height, +-1) (x forward, y left; x-major order).
    height_scan: bool = False
    height_scan_xs: Tuple[float, ...] = (-0.15, 0.0, 0.15, 0.30, 0.45, 0.60, 0.75)
    height_scan_ys: Tuple[float, ...] = (-0.20, -0.10, 0.0, 0.10, 0.20)
    # Anti-standing gate: alive bonus, pelvis-height reward, upper-body pose and heading rewards are
    # multiplied by floor + (1 - floor) * clip(vx / vx_cmd, 0, 1). 1.0 disables the gate (legacy).
    progress_gate_floor: float = 1.0
    # --- Experiment K: robustness (every default = legacy behaviour) ---
    # Non-empty: the grid gets one block per (category, seed); row = (category * S + seed_idx) * L + level.
    terrain_seeds: Tuple[int, ...] = ()
    # > 0: spawn x = terrain_spawn_x + U(0, range); of 4 candidates the flattest footprint is used, so the
    # robot starts in front of / between obstacles instead of on their edges.
    terrain_spawn_x_range: float = 0.0
    # Domain randomization, drawn once per episode (active when domain_rand is true).
    domain_rand: bool = False
    dr_friction: Tuple[float, float] = (0.6, 1.2)       # scale of the sliding friction of all contact pairs
    dr_torso_mass: Tuple[float, float] = (-1.0, 2.0)    # kg added to the torso
    dr_gain: Tuple[float, float] = (0.9, 1.1)           # scale of kp and kd of all actuators
    dr_solref: Tuple[float, float] = (0.015, 0.03)      # contact time constant (s); nominal 0.02
    dr_push_vel: float = 0.4                            # max horizontal velocity kick (m/s)
    dr_push_interval: int = 250                         # control steps between kicks
    # Obstacle-aware shaping. A "step" is a height jump between neighbouring 8 cm samples beyond what a slope of
    # 0.5 explains, averaged over a few lateral rows, so slopes count as zero and noise is damped.
    obstacle_swing: bool = False            # swing-height target += height of the step just ahead of the foot
    obstacle_swing_max: float = 0.35
    stumble_weight: float = 0.0             # - swing foot low in front of a step face (geometric proxy for hitting it)
    obstacle_heading_free: float = 0.0      # rad of yaw that costs nothing while a step is ahead (0 = off)
    obstacle_ground_behind: bool = False    # pelvis height is not cut abruptly while the pelvis crosses an edge


@struct.dataclass
class M4MJXState:
    """State of the M4 MJX environment."""
    pipeline_state: mjx.Data
    obs: jax.Array                     # (58,)
    obs_history: jax.Array             # (5, 58)
    act_history: jax.Array             # (5, 23)
    command: jax.Array                 # (3,) -> [vx_cmd, vy_cmd, wz_cmd]
    reward: jax.Array                  # scalar
    done: jax.Array                    # scalar float (0.0 or 1.0)
    step_count: jax.Array              # scalar int
    info: Dict[str, jax.Array]


class M4G1MJXEnv:
    """Vectorized and JIT-compatible MJX environment for Unitree G1."""

    def __init__(
        self,
        config: Optional[M4MJXConfig] = None,
        xml_path: Optional[Union[str, Path]] = None,
    ):
        self.config = config or M4MJXConfig()
        if self.config.use_gait_clock and self.config.obs_dim == 58:
            self.config = self.config.replace(obs_dim=60)
        self.config = self.config.replace(
            terrain_categories=tuple(self.config.terrain_categories or ()),
            height_scan_xs=tuple(float(v) for v in self.config.height_scan_xs),
            height_scan_ys=tuple(float(v) for v in self.config.height_scan_ys),
            terrain_seeds=tuple(int(v) for v in (self.config.terrain_seeds or ())),
            **{k: tuple(float(v) for v in getattr(self.config, k))
               for k in ("dr_friction", "dr_torso_mass", "dr_gain", "dr_solref")},
        )
        self.proprio_dim = 60 if self.config.use_gait_clock else 58
        sx, sy = np.meshgrid(np.asarray(self.config.height_scan_xs), np.asarray(self.config.height_scan_ys),
                             indexing="ij")
        self.scan_points = jnp.asarray(np.stack([sx.ravel(), sy.ravel()], axis=-1), dtype=jnp.float32)
        self.scan_shape = (len(self.config.height_scan_xs), len(self.config.height_scan_ys))
        self.scan_dim = int(self.scan_points.shape[0]) if self.config.height_scan else 0
        if self.config.obs_dim != self.proprio_dim + self.scan_dim:
            self.config = self.config.replace(obs_dim=self.proprio_dim + self.scan_dim)
        self.xml_path = Path(xml_path or DEFAULT_MJX_SCENE_XML)
        self.terrain_cats = list(self.config.terrain_categories) or (
            [] if self.config.terrain_category == "flat" else [self.config.terrain_category])
        self.is_terrain = len(self.terrain_cats) > 0
        # curriculum blocks: one per (category, terrain seed)
        self.terrain_seed_list = list(self.config.terrain_seeds) or [self.config.terrain_seed]
        self.n_terrain_cats = max(1, len(self.terrain_cats) * len(self.terrain_seed_list))
        self.terrain_y0 = 0.0
        self.scan_ground_fn = self._ground_height   # eval scripts may replace this (own hfield scene)
        if self.is_terrain:
            self._build_terrain_grid()   # sets self.xml_path to a generated hfield scene

        # Load G1 MJX model
        self.mj_model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(self.xml_path))
        if self.is_terrain:
            # rows along y, columns along x (MuJoCo hfield convention)
            self.mj_model.hfield_data[:] = self._hfield_data
            self.xml_path.unlink(missing_ok=True)   # generated per process; parallel runs must not share it

        # Synchronize physical parameters with reference CPU model (kp=500, dt=0.002, armature, friction)
        cpu_ref_xml = _find_g1_xml("scene.xml")
        if cpu_ref_xml.exists():
            ref_model = mujoco.MjModel.from_xml_path(str(cpu_ref_xml))
            self.mj_model.opt.timestep = ref_model.opt.timestep
            self.mj_model.actuator_gainprm[:] = ref_model.actuator_gainprm[:]
            self.mj_model.actuator_biasprm[:] = ref_model.actuator_biasprm[:]
            self.mj_model.dof_armature[:] = ref_model.dof_armature[:]
            self.mj_model.dof_frictionloss[:] = ref_model.dof_frictionloss[:]

        self.mjx_model: mjx.Model = mjx.put_model(self.mj_model)

        # Extract verified bent-knee nominal standing posture
        # Matching src/envs/physics_adapter.py lines 162-184
        key_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id < 0:
            key_id = 0
        qpos_home = np_qpos = np_array = self.mj_model.key_qpos[key_id].copy()

        # Build verified 23-dim default joint pose reference
        q_default_29 = jnp.array(qpos_home[7:], dtype=jnp.float32)
        controlled_idx = jnp.array(CONTROLLED_ACTUATOR_INDICES, dtype=jnp.int32)
        wrist_idx = jnp.array(EXCLUDED_WRIST_INDICES, dtype=jnp.int32)

        self.controlled_indices = controlled_idx
        self.wrist_indices = wrist_idx
        self.q_default_23 = q_default_29[controlled_idx]

        # Cache joint limits for the 23 controlled joints
        ctrl_ranges = jnp.array(self.mj_model.actuator_ctrlrange, dtype=jnp.float32)
        self.joint_limits_23 = ctrl_ranges[controlled_idx]

        # Key references
        self.pelvis_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

        # Nominal qpos and ctrl stand
        self.qpos_stand = jnp.array(qpos_home, dtype=jnp.float32)
        self.ctrl_stand = jnp.zeros(29, dtype=jnp.float32).at[controlled_idx].set(self.q_default_23)

        # Upper torso (above the waist joints) for torso-uprightness shaping
        self.torso_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

        # Joint groups inside the 23-dim controlled vector
        self.upper_body_idx = jnp.arange(12, 23, dtype=jnp.int32)          # waist (12-14) + arms (15-22)
        self.upper_body_w = jnp.array([2.0, 2.0, 2.0] + [1.0] * 8, dtype=jnp.float32)
        self.leg_pose_idx = jnp.array([1, 2, 5, 7, 8, 11], dtype=jnp.int32)  # hip roll/yaw, ankle roll (L, R)

        # Foot site IDs for clearance tracking (left_foot, right_foot)
        self.left_foot_body = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_foot_body = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    # ------------------------------------------------------------------
    # Terrain (Experiment I)
    # ------------------------------------------------------------------
    # Only these bodies collide with the terrain: feet (locomotion) and shins / thighs (catching on
    # obstacle edges). Falls are detected by height / tilt, so hands/torso/head pairs are dropped to
    # keep the MJX collision cost low.
    _TERRAIN_PAIR_GEOMS = ("foot", "shin", "thigh")

    def _build_terrain_grid(self):
        import yaml
        from src.envs.terrain import TerrainGenerator

        cfg = self.config
        cfg_path = Path(cfg.terrain_config_path)
        if not cfg_path.is_absolute():
            for base in (Path.cwd(), Path(__file__).resolve().parent.parent.parent):
                if (base / cfg_path).exists():
                    cfg_path = base / cfg_path
                    break
        gen = TerrainGenerator(yaml.safe_load(open(cfg_path)))
        hs = gen.horizontal_scale
        nxt = int(round(cfg.terrain_tile_length / hs))
        nyt = int(round(cfg.terrain_tile_width / hs))
        tiles = []
        for cat in self.terrain_cats:
            # arena x where the tile starts (steep_slopes_obstacles only has obstacles beyond x = 14 m)
            x_start = {"steep_slopes_obstacles": 12.0}.get(cat, 8.0)
            ix0 = int(round(x_start / hs))
            for seed, lvl in ((s, l) for s in self.terrain_seed_list for l in range(cfg.terrain_levels)):
                d = lvl / max(cfg.terrain_levels - 1, 1)
                arena = gen.generate(category=cat, difficulty=d, seed=seed)
                iy0 = arena.heights.shape[1] // 2 - nyt // 2
                tile = np.asarray(arena.heights[ix0:ix0 + nxt, iy0:iy0 + nyt], dtype=np.float32)
                tile = tile - float(np.mean(tile[: max(2, int(1.0 / hs)), :]))   # entrance at ~0 m
                tiles.append(tile)
        H = np.concatenate(tiles, axis=1)                                   # (nx, L * nyt), [ix, iy]
        hmin, hmax = float(H.min()), float(H.max())
        elev = max(hmax - hmin, 1e-3)
        nx, ny = H.shape
        half_x, half_y = (nx - 1) * hs / 2.0, (ny - 1) * hs / 2.0
        if cfg.terrain_seeds:
            # Long grids are centred on y = 0: float32 positions lose precision far from the origin.
            self.terrain_y0 = -float(round(ny / 2) * hs)

        scene = Path(self.xml_path)
        xml = scene.read_text()
        xml = re.sub(r'<geom name="floor"[^>]*/>',
                     f'<geom name="terrain" type="hfield" hfield="terrain" pos="{half_x:.4f} {half_y + self.terrain_y0:.4f} {hmin:.4f}" '
                     f'material="groundplane"/>', xml)

        def _pair(m):
            line = m.group(0)
            if any(k in line for k in self._TERRAIN_PAIR_GEOMS):
                return line.replace('geom2="floor"', 'geom2="terrain"')
            return ""
        xml = re.sub(r'<pair [^>]*geom2="floor"[^>]*/>', _pair, xml)
        xml = xml.replace("</asset>", f'  <hfield name="terrain" nrow="{ny}" ncol="{nx}" '
                                      f'size="{half_x:.4f} {half_y:.4f} {elev:.4f} 0.5"/>\n  </asset>', 1)
        out = scene.parent / f"_terrain_{'+'.join(self.terrain_cats)}_L{cfg.terrain_levels}_{os.getpid()}.xml"
        out.write_text(xml)
        self.xml_path = out

        self._hfield_data = ((H - hmin) / elev).T.astype(np.float32).ravel()
        self.terrain_hs = hs
        self.terrain_heights = jnp.asarray(H)
        self.terrain_shape = H.shape
        self.terrain_row_width = nyt * hs
        self.terrain_level_d = [lvl / max(cfg.terrain_levels - 1, 1)
                                for _ in self.terrain_cats for _ in self.terrain_seed_list for lvl in range(cfg.terrain_levels)]
        self.terrain_row_names = [f"{c}@{lvl / max(cfg.terrain_levels - 1, 1):.2f}"
                                  for c in self.terrain_cats for _ in self.terrain_seed_list for lvl in range(cfg.terrain_levels)]
        self.n_terrain_rows = self.n_terrain_cats * cfg.terrain_levels

    # ------------------------------------------------------------------
    # Domain randomization (Experiment K)
    # ------------------------------------------------------------------
    _DR_KEYS = ("dr_friction", "dr_torso_mass", "dr_gain", "dr_solref", "dr_key")

    def _sample_dr(self, rng: jax.Array) -> Dict[str, jax.Array]:
        keys = jax.random.split(rng, 5)
        out = {}
        for k, name in zip(keys, self._DR_KEYS[:4]):
            lo, hi = getattr(self.config, name)
            out[name] = jax.random.uniform(k, (), minval=lo, maxval=hi)
        out["dr_key"] = keys[4]
        return out

    def _randomized_model(self, info: Dict[str, jax.Array]) -> mjx.Model:
        """Nominal model with this episode's friction, torso mass, PD gains and contact stiffness."""
        m, b = self.mjx_model, self.torso_body_id
        ratio = 1.0 + info["dr_torso_mass"] / m.body_mass[b]
        return m.replace(
            pair_friction=m.pair_friction.at[:, 0:2].multiply(info["dr_friction"]),
            pair_solref=m.pair_solref.at[:, 0].set(info["dr_solref"]),
            body_mass=m.body_mass.at[b].multiply(ratio),
            body_inertia=m.body_inertia.at[b].multiply(ratio),
            actuator_gainprm=m.actuator_gainprm.at[:, 0].multiply(info["dr_gain"]),
            actuator_biasprm=m.actuator_biasprm.at[:, 1:3].multiply(info["dr_gain"]),
        )

    def _height_scan(self, data: mjx.Data) -> jax.Array:
        """Terrain heights around the robot (heading frame), relative to the nominal pelvis height."""
        p = data.xpos[self.pelvis_body_id]
        r = data.xmat[self.pelvis_body_id]
        yaw = jnp.arctan2(r[1, 0], r[0, 0])
        c, s_ = jnp.cos(yaw), jnp.sin(yaw)
        px = p[0] + c * self.scan_points[:, 0] - s_ * self.scan_points[:, 1]
        py = p[1] + s_ * self.scan_points[:, 0] + c * self.scan_points[:, 1]
        g = jax.vmap(self.scan_ground_fn)(px, py)
        return jnp.clip(p[2] - g - 0.785, -1.0, 1.0)

    def _ground_height(self, x: jax.Array, y: jax.Array) -> jax.Array:
        """Terrain height under (x, y) (0 on the flat plane)."""
        if not self.is_terrain:
            return jnp.zeros_like(x)
        ix = jnp.clip(jnp.round(x / self.terrain_hs).astype(jnp.int32), 0, self.terrain_shape[0] - 1)
        iy = jnp.clip(jnp.round((y - self.terrain_y0) / self.terrain_hs).astype(jnp.int32), 0, self.terrain_shape[1] - 1)
        return self.terrain_heights[ix, iy]

    def _rel_heights(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """(pelvis, left foot, right foot) heights above the terrain directly below them."""
        def rel(body):
            p = data.xpos[body]
            return p[2] - self._ground_height(p[0], p[1])
        return rel(self.pelvis_body_id), rel(self.left_foot_body), rel(self.right_foot_body)

    def _compute_kinematic_ref(self, phi: jax.Array) -> jax.Array:
        """Computes smooth periodic joint angle offsets for a FORWARD alternating gait.

        Conventions (verified on the G1 model): hip_pitch < 0 moves the foot forward,
        knee > 0 flexes the knee. The swing leg must therefore flex its knee while its
        hip travels from extension (+A) to flexion (-A).

        Phase schedule matches the Experiment E reward / anti-idle check:
            phi in [0.0, 0.5): RIGHT leg swings, LEFT leg is stance
            phi in [0.5, 1.0): LEFT leg swings, RIGHT leg is stance
        """
        A_hip = self.config.kinematic_hip_amplitude
        A_knee = self.config.kinematic_knee_amplitude
        phase = 2.0 * jnp.pi * phi

        # Right leg: swing in first half-cycle (hip +A -> -A, knee flexed), stance in second half.
        d_hip_r = A_hip * jnp.cos(phase)
        d_knee_r = A_knee * jnp.maximum(0.0, jnp.sin(phase))
        d_ankle_r = -0.5 * (d_hip_r + d_knee_r)

        # Left leg: exactly half a cycle out of phase.
        d_hip_l = -A_hip * jnp.cos(phase)
        d_knee_l = A_knee * jnp.maximum(0.0, -jnp.sin(phase))
        d_ankle_l = -0.5 * (d_hip_l + d_knee_l)

        delta_q = jnp.zeros(23, dtype=jnp.float32)
        # Controlled indices:
        # 0: left_hip_pitch, 3: left_knee, 4: left_ankle_pitch
        # 6: right_hip_pitch, 9: right_knee, 10: right_ankle_pitch
        delta_q = delta_q.at[0].set(d_hip_l)
        delta_q = delta_q.at[3].set(d_knee_l)
        delta_q = delta_q.at[4].set(d_ankle_l)
        delta_q = delta_q.at[6].set(d_hip_r)
        delta_q = delta_q.at[9].set(d_knee_r)
        delta_q = delta_q.at[10].set(d_ankle_r)

        # Natural arm swing: each arm swings with the OPPOSITE leg (shoulder_pitch < 0 = arm forward).
        A_arm = self.config.kinematic_arm_amplitude
        delta_q = delta_q.at[15].set(A_arm * jnp.cos(phase))    # left shoulder pitch  ~ right hip
        delta_q = delta_q.at[19].set(-A_arm * jnp.cos(phase))   # right shoulder pitch ~ left hip
        return delta_q

    def _heading_command(self, data: mjx.Data, command: jax.Array) -> jax.Array:
        """Returns the command with its yaw-rate slot set by the heading controller (if enabled)."""
        if not self.config.heading_command:
            return command
        r = data.xmat[self.pelvis_body_id]
        yaw = jnp.arctan2(r[1, 0], r[0, 0])
        err = jnp.arctan2(jnp.sin(self.config.heading_target - yaw), jnp.cos(self.config.heading_target - yaw))
        wz = jnp.clip(self.config.heading_kp * err, -self.config.heading_max_wz, self.config.heading_max_wz)
        if self.config.obstacle_heading_free > 0.0:
            ahead = self._obstacle_ahead(data) > 0.0
            wz = jnp.where(ahead & (jnp.abs(yaw) < self.config.obstacle_heading_free), 0.0, wz)
        return command.at[2].set(wz)

    # ------------------------------------------------------------------
    # Obstacle-aware shaping (Experiment K)
    # ------------------------------------------------------------------
    def _step_height(self, p: jax.Array, yaw: jax.Array, x0: float, n: int, ys: Tuple[float, ...],
                     direction: float = 1.0) -> jax.Array:
        """Largest single upward jump (m) along the heading from p, beyond a 0.5 slope, averaged over rows ys.

        direction = -1 looks backwards (a drop behind the robot counts as a step). Returns 0 on slopes.
        """
        ds = 0.08
        xs = direction * (x0 + ds * jnp.arange(n))
        gx, gy = jnp.meshgrid(xs, jnp.asarray(ys), indexing="ij")
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        g = jax.vmap(jax.vmap(self.scan_ground_fn))(p[0] + c * gx - s * gy, p[1] + s * gx + c * gy)
        jump = direction * jnp.mean(g[1:] - g[:-1], axis=1)
        step = jnp.max(jump)
        # A real slope of 0.5 rises 4 cm per sample, or 8 cm when nearest-cell rounding skips a cell.
        return jnp.where(step > 0.08, step - 0.04, 0.0)

    def _obstacle_ahead(self, data: mjx.Data) -> jax.Array:
        r = data.xmat[self.pelvis_body_id]
        return self._step_height(data.xpos[self.pelvis_body_id], jnp.arctan2(r[1, 0], r[0, 0]),
                                 0.0, 14, (-0.2, -0.1, 0.0, 0.1, 0.2))

    def _pelvis_height(self, data: mjx.Data) -> jax.Array:
        """Pelvis height above the ground, measured from the lower side while crossing a step edge."""
        h = self._rel_heights(data)[0]
        if self.config.obstacle_ground_behind:
            r = data.xmat[self.pelvis_body_id]
            h = h + self._step_height(data.xpos[self.pelvis_body_id], jnp.arctan2(r[1, 0], r[0, 0]),
                                      0.0, 5, (-0.2, -0.1, 0.0, 0.1, 0.2), direction=-1.0)
        return h

    def _q_ref(self, phi: jax.Array) -> jax.Array:
        """Reference joint targets (23) used for observations and pose rewards."""
        q_ref = self.q_default_23
        if self.config.use_kinematic_reference:
            q_ref = q_ref + self._compute_kinematic_ref(phi)
        return q_ref

    def _style_terms(self, data: mjx.Data, phi: jax.Array, u_t: jax.Array) -> Dict[str, jax.Array]:
        """Experiment G upper-body and gait-style shaping terms (each already weighted)."""
        cfg = self.config
        q = data.qpos[7:][self.controlled_indices]
        qd = data.qvel[6:][self.controlled_indices]
        q_ref = self._q_ref(phi)
        err = q - q_ref
        r_pelvis = data.xmat[self.pelvis_body_id]
        r_torso = data.xmat[self.torso_body_id]

        # --- Upper body ---
        ub_err = jnp.sum(self.upper_body_w * err[self.upper_body_idx] ** 2)
        r_upper_pose = cfg.upper_body_pose_weight * u_t * jnp.exp(-ub_err / cfg.upper_body_pose_sigma)
        tilt = jnp.sum(r_pelvis[2, :2] ** 2) + jnp.sum(r_torso[2, :2] ** 2)
        r_orientation = -cfg.orientation_weight * tilt

        # --- Heading / body motion ---
        yaw = jnp.arctan2(r_pelvis[1, 0], r_pelvis[0, 0])
        yaw_err = jnp.abs(yaw)
        if cfg.obstacle_heading_free > 0.0:
            ahead = self._obstacle_ahead(data) > 0.0
            yaw_err = jnp.where(ahead, jnp.maximum(yaw_err - cfg.obstacle_heading_free, 0.0), yaw_err)
        r_heading = cfg.heading_weight * u_t * jnp.exp(-(yaw_err ** 2) / cfg.heading_sigma)
        r_vertical = -cfg.vertical_vel_weight * data.qvel[2] ** 2

        # --- Feet: contact schedule, swing trajectory, flat stance, spacing ---
        g0 = cfg.ground_foot_height
        _, lz, rz = self._rel_heights(data)
        l_contact = lz <= g0 + 0.015
        r_contact = rz <= g0 + 0.015
        is_right_swing = phi < 0.5
        is_mid_swing = ((phi >= 0.10) & (phi <= 0.40)) | ((phi >= 0.60) & (phi <= 0.90))
        # stance foot must be down; swing foot must be up during mid-swing (free during transitions)
        r_ok = jnp.where(is_right_swing, jnp.where(is_mid_swing, ~r_contact, True), r_contact)
        l_ok = jnp.where(is_right_swing, l_contact, jnp.where(is_mid_swing, ~l_contact, True))
        r_contact_sched = cfg.contact_schedule_weight * u_t * 0.5 * (
            l_ok.astype(jnp.float32) + r_ok.astype(jnp.float32)
        )

        s_prog = jnp.mod(phi, 0.5) / 0.5                      # progress within the half cycle
        z_swing_des = g0 + cfg.swing_height_target * jnp.sin(jnp.pi * s_prog)
        extra = jnp.float32(0.0)
        r_stumble = jnp.float32(0.0)
        if cfg.obstacle_swing or cfg.stumble_weight > 0.0:
            p_sw = jnp.where(is_right_swing, data.xpos[self.right_foot_body], data.xpos[self.left_foot_body])
            rows = (-0.05, 0.0, 0.05)
            if cfg.obstacle_swing:
                extra = jnp.minimum(self._step_height(p_sw, yaw, 0.0, 6, rows), cfg.obstacle_swing_max)
                z_swing_des = z_swing_des + extra * jnp.sin(jnp.pi * jnp.clip(s_prog, 0.15, 0.85))
            if cfg.stumble_weight > 0.0:
                near = self._step_height(p_sw, yaw, 0.0, 4, rows)          # face within 0.24 m of the ankle
                sole = jnp.where(is_right_swing, rz, lz) - g0
                r_stumble = -cfg.stumble_weight * u_t * jnp.clip((near - sole) / 0.15, 0.0, 1.0)
        lz_des = jnp.where(is_right_swing, g0, z_swing_des)
        rz_des = jnp.where(is_right_swing, z_swing_des, g0)
        sig2 = cfg.swing_height_sigma ** 2
        # a higher target needs a wider kernel, otherwise the term has no gradient from a normal step
        sig2_sw = (cfg.swing_height_sigma + 0.5 * extra) ** 2
        r_swing_height = cfg.swing_height_weight * u_t * 0.5 * (
            jnp.exp(-((lz - lz_des) ** 2) / jnp.where(is_right_swing, sig2, sig2_sw))
            + jnp.exp(-((rz - rz_des) ** 2) / jnp.where(is_right_swing, sig2_sw, sig2))
        )

        r_lf = data.xmat[self.left_foot_body]
        r_rf = data.xmat[self.right_foot_body]
        foot_tilt = (
            l_contact.astype(jnp.float32) * jnp.sum(r_lf[2, :2] ** 2)
            + r_contact.astype(jnp.float32) * jnp.sum(r_rf[2, :2] ** 2)
        )
        r_foot_flat = -cfg.foot_flat_weight * foot_tilt

        rel = r_pelvis.T @ (data.xpos[self.left_foot_body] - data.xpos[self.right_foot_body])
        d_lat = rel[1]
        spacing_violation = jnp.maximum(cfg.feet_min_distance - d_lat, 0.0) + jnp.maximum(
            d_lat - cfg.feet_max_distance, 0.0
        )
        r_feet_dist = -cfg.feet_distance_weight * spacing_violation

        # --- Leg posture & smoothness ---
        r_leg_pose = -cfg.leg_pose_weight * jnp.sum(err[self.leg_pose_idx] ** 2)
        r_smooth = -cfg.joint_vel_weight * jnp.sum(qd ** 2) - cfg.torque_weight * jnp.sum(
            data.actuator_force[self.controlled_indices] ** 2
        )

        terms = {
            "r_upper_pose": r_upper_pose,
            "r_orientation": r_orientation,
            "r_heading": r_heading,
            "r_vertical": r_vertical,
            "r_contact_sched": r_contact_sched,
            "r_swing_height": r_swing_height,
            "r_foot_flat": r_foot_flat,
            "r_feet_dist": r_feet_dist,
            "r_leg_pose": r_leg_pose,
            "r_smooth": r_smooth,
            "r_stumble": r_stumble,
        }
        terms["r_style_total"] = sum(terms.values())
        terms["yaw"] = yaw
        terms["feet_lat_dist"] = d_lat
        terms["upper_body_err"] = ub_err
        return terms

    def _action_to_ctrl(self, action_23: jax.Array, phi: Optional[jax.Array] = None) -> jax.Array:
        """Maps 23-dimensional normalized action offsets to 29 actuator targets."""
        q_ref = self.q_default_23
        if self.config.use_kinematic_reference and phi is not None:
            q_ref = q_ref + self._compute_kinematic_ref(phi)

        raw_targets = q_ref + self.config.action_scale * action_23
        clamped_targets = jnp.clip(
            raw_targets,
            self.joint_limits_23[:, 0],
            self.joint_limits_23[:, 1],
        )
        ctrl_29 = jnp.zeros(29, dtype=jnp.float32)
        ctrl_29 = ctrl_29.at[self.controlled_indices].set(clamped_targets)
        ctrl_29 = ctrl_29.at[self.wrist_indices].set(0.0)
        return ctrl_29

    def _base_velocities(self, data: mjx.Data) -> Tuple[jax.Array, jax.Array]:
        """Returns (omega_local, v_local) of the pelvis, both in the pelvis frame (unscaled).

        MuJoCo free joint convention: qvel[0:3] is the linear velocity in the WORLD frame,
        qvel[3:6] is the angular velocity already expressed in the LOCAL body frame.
        """
        r_mat = data.xmat[self.pelvis_body_id]
        omega_local = data.qvel[3:6]
        v_local = r_mat.T @ data.qvel[0:3]
        return omega_local, v_local

    def _get_obs(self, data: mjx.Data, command: jax.Array, step_count: Optional[jax.Array] = None) -> jax.Array:
        """Assembles the observation vector (58-dim standard, or 60-dim with periodic gait clock)."""
        # 1. Pelvis rotation matrix from body to world (3x3)
        r_mat = data.xmat[self.pelvis_body_id] # (3, 3)

        # 2./4. Base angular & linear velocity in local pelvis frame
        omega_local, v_local = self._base_velocities(data)

        # 3. Projected gravity vector: g_local = R^T * [0, 0, -1] = -R[2, :]
        proj_gravity = -r_mat[2, :]

        # 5. Joint position errors (23) and velocities (23)
        all_q = data.qpos[7:]
        all_v = data.qvel[6:]
        q_controlled = all_q[self.controlled_indices]
        v_controlled = all_v[self.controlled_indices]

        sc = jnp.array(0, dtype=jnp.int32) if step_count is None else step_count
        step_time = sc.astype(jnp.float32) * self.config.control_dt
        phi = jnp.mod(step_time * self.config.gait_frequency, 1.0)

        q_ref = self._q_ref(phi)
        joint_pos_error = q_controlled - q_ref

        if self.config.obs_scaling:
            omega_local = omega_local * 0.25
            command = command * 2.0
            v_local = v_local * 2.0
            v_controlled = v_controlled * 0.05

        obs = jnp.concatenate([
            omega_local,        # 3
            proj_gravity,       # 3
            command,            # 3
            v_local,            # 3
            joint_pos_error,    # 23
            v_controlled,       # 23
        ], axis=0)

        if self.config.use_gait_clock:
            gait_clock = jnp.array([
                jnp.sin(2.0 * jnp.pi * phi),
                jnp.cos(2.0 * jnp.pi * phi),
            ], dtype=jnp.float32)
            obs = jnp.concatenate([obs, gait_clock], axis=0)

        if self.config.height_scan:
            obs = jnp.concatenate([obs, self._height_scan(data)], axis=0)

        return obs

    def _compute_reward(
        self,
        command: jax.Array,
        action_23: jax.Array,
        data: mjx.Data,
        step_count: Optional[jax.Array] = None,
        prev_action_23: Optional[jax.Array] = None,
        foot_vel_world: Optional[Tuple[jax.Array, jax.Array]] = None,
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        """Computes locomotion reward with support for Experiment D and Experiment E formulations.

        All quantities are computed from the raw physics state (never from the possibly
        scaled observation vector).

        Args:
            foot_vel_world: (left_vel, right_vel) linear velocities of the foot bodies in the
                world frame, measured by finite difference over the control step. Required for
                correct swing / slip terms (data.cvel is a COM-based spatial velocity, NOT the
                velocity of the foot point).
        """
        omega_local, v_local = self._base_velocities(data)
        cmd = command
        r_mat = data.xmat[self.pelvis_body_id]
        proj_gz = r_mat[2, 2]

        sc = jnp.array(0, dtype=jnp.int32) if step_count is None else step_count
        step_time = sc.astype(jnp.float32) * self.config.control_dt
        phi = jnp.mod(step_time * self.config.gait_frequency, 1.0)

        # 2. Continuous upright gate u_t in [0, 1]
        u_t = jnp.clip((proj_gz - 0.65) / (1.0 - 0.65), 0.0, 1.0)

        if self.config.use_experiment_e_reward:
            # --- Experiment E: Alternating Bipedal Walking Formulation ---
            # 1. Sharpened Velocity tracking (sigma^2 = 0.05)
            lin_sq_err = (v_local[0] - cmd[0]) ** 2 + (v_local[1] - cmd[1]) ** 2
            r_track_lin = jnp.exp(-lin_sq_err / 0.05)

            ang_sq_err = (omega_local[2] - cmd[2]) ** 2
            r_track_ang = 0.5 * jnp.exp(-ang_sq_err / 0.05)

            # 2. Left / Right foot state separation
            _, lz, rz = self._rel_heights(data)
            if foot_vel_world is None:
                lv_w = jnp.zeros(3, dtype=jnp.float32)
                rv_w = jnp.zeros(3, dtype=jnp.float32)
            else:
                lv_w, rv_w = foot_vel_world
            # Express foot velocities in the pelvis frame so "forward" follows the robot heading.
            lv = r_mat.T @ lv_w
            rv = r_mat.T @ rv_w

            # In phi in [0, 0.5), right foot is swing, left is stance.
            # In phi in [0.5, 1.0), left foot is swing, right is stance.
            is_right_swing = phi < 0.5
            swing_z = jnp.where(is_right_swing, rz, lz)
            stance_z = jnp.where(is_right_swing, lz, rz)
            swing_vx = jnp.where(is_right_swing, rv[0], lv[0])
            stance_vxy_sq = jnp.where(is_right_swing, lv[0]**2 + lv[1]**2, rv[0]**2 + rv[1]**2)

            # 3. Swing-Foot Clearance Reward (requires swing foot elevation)
            r_clearance = self.config.swing_clearance_weight * jnp.clip(
                (swing_z - self.config.ground_foot_height) / self.config.target_swing_clearance, 0.0, 1.0
            )

            # 4. Forward Foot Swing Velocity (encourages swing foot to move forward)
            cmd_fwd = jnp.maximum(cmd[0], 0.10)
            r_swing_fwd = self.config.swing_fwd_weight * jnp.clip(swing_vx / cmd_fwd, 0.0, 1.5)

            # 5. Stance Slip Penalty (stance foot must firmly grip ground)
            r_stance_slip = -self.config.stance_slip_weight * jnp.clip(stance_vxy_sq, 0.0, 1.0)

            # 6. Anti-Double-Support & Flight Contact Schedule
            is_mid_swing = ((phi >= 0.10) & (phi <= 0.40)) | ((phi >= 0.60) & (phi <= 0.90))
            swing_grounded = swing_z <= (self.config.ground_foot_height + 0.015)
            p_double_support = jnp.where(is_mid_swing & swing_grounded, -self.config.double_support_penalty, 0.0)

            is_flight = (lz > (self.config.ground_foot_height + 0.02)) & (rz > (self.config.ground_foot_height + 0.02))
            p_flight = jnp.where(is_flight, -self.config.flight_penalty, 0.0)
            r_gait_schedule = p_double_support + p_flight

            # 7. Postural height and angular stability
            pelvis_z = self._pelvis_height(data)
            r_height = self.config.pelvis_height_weight * jnp.exp(-((pelvis_z - 0.785) ** 2) / 0.04)
            r_roll_pen = -self.config.torso_roll_weight * (omega_local[0] ** 2)
            r_pitch_pen = -self.config.torso_pitch_weight * (omega_local[1] ** 2)
            # Penalize backward leaning (r_mat[2, 0] forward tilt error relative to slight forward lean 0.05)
            # R[2, 0] = -sin(pitch): a forward (nose-down) lean of theta gives R[2, 0] = -theta.
            r_pitch_angle_pen = -self.config.torso_pitch_angle_weight * (
                (r_mat[2, 0] + self.config.pitch_lean_target) ** 2
            )
            r_lat_pen = -self.config.torso_lat_weight * (v_local[1] ** 2)

            # 8. Regularization
            r_action = -0.001 * jnp.sum(action_23 ** 2)
            prev_act = jnp.zeros_like(action_23) if prev_action_23 is None else prev_action_23
            r_action_rate = -self.config.action_rate_weight * jnp.sum((action_23 - prev_act) ** 2)
            r_alive = self.config.alive_bonus

            f1_reward = (r_track_lin + r_track_ang) * u_t + r_alive + r_action
            total_reward = (
                (r_track_lin + r_track_ang + r_clearance + r_swing_fwd + r_gait_schedule + r_stance_slip) * u_t
                + r_height + r_roll_pen + r_pitch_pen + r_pitch_angle_pen + r_lat_pen + r_alive + r_action + r_action_rate
            )
        else:
            # --- Standard Formulation 1 / Experiment D Balance Shaping ---
            lin_sq_err = (v_local[0] - cmd[0]) ** 2 + (v_local[1] - cmd[1]) ** 2
            r_track_lin = jnp.exp(-lin_sq_err / 0.10)

            ang_sq_err = (omega_local[2] - cmd[2]) ** 2
            r_track_ang = 0.5 * jnp.exp(-ang_sq_err / 0.10)

            r_action = -0.001 * jnp.sum(action_23 ** 2)
            r_alive = 0.10
            f1_reward = (r_track_lin + r_track_ang) * u_t + r_alive + r_action

            roll_angvel = omega_local[0]
            r_roll_pen = -self.config.torso_roll_weight * (roll_angvel ** 2)
            lat_vel = v_local[1]
            r_lat_pen = -self.config.torso_lat_weight * (lat_vel ** 2)

            left_foot_z = data.xpos[self.left_foot_body, 2]
            right_foot_z = data.xpos[self.right_foot_body, 2]
            delta_foot_z = jnp.abs(left_foot_z - right_foot_z)
            r_clearance = self.config.foot_clearance_weight * u_t * jnp.clip(
                delta_foot_z / self.config.target_foot_clearance, 0.0, 1.0
            )

            pelvis_z = self._rel_heights(data)[0]
            r_height = self.config.pelvis_height_weight * u_t * jnp.exp(-((pelvis_z - 0.785) ** 2) / 0.04)

            r_swing_fwd = jnp.array(0.0, dtype=jnp.float32)
            r_gait_schedule = jnp.array(0.0, dtype=jnp.float32)
            r_stance_slip = jnp.array(0.0, dtype=jnp.float32)

            total_reward = f1_reward + r_roll_pen + r_lat_pen + r_clearance + r_height

        # Experiment G style shaping (all weights default to 0 -> exactly zero for legacy configs)
        style = self._style_terms(data, phi, u_t)
        total_reward = total_reward + style["r_style_total"]

        # Experiment J anti-standing gate: rewards a motionless robot can collect are paid in full only
        # while it actually moves at the commanded forward speed.
        floor = self.config.progress_gate_floor
        progress = jnp.clip(v_local[0] / jnp.maximum(cmd[0], 0.10), 0.0, 1.0)
        gate = floor + (1.0 - floor) * progress
        # Experiment I on slopes: the robot marched in place (vx 0.08 m/s) and still collected the
        # contact-schedule / swing-height / clearance terms, so those are gated too.
        standing_terms = (r_alive + r_height + jnp.maximum(style["r_upper_pose"], 0.0)
                          + jnp.maximum(style["r_heading"], 0.0)
                          + jnp.maximum(style["r_contact_sched"], 0.0)
                          + jnp.maximum(style["r_swing_height"], 0.0)
                          + jnp.maximum(r_clearance, 0.0))
        total_reward = total_reward - (1.0 - gate) * standing_terms

        metrics = {
            **style,
            "r_track_lin": r_track_lin,
            "r_track_ang": r_track_ang,
            "upright_gate": u_t,
            "r_action": r_action,
            "f1_reward": f1_reward,
            "total_reward": total_reward,
            "pelvis_z": pelvis_z,
            "proj_gz": proj_gz,
            "r_clearance": r_clearance,
            "r_height": r_height,
            "r_swing_fwd": r_swing_fwd,
            "r_gait_schedule": r_gait_schedule,
            "r_stance_slip": r_stance_slip,
            "gait_phase": phi,
            "vx": v_local[0],
            "vy": v_local[1],
            "wz": omega_local[2],
            "progress_gate": gate,
        }
        return total_reward, metrics

    def reset(
        self,
        rng: jax.Array,
        command: Optional[jax.Array] = None,
        level: Optional[jax.Array] = None,
    ) -> M4MJXState:
        """Resets the environment to nominal bent standing pose (on terrain: at the tile of `level`)."""
        rng_cmd, rng_yaw, rng_noise = jax.random.split(rng, 3)
        level = jnp.asarray(0 if level is None else level, dtype=jnp.int32)

        if command is None:
            vx = jax.random.uniform(
                rng_cmd, (), minval=self.config.command_vx_min, maxval=self.config.command_vx_max
            )
            cmd = jnp.array([vx, 0.0, 0.0], dtype=jnp.float32)
        else:
            cmd = command

        # Initialize Data from base model
        data = mjx.make_data(self.mjx_model)

        # Set nominal pose (optionally perturbed)
        qpos = self.qpos_stand.copy()
        ctrl = self.ctrl_stand.copy()
        if self.config.reset_noise_scale > 0.0:
            noise = jax.random.uniform(
                rng_noise, (23,), minval=-self.config.reset_noise_scale, maxval=self.config.reset_noise_scale
            )
            joint_idx = 7 + self.controlled_indices
            qpos = qpos.at[joint_idx].add(noise)

        if self.is_terrain:
            lvl = jnp.clip(level, 0, self.n_terrain_rows - 1)
            sx = jnp.float32(self.config.terrain_spawn_x)
            y_mid = (lvl.astype(jnp.float32) + 0.5) * self.terrain_row_width + self.terrain_y0
            sy = y_mid + jax.random.uniform(
                rng_yaw, (), minval=-self.config.terrain_spawn_y_range, maxval=self.config.terrain_spawn_y_range)
            offs = jnp.array([[-0.15, -0.2], [-0.15, 0.2], [0.2, -0.2], [0.2, 0.2], [0.0, 0.0]], dtype=jnp.float32)
            if self.config.terrain_spawn_x_range > 0.0:
                kx, ky = jax.random.split(jax.random.fold_in(rng_yaw, 1))
                cx = sx + jax.random.uniform(kx, (4,), maxval=self.config.terrain_spawn_x_range)
                cy = y_mid + self.config.terrain_spawn_y_range * jax.random.uniform(ky, (4,), minval=-1.0)

                def rough(x, y):
                    g = jax.vmap(lambda o: self._ground_height(x + o[0], y + o[1]))(offs)
                    return jnp.max(g) - jnp.min(g)
                best = jnp.argmin(jax.vmap(rough)(cx, cy))
                sx, sy = cx[best], cy[best]
            gz = jnp.max(jax.vmap(lambda o: self._ground_height(sx + o[0], sy + o[1]))(offs))
            qpos = qpos.at[0].set(sx).at[1].set(sy).at[2].set(gz + qpos[2] + 0.01)

        # Zero out velocities
        qvel = jnp.zeros(self.mj_model.nv, dtype=jnp.float32)

        data = data.replace(
            qpos=qpos,
            qvel=qvel,
            ctrl=ctrl,
        )
        data = mjx.forward(self.mjx_model, data)

        cmd = self._heading_command(data, cmd)
        initial_obs = self._get_obs(data, cmd, step_count=jnp.array(0, dtype=jnp.int32))
        obs_history = jnp.zeros((self.config.history_length, self.config.obs_dim), dtype=jnp.float32)
        act_history = jnp.zeros((self.config.history_length, self.config.action_dim), dtype=jnp.float32)

        # Under Convention B, the newest slot contains initial observation
        obs_history = obs_history.at[-1].set(initial_obs)

        dummy_info = {
            "r_track_lin": jnp.array(0.0, dtype=jnp.float32),
            "r_track_ang": jnp.array(0.0, dtype=jnp.float32),
            "upright_gate": jnp.array(1.0, dtype=jnp.float32),
            "r_action": jnp.array(0.0, dtype=jnp.float32),
            "f1_reward": jnp.array(0.1, dtype=jnp.float32),
            "total_reward": jnp.array(0.1, dtype=jnp.float32),
            "pelvis_z": self._rel_heights(data)[0],
            "proj_gz": data.xmat[self.pelvis_body_id, 2, 2],
            "r_clearance": jnp.array(0.0, dtype=jnp.float32),
            "r_height": jnp.array(0.0, dtype=jnp.float32),
            "r_swing_fwd": jnp.array(0.0, dtype=jnp.float32),
            "r_gait_schedule": jnp.array(0.0, dtype=jnp.float32),
            "r_stance_slip": jnp.array(0.0, dtype=jnp.float32),
            "gait_phase": jnp.array(0.0, dtype=jnp.float32),
            "vx": jnp.array(0.0, dtype=jnp.float32),
            "vy": jnp.array(0.0, dtype=jnp.float32),
            "wz": jnp.array(0.0, dtype=jnp.float32),
            "termination_code": jnp.array(0, dtype=jnp.int32),
        }
        for k in ("r_upper_pose", "r_orientation", "r_heading", "r_vertical", "r_contact_sched",
                  "r_swing_height", "r_foot_flat", "r_feet_dist", "r_leg_pose", "r_smooth",
                  "r_stumble", "r_style_total", "yaw", "feet_lat_dist", "upper_body_err"):
            dummy_info[k] = jnp.array(0.0, dtype=jnp.float32)
        dummy_info["progress_gate"] = jnp.array(1.0, dtype=jnp.float32)
        dummy_info["level"] = level
        if self.config.domain_rand:
            dummy_info.update(self._sample_dr(jax.random.fold_in(rng_noise, 7)))
        dummy_info["spawn_x"] = data.qpos[0]

        return M4MJXState(
            pipeline_state=data,
            obs=initial_obs,
            obs_history=obs_history,
            act_history=act_history,
            command=cmd,
            reward=jnp.array(0.0, dtype=jnp.float32),
            done=jnp.array(0.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
            info=dummy_info,
        )

    def step(
        self,
        state: M4MJXState,
        action_23: jax.Array,
    ) -> M4MJXState:
        """Advances physics across 10 substeps and computes next M4 state."""
        step_time = state.step_count.astype(jnp.float32) * self.config.control_dt
        phi = jnp.mod(step_time * self.config.gait_frequency, 1.0)

        ctrl_29 = self._action_to_ctrl(action_23, phi=phi)
        data = state.pipeline_state.replace(ctrl=ctrl_29)
        model = self.mjx_model
        if self.config.domain_rand:
            model = self._randomized_model(state.info)
            # Random horizontal kick every dr_push_interval control steps
            key = jax.random.fold_in(state.info["dr_key"], state.step_count)
            kick = self.config.dr_push_vel * jax.random.uniform(key, (2,), minval=-1.0)
            do = (state.step_count + 1) % self.config.dr_push_interval == 0
            data = data.replace(qvel=data.qvel.at[0:2].add(jnp.where(do, kick, 0.0)))
        prev_lf = state.pipeline_state.xpos[self.left_foot_body]
        prev_rf = state.pipeline_state.xpos[self.right_foot_body]

        # 10 physics substeps @ dt=0.002s
        def _substep(i, d):
            return mjx.step(model, d)

        data = jax.lax.fori_loop(0, self.config.substeps, _substep, data)

        next_step_count = state.step_count + 1

        # Heading controller: update the yaw-rate command for the NEXT step (reward below still
        # scores the command that was active during this step).
        next_command = self._heading_command(data, state.command)

        # Construct next observation o_{t+1}
        next_obs = self._get_obs(data, next_command, step_count=next_step_count)

        # Foot point velocities (world frame) by finite difference over the control step
        lf_vel = (data.xpos[self.left_foot_body] - prev_lf) / self.config.control_dt
        rf_vel = (data.xpos[self.right_foot_body] - prev_rf) / self.config.control_dt

        # Compute reward
        reward, metrics = self._compute_reward(
            state.command,
            action_23,
            data,
            step_count=next_step_count,
            prev_action_23=state.act_history[-1],
            foot_vel_world=(lf_vel, rf_vel),
        )

        # Termination check
        _, lz, rz = self._rel_heights(data)
        pelvis_z = self._pelvis_height(data)
        proj_gz = data.xmat[self.pelvis_body_id, 2, 2]
        fall_height = pelvis_z < self.config.fall_height_threshold
        fall_tilt = proj_gz < self.config.tilt_gravity_threshold

        # Anti-Idle Termination check (terminates stationary standing during mid-swing after step 60)
        next_phi = metrics["gait_phase"]
        is_mid_swing = ((next_phi >= 0.15) & (next_phi <= 0.35)) | ((next_phi >= 0.65) & (next_phi <= 0.85))
        is_right_swing = next_phi < 0.5
        swing_z = jnp.where(is_right_swing, rz, lz)
        swing_grounded = swing_z <= (self.config.ground_foot_height + 0.015)
        idle_fail = jnp.where(
            self.config.enable_anti_idle_termination,
            (next_step_count > 60) & is_mid_swing & swing_grounded,
            False,
        )

        is_done = jnp.where(fall_height | fall_tilt | idle_fail, 1.0, 0.0)
        metrics["level"] = state.info["level"]
        metrics["spawn_x"] = state.info["spawn_x"]
        if self.config.domain_rand:
            metrics.update({k: state.info[k] for k in self._DR_KEYS})
        # 0 = alive, 1 = fall (height), 2 = excessive tilt, 3 = anti-idle
        metrics["termination_code"] = jnp.where(
            fall_height, 1, jnp.where(fall_tilt, 2, jnp.where(idle_fail, 3, 0))
        ).astype(jnp.int32)

        # History Convention B updates:
        # obs_history shifts left and appends o_{t+1}
        # act_history shifts left and appends a_t
        new_obs_hist = jnp.concatenate([state.obs_history[1:], next_obs[None, :]], axis=0)
        new_act_hist = jnp.concatenate([state.act_history[1:], action_23[None, :]], axis=0)

        return M4MJXState(
            pipeline_state=data,
            obs=next_obs,
            obs_history=new_obs_hist,
            act_history=new_act_hist,
            command=next_command,
            reward=reward,
            done=is_done,
            step_count=next_step_count,
            info=metrics,
        )
