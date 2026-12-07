"""Multi-Skill Flat-Terrain Wrapper (v2) for Unitree G1 (MuJoCo Playground).

Extends `G1JoystickFlatTerrain` (103-D state / 216-D privileged_state) with:
- 4-D one-hot `skill_mode` command (`107-D` state / `220-D` privileged_state):
    0: `walk_run`  — fast walking, true running (up to 2.5 m/s), backward, strafe, sharp turns & U-turns
    1: `jump`      — synchronized dual-foot jumping & walk/run-and-jump (cancels alternating gait)
    2: `hop_left`  — true one-leg hopping on left foot (right leg tucked high, hard touchdown penalty)
    3: `hop_right` — true one-leg hopping on right foot (left leg tucked high, hard touchdown penalty)
- Upper-body balance coordination:
    Relaxes static pose stiffness on waist/shoulder/elbow joints and rewards
    natural arm-leg counter-swing + smooth upper-body stabilization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

SKILL_NAMES: Tuple[str, ...] = ("walk_run", "jump", "hop_left", "hop_right")
NUM_SKILLS: int = len(SKILL_NAMES)


@dataclass
class MultiSkillConfig:
    """Configuration for G1 multi-skill flat-terrain locomotion (v2)."""

    # Sampling probabilities across [walk_run, jump, hop_left, hop_right]
    skill_probs: Tuple[float, float, float, float] = (0.40, 0.28, 0.16, 0.16)

    # Resample skill & velocity command every N policy steps (250 @ 50Hz = 5s)
    command_resample_steps: int = 250

    # Per-skill velocity command bounds: (vx_min, vx_max), (vy_min, vy_max), (yaw_min, yaw_max)
    walk_run_vx: Tuple[float, float] = (-1.5, 2.5)
    walk_run_vy: Tuple[float, float] = (-0.8, 0.8)
    walk_run_yaw: Tuple[float, float] = (-2.2, 2.2)

    jump_vx: Tuple[float, float] = (-0.4, 1.6)
    jump_vy: Tuple[float, float] = (-0.3, 0.3)
    jump_yaw: Tuple[float, float] = (-0.8, 0.8)

    hop_vx: Tuple[float, float] = (-0.3, 1.0)
    hop_vy: Tuple[float, float] = (-0.3, 0.3)
    hop_yaw: Tuple[float, float] = (-0.8, 0.8)

    # Cycle frequencies (Hz)
    jump_freq_hz: float = 1.35
    hop_freq_hz: float = 1.65

    # Physical height & knee-tuck thresholds
    foot_air_height_jump: float = 0.12
    foot_lift_target_hop: float = 0.20
    tuck_knee_target_rad: float = 0.90
    stance_foot_air_hop: float = 0.06
    nominal_pelvis_z: float = 0.75

    # Mode 0 (walk_run): fast running & omni-directional agility
    fast_tracking_scale: float = 2.5
    speed_progress_scale: float = 1.5
    running_air_scale: float = 1.2

    # Mode 1 (jump): true synchronized dual-foot jumping
    jump_flight_scale: float = 5.0
    jump_pelvis_lift_scale: float = 3.0
    jump_landing_scale: float = 0.8
    jump_single_foot_penalty: float = -3.0

    # Mode 2 & 3 (hop_left / hop_right): true one-leg hopping
    hop_lifted_foot_scale: float = 3.5
    hop_knee_tuck_scale: float = 1.5
    hop_stance_flight_scale: float = 4.0
    hop_stance_land_scale: float = 0.8
    hop_touchdown_penalty: float = -6.0

    # Cancel alternating walking rewards during jump / hop so policy cannot reward-hack
    cancel_base_walking_rewards: bool = True

    # Upper-body coordination (arms, shoulders, waist)
    upper_body_freedom_scale: float = 0.12
    arm_counter_swing_scale: float = 0.80
    upper_body_balance_scale: float = 0.60
    arm_action_rate_penalty: float = -0.005

    # Optional fixed skill index for deterministic demo / evaluation (None = sample randomly)
    fixed_skill_id: Optional[int] = None

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "MultiSkillConfig":
        if not data:
            return cls()
        kwargs: Dict[str, Any] = {}
        for f_name in cls.__dataclass_fields__:
            if f_name in data and data[f_name] is not None:
                val = data[f_name]
                if isinstance(val, list):
                    val = tuple(float(x) for x in val)
                kwargs[f_name] = val
        return cls(**kwargs)


def _find_joint_indices(mj_model: Any) -> Dict[str, Any]:
    """Extracts actuated joint indices (0..28) for hips, knees, shoulders, and upper body."""
    actuated_names = []
    for i in range(mj_model.njnt):
        name = mj_model.joint(i).name
        if name == "floating_base_joint" or i == 0:
            continue
        actuated_names.append(name)

    def _idx(substr: str, fallback: int) -> int:
        for idx, n in enumerate(actuated_names):
            if substr in n:
                return idx
        return fallback

    upper_mask = [
        1.0 if any(k in n for k in ("waist", "shoulder", "elbow", "wrist")) else 0.0
        for n in actuated_names
    ]
    arm_mask = [
        1.0 if any(k in n for k in ("shoulder", "elbow", "wrist")) else 0.0
        for n in actuated_names
    ]

    return {
        "left_hip_pitch": _idx("left_hip_pitch", 0),
        "left_knee": _idx("left_knee", 3),
        "right_hip_pitch": _idx("right_hip_pitch", 6),
        "right_knee": _idx("right_knee", 9),
        "left_shoulder_pitch": _idx("left_shoulder_pitch", 15),
        "right_shoulder_pitch": _idx("right_shoulder_pitch", 22),
        "upper_body_mask": upper_mask,
        "arm_mask": arm_mask,
    }


def _find_foot_site_ids(env: Any) -> Tuple[int, int]:
    """Resolves (left_foot_site_id, right_foot_site_id) from the MuJoCo model."""
    feet_ids = getattr(env, "_feet_site_id", None)
    if feet_ids is not None and len(feet_ids) >= 2:
        return int(feet_ids[0]), int(feet_ids[1])

    mj_model = env.mj_model
    left_id, right_id = 1, 2
    for i in range(mj_model.nsite):
        name = mj_model.site(i).name.lower()
        if "left" in name and "foot" in name:
            left_id = i
        elif "right" in name and "foot" in name:
            right_id = i
    return left_id, right_id


def _world_to_local_xy(qpos_quat: Any, world_vel_xyz: Any) -> Any:
    """Rotates world linear velocity into robot's local body XY frame using root quat (w,x,y,z)."""
    import jax.numpy as jp

    w, x, y, z = qpos_quat[0], qpos_quat[1], qpos_quat[2], qpos_quat[3]
    # Inverse rotation (conjugate quaternion: w, -x, -y, -z) applied to world_vel_xyz
    q_vec = jp.array([-x, -y, -z], dtype=jp.float32)
    t = 2.0 * jp.cross(q_vec, world_vel_xyz)
    local_vel = world_vel_xyz + w * t + jp.cross(q_vec, t)
    return local_vel[0:2]


class G1MultiSkillFlatWrapper:
    """JAX-JIT-compatible wrapper adding multi-skill commands and upper-body balance (v2)."""

    def __init__(self, base_env: Any, config: Optional[MultiSkillConfig] = None):
        import jax.numpy as jp

        self._env = base_env
        self.ms_cfg = config or MultiSkillConfig()
        self._dt = float(getattr(base_env, "dt", 0.02))

        probs = jp.array(self.ms_cfg.skill_probs, dtype=jp.float32)
        self._skill_probs = probs / jp.sum(probs)

        jnt_info = _find_joint_indices(base_env.mj_model)
        self._left_hip_pitch = jnt_info["left_hip_pitch"]
        self._left_knee = jnt_info["left_knee"]
        self._right_hip_pitch = jnt_info["right_hip_pitch"]
        self._right_knee = jnt_info["right_knee"]
        self._left_shoulder_pitch = jnt_info["left_shoulder_pitch"]
        self._right_shoulder_pitch = jnt_info["right_shoulder_pitch"]
        self._upper_body_mask = jp.array(jnt_info["upper_body_mask"], dtype=jp.float32)
        self._arm_mask = jp.array(jnt_info["arm_mask"], dtype=jp.float32)

        self._left_foot_site, self._right_foot_site = _find_foot_site_ids(base_env)

        default_pose = getattr(base_env, "_default_pose", None)
        if default_pose is not None:
            self._default_pose = jp.asarray(default_pose, dtype=jp.float32)
        else:
            self._default_pose = jp.zeros((int(base_env.action_size),), dtype=jp.float32)

        base_obs_size = base_env.observation_size
        if isinstance(base_obs_size, dict):
            self._observation_size = {
                k: (v[0] + NUM_SKILLS,) if isinstance(v, tuple) else int(v) + NUM_SKILLS
                for k, v in base_obs_size.items()
            }
        else:
            self._observation_size = int(base_obs_size) + NUM_SKILLS

    @property
    def observation_size(self) -> Any:
        return self._observation_size

    @property
    def action_size(self) -> int:
        return int(self._env.action_size)

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def sim_dt(self) -> float:
        return float(getattr(self._env, "sim_dt", 0.002))

    @property
    def unwrapped(self) -> Any:
        return self._env

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def _sample_skill_and_command(self, rng: Any) -> Tuple[Any, Any]:
        """Samples a skill ID in {0, 1, 2, 3} and matching [vx, vy, yaw] command."""
        import jax
        import jax.numpy as jp

        rng_skill, rng_vx, rng_vy, rng_yaw = jax.random.split(rng, 4)

        if self.ms_cfg.fixed_skill_id is not None:
            skill_id = jp.int32(self.ms_cfg.fixed_skill_id)
        else:
            skill_id = jax.random.choice(
                rng_skill,
                jp.arange(NUM_SKILLS, dtype=jp.int32),
                p=self._skill_probs,
            )

        vx_mins = jp.array([
            self.ms_cfg.walk_run_vx[0],
            self.ms_cfg.jump_vx[0],
            self.ms_cfg.hop_vx[0],
            self.ms_cfg.hop_vx[0],
        ], dtype=jp.float32)
        vx_maxs = jp.array([
            self.ms_cfg.walk_run_vx[1],
            self.ms_cfg.jump_vx[1],
            self.ms_cfg.hop_vx[1],
            self.ms_cfg.hop_vx[1],
        ], dtype=jp.float32)

        vy_mins = jp.array([
            self.ms_cfg.walk_run_vy[0],
            self.ms_cfg.jump_vy[0],
            self.ms_cfg.hop_vy[0],
            self.ms_cfg.hop_vy[0],
        ], dtype=jp.float32)
        vy_maxs = jp.array([
            self.ms_cfg.walk_run_vy[1],
            self.ms_cfg.jump_vy[1],
            self.ms_cfg.hop_vy[1],
            self.ms_cfg.hop_vy[1],
        ], dtype=jp.float32)

        yaw_mins = jp.array([
            self.ms_cfg.walk_run_yaw[0],
            self.ms_cfg.jump_yaw[0],
            self.ms_cfg.hop_yaw[0],
            self.ms_cfg.hop_yaw[0],
        ], dtype=jp.float32)
        yaw_maxs = jp.array([
            self.ms_cfg.walk_run_yaw[1],
            self.ms_cfg.jump_yaw[1],
            self.ms_cfg.hop_yaw[1],
            self.ms_cfg.hop_yaw[1],
        ], dtype=jp.float32)

        vx = jax.random.uniform(rng_vx, (), minval=vx_mins[skill_id], maxval=vx_maxs[skill_id])
        vy = jax.random.uniform(rng_vy, (), minval=vy_mins[skill_id], maxval=vy_maxs[skill_id])
        yaw = jax.random.uniform(rng_yaw, (), minval=yaw_mins[skill_id], maxval=yaw_maxs[skill_id])

        cmd = jp.array([vx, vy, yaw], dtype=jp.float32)
        return skill_id, cmd

    @staticmethod
    def _augment_obs(obs: Any, skill_onehot: Any) -> Any:
        import jax.numpy as jp

        if isinstance(obs, dict):
            return {
                k: jp.concatenate([v, skill_onehot], axis=-1)
                for k, v in obs.items()
            }
        return jp.concatenate([obs, skill_onehot], axis=-1)

    def reset(self, rng: Any) -> Any:
        import jax
        import jax.numpy as jp

        rng_env, rng_ms = jax.random.split(rng)
        state = self._env.reset(rng_env)

        skill_id, cmd = self._sample_skill_and_command(rng_ms)
        skill_onehot = jax.nn.one_hot(skill_id, NUM_SKILLS, dtype=jp.float32)

        new_info = dict(state.info)
        new_info["command"] = cmd
        new_info["skill_id"] = skill_id
        new_info["skill_onehot"] = skill_onehot
        new_info["skill_command"] = cmd
        new_info["skill_phase"] = jp.float32(0.0)
        new_info["ms_step"] = jp.int32(0)
        new_info["prev_arm_action"] = jp.zeros((self.action_size,), dtype=jp.float32)

        new_metrics = dict(state.metrics)
        new_metrics["reward/ms_bonus"] = jp.float32(0.0)
        new_metrics["reward/ms_upper_body"] = jp.float32(0.0)
        new_metrics["reward/ms_skill_specific"] = jp.float32(0.0)

        new_obs = self._augment_obs(state.obs, skill_onehot)
        return state.replace(obs=new_obs, info=new_info, metrics=new_metrics)

    def _compute_multiskill_reward(
        self,
        state: Any,
        action: Any,
        skill_id: Any,
        cmd: Any,
        skill_phase: Any,
        prev_arm_action: Any,
    ) -> Tuple[Any, Any, Any, Any]:
        """Computes v2 skill-specific leg rewards + upper-body balance + base-gait cancellation."""
        import jax.numpy as jp

        data = state.data
        qpos = data.qpos
        qvel = data.qvel
        joint_pos = qpos[7 : 7 + self.action_size]
        pelvis_z = qpos[2]
        pelvis_vz = qvel[2]

        # Exact body-frame local linear velocity (handles turning / U-turns / backward properly)
        local_vel_xy = _world_to_local_xy(qpos[3:7], qvel[0:3])
        ang_vel_xy = qvel[3:5]
        ang_vel_z = qvel[5]

        # Foot heights from MuJoCo sites
        left_foot_z = data.site_xpos[self._left_foot_site, 2]
        right_foot_z = data.site_xpos[self._right_foot_site, 2]
        min_foot_z = jp.minimum(left_foot_z, right_foot_z)
        max_foot_z = jp.maximum(left_foot_z, right_foot_z)

        # Contact flags from base env (fallback to height threshold if missing)
        last_contact = state.info.get("last_contact", None)
        if last_contact is not None:
            left_contact = last_contact[0].astype(jp.float32)
            right_contact = last_contact[1].astype(jp.float32)
        else:
            left_contact = (left_foot_z < 0.04).astype(jp.float32)
            right_contact = (right_foot_z < 0.04).astype(jp.float32)

        both_air = (1.0 - left_contact) * (1.0 - right_contact)
        both_grounded = left_contact * right_contact
        single_foot_contact = jp.abs(left_contact - right_contact)

        # ------------------------------------------------------------------
        # 1. Mode 0: walk_run (true fast running, backward, strafe, U-turns)
        # ------------------------------------------------------------------
        cmd_xy = cmd[0:2]
        cmd_speed = jp.linalg.norm(cmd_xy)
        lin_err_sq = jp.sum(jp.square(local_vel_xy - cmd_xy))
        yaw_err_sq = jp.square(ang_vel_z - cmd[2])

        # Broad + sharp Gaussian tracking so high speeds (1.8-2.5 m/s) have strong gradient
        fast_track = (
            0.6 * jp.exp(-lin_err_sq / 1.5)
            + 0.4 * jp.exp(-lin_err_sq / 0.25)
            + 0.5 * jp.exp(-yaw_err_sq / 0.6)
        ) * jp.clip(cmd_speed / 1.0 + jp.abs(cmd[2]) / 1.5, 0.3, 2.0)

        # Direct projection progress along commanded velocity vector (pulls 0.8 m/s -> 2.0+ m/s)
        cmd_dir = cmd_xy / (cmd_speed + 1e-4)
        v_along = jp.dot(local_vel_xy, cmd_dir)
        speed_progress = jp.where(
            cmd_speed > 0.3,
            jp.clip(v_along / (cmd_speed + 1e-4), -0.5, 1.15) * jp.clip(cmd_speed / 1.5, 0.0, 1.5),
            jp.float32(0.0),
        )

        # Running flight / high-knee stride bonus when commanded speed > 1.25 m/s
        is_running_cmd = jp.clip((cmd_speed - 1.2) / 0.8, 0.0, 1.0)
        running_bonus = is_running_cmd * (
            0.65 * both_air + 0.35 * jp.clip(max_foot_z / 0.16, 0.0, 1.2)
        )
        r_walk_run = (
            self.ms_cfg.fast_tracking_scale * fast_track
            + self.ms_cfg.speed_progress_scale * speed_progress
            + self.ms_cfg.running_air_scale * running_bonus
        )

        # ------------------------------------------------------------------
        # 2. Mode 1: jump (synchronized dual-foot jump & run-and-jump)
        # ------------------------------------------------------------------
        # sin(phase) > 0 => takeoff/flight window; sin(phase) <= 0 => crouch/landing window
        in_flight_window = (jp.sin(skill_phase) > 0.0).astype(jp.float32)
        dual_foot_lift = jp.clip(min_foot_z / self.ms_cfg.foot_air_height_jump, 0.0, 1.5)
        pelvis_lift = jp.clip((pelvis_z - self.ms_cfg.nominal_pelvis_z) / 0.14, 0.0, 1.5)
        takeoff_vz = jp.clip(pelvis_vz, 0.0, 2.0) * 0.6

        # Reward true simultaneous flight & vertical launch; penalize alternating walking steps!
        flight_reward = in_flight_window * (
            self.ms_cfg.jump_flight_scale * both_air * (0.4 + 0.6 * dual_foot_lift)
            + self.ms_cfg.jump_pelvis_lift_scale * (pelvis_lift + takeoff_vz)
        )
        landing_reward = (1.0 - in_flight_window) * self.ms_cfg.jump_landing_scale * both_grounded
        anti_walk_pen = self.ms_cfg.jump_single_foot_penalty * single_foot_contact
        r_jump = flight_reward + landing_reward + anti_walk_pen

        # ------------------------------------------------------------------
        # 3. Mode 2: hop_left (right leg tucked high, hopping on left foot)
        # ------------------------------------------------------------------
        right_knee_angle = joint_pos[self._right_knee]
        right_lifted = jp.clip(right_foot_z / self.ms_cfg.foot_lift_target_hop, 0.0, 1.3)
        right_tucked = jp.clip(right_knee_angle / self.ms_cfg.tuck_knee_target_rad, 0.0, 1.2)
        right_touchdown_pen = self.ms_cfg.hop_touchdown_penalty * right_contact

        # Active single-leg hop: during flight window BOTH feet must be airborne (left pushes off!)
        left_hop_air = (
            in_flight_window
            * both_air
            * (0.5 + 0.5 * jp.clip(left_foot_z / self.ms_cfg.stance_foot_air_hop, 0.0, 1.5))
            + in_flight_window * jp.clip(pelvis_vz, 0.0, 1.5) * 0.5
        )
        left_hop_land = (1.0 - in_flight_window) * left_contact * (1.0 - right_contact)
        r_hop_left = (
            self.ms_cfg.hop_lifted_foot_scale * right_lifted * (1.0 - right_contact)
            + self.ms_cfg.hop_knee_tuck_scale * right_tucked * (1.0 - right_contact)
            + self.ms_cfg.hop_stance_flight_scale * left_hop_air
            + self.ms_cfg.hop_stance_land_scale * left_hop_land
            + right_touchdown_pen
        )

        # ------------------------------------------------------------------
        # 4. Mode 3: hop_right (left leg tucked high, hopping on right foot)
        # ------------------------------------------------------------------
        left_knee_angle = joint_pos[self._left_knee]
        left_lifted = jp.clip(left_foot_z / self.ms_cfg.foot_lift_target_hop, 0.0, 1.3)
        left_tucked = jp.clip(left_knee_angle / self.ms_cfg.tuck_knee_target_rad, 0.0, 1.2)
        left_touchdown_pen = self.ms_cfg.hop_touchdown_penalty * left_contact

        right_hop_air = (
            in_flight_window
            * both_air
            * (0.5 + 0.5 * jp.clip(right_foot_z / self.ms_cfg.stance_foot_air_hop, 0.0, 1.5))
            + in_flight_window * jp.clip(pelvis_vz, 0.0, 1.5) * 0.5
        )
        right_hop_land = (1.0 - in_flight_window) * right_contact * (1.0 - left_contact)
        r_hop_right = (
            self.ms_cfg.hop_lifted_foot_scale * left_lifted * (1.0 - left_contact)
            + self.ms_cfg.hop_knee_tuck_scale * left_tucked * (1.0 - left_contact)
            + self.ms_cfg.hop_stance_flight_scale * right_hop_air
            + self.ms_cfg.hop_stance_land_scale * right_hop_land
            + left_touchdown_pen
        )

        skill_rewards = jp.array([r_walk_run, r_jump, r_hop_left, r_hop_right], dtype=jp.float32)
        r_skill = skill_rewards[skill_id]

        # ------------------------------------------------------------------
        # 5. Cancel base alternating walking rewards during jump / hop
        # ------------------------------------------------------------------
        base_cancel = jp.float32(0.0)
        if self.ms_cfg.cancel_base_walking_rewards:
            is_acro = (skill_id > 0).astype(jp.float32)
            base_feet_phase = state.metrics.get("reward/feet_phase", jp.float32(0.0))
            base_feet_air = state.metrics.get("reward/feet_air_time", jp.float32(0.0))
            base_knee_dev = state.metrics.get("reward/joint_deviation_knee", jp.float32(0.0))
            # Subtract alternating walking rewards & offset knee-bend penalty for jump/hop
            base_cancel = -is_acro * (base_feet_phase + base_feet_air + base_knee_dev)

        # ------------------------------------------------------------------
        # 6. Upper-Body Balance Coordination (arms, shoulders, waist)
        # ------------------------------------------------------------------
        upper_dev = jp.sum(jp.square((joint_pos - self._default_pose) * self._upper_body_mask))
        dynamic_factor = jp.where(
            skill_id == 0,
            jp.clip(cmd_speed / 1.0 + jp.abs(cmd[2]) / 1.2, 0.0, 1.0),
            jp.float32(1.0),
        )
        r_upper_freedom = self.ms_cfg.upper_body_freedom_scale * dynamic_factor * jp.minimum(upper_dev, 2.5)

        l_hip = joint_pos[self._left_hip_pitch] - self._default_pose[self._left_hip_pitch]
        r_hip = joint_pos[self._right_hip_pitch] - self._default_pose[self._right_hip_pitch]
        l_sh = joint_pos[self._left_shoulder_pitch] - self._default_pose[self._left_shoulder_pitch]
        r_sh = joint_pos[self._right_shoulder_pitch] - self._default_pose[self._right_shoulder_pitch]
        counter_swing = jp.clip(-(l_hip * l_sh + r_hip * r_sh), -0.5, 1.0)
        r_counter_swing = jp.where(
            skill_id == 0,
            self.ms_cfg.arm_counter_swing_scale * jp.clip(cmd_speed, 0.0, 2.0) * counter_swing,
            jp.float32(0.0),
        )

        torso_stable = jp.exp(-jp.sum(jp.square(ang_vel_xy)) / 1.5)
        r_balance = self.ms_cfg.upper_body_balance_scale * dynamic_factor * torso_stable

        arm_delta_sq = jp.sum(jp.square((action - prev_arm_action) * self._arm_mask))
        r_arm_smooth = self.ms_cfg.arm_action_rate_penalty * arm_delta_sq

        r_upper_body = r_upper_freedom + r_counter_swing + r_balance + r_arm_smooth
        total_bonus = r_skill + r_upper_body
        return total_bonus, r_skill, r_upper_body, base_cancel

    def step(self, state: Any, action: Any) -> Any:
        import jax
        import jax.numpy as jp

        skill_id = state.info["skill_id"]
        skill_cmd = state.info["skill_command"]
        skill_phase = state.info["skill_phase"]
        ms_step = state.info["ms_step"] + 1
        prev_arm_action = state.info["prev_arm_action"]

        pre_info = dict(state.info)
        pre_info["command"] = skill_cmd
        base_state = self._env.step(state.replace(info=pre_info), action)

        freq = jp.where(skill_id == 1, self.ms_cfg.jump_freq_hz, self.ms_cfg.hop_freq_hz)
        next_phase = (skill_phase + 2.0 * jp.pi * freq * self._dt) % (2.0 * jp.pi)

        bonus, r_skill, r_upper, base_cancel = self._compute_multiskill_reward(
            base_state, action, skill_id, skill_cmd, next_phase, prev_arm_action
        )

        rng_next, rng_resample = jax.random.split(base_state.info["rng"])
        should_resample = (
            (self.ms_cfg.command_resample_steps > 0)
            & ((ms_step % self.ms_cfg.command_resample_steps) == 0)
            & (self.ms_cfg.fixed_skill_id is None)
        )
        sampled_skill, sampled_cmd = self._sample_skill_and_command(rng_resample)
        next_skill_id = jp.where(should_resample, sampled_skill, skill_id)
        next_cmd = jp.where(should_resample, sampled_cmd, skill_cmd)
        next_onehot = jax.nn.one_hot(next_skill_id, NUM_SKILLS, dtype=jp.float32)

        new_info = dict(base_state.info)
        new_info["rng"] = rng_next
        new_info["command"] = next_cmd
        new_info["skill_id"] = next_skill_id
        new_info["skill_onehot"] = next_onehot
        new_info["skill_command"] = next_cmd
        new_info["skill_phase"] = jp.where(should_resample, jp.float32(0.0), next_phase)
        new_info["ms_step"] = ms_step
        new_info["prev_arm_action"] = action

        new_metrics = dict(base_state.metrics)
        new_metrics["reward/ms_bonus"] = bonus
        new_metrics["reward/ms_skill_specific"] = r_skill
        new_metrics["reward/ms_upper_body"] = r_upper

        # Both base_cancel (from Playground metrics["reward/*"]) and bonus are per-second
        # weighted rates, so scale their sum by dt to match base_state.reward.
        total_reward = base_state.reward + (base_cancel + bonus) * self._dt
        new_obs = self._augment_obs(base_state.obs, next_onehot)

        return base_state.replace(
            obs=new_obs,
            reward=total_reward,
            info=new_info,
            metrics=new_metrics,
        )
