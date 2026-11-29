"""MuJoCo CPU Physics Adapter for Unitree G1 Locomotion.

This module connects real MuJoCo physics simulation to the custom UnifiedG1TerrainEnv
and RolloutCollector pipeline:
    1. Loads the verified Unitree G1 model (scene.xml from mujoco_menagerie).
    2. Maps 23-DOF policy action offsets to the 23 controlled leg, waist, and arm joints,
       while holding the 6 wrist joints at fixed nominal standing angles.
    3. Assembles the approved 58-dimensional observation vector:
       - Base angular velocity (3)
       - Projected gravity vector (3)
       - Target velocity commands (3)
       - Base linear velocity (3)
       - Joint position error: q - q_default (23)
       - Joint velocity: qdot (23)
    4. Executes physics substepping (10 steps @ dt=0.002s -> 50 Hz control rate).
    5. Computes locomotion rewards and fall termination conditions.
    6. Supports vectorized execution and selective per-environment resets.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import mujoco

from src.envs.g1_terrain_env import UnifiedG1TerrainEnv


# ---------------------------------------------------------------------------
# Verified Model Constants & Actuator Index Mappings
# ---------------------------------------------------------------------------

DEFAULT_SCENE_XML = (
    Path(__file__).resolve().parent.parent.parent
    / ".venv/lib/python3.10/site-packages/mujoco_playground/external_deps/mujoco_menagerie/unitree_g1/scene.xml"
)

# Actuator names in exact order as defined in scene.xml (nu = 29)
ALL_ACTUATOR_NAMES: Tuple[str, ...] = (
    # Left Leg (6)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right Leg (6)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (3)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left Arm (4 controlled + 3 wrists)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right Arm (4 controlled + 3 wrists)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

# 23 Controlled Actuator Indices in scene.xml
CONTROLLED_ACTUATOR_INDICES: Tuple[int, ...] = (
    0, 1, 2, 3, 4, 5,       # Left Leg (6)
    6, 7, 8, 9, 10, 11,     # Right Leg (6)
    12, 13, 14,             # Waist (3)
    15, 16, 17, 18,         # Left Arm non-wrist (4)
    22, 23, 24, 25,         # Right Arm non-wrist (4)
)

# 6 Excluded Wrist Actuator Indices (held at fixed nominal angle 0.0)
EXCLUDED_WRIST_INDICES: Tuple[int, ...] = (
    19, 20, 21,             # Left Wrist (3)
    26, 27, 28,             # Right Wrist (3)
)

CONTROLLED_JOINT_NAMES: Tuple[str, ...] = tuple(
    ALL_ACTUATOR_NAMES[i] for i in CONTROLLED_ACTUATOR_INDICES
)


# ---------------------------------------------------------------------------
# Physics Adapter Implementation
# ---------------------------------------------------------------------------

class MuJoCoG1PhysicsAdapter:
    """Manages real CPU MuJoCo simulation instances for vectorized G1 environments."""

    def __init__(
        self,
        xml_path: Optional[Union[str, Path]] = None,
        num_envs: int = 1,
        control_dt: float = 0.02,
        action_scale: float = 0.25,
        fall_height_threshold: float = 0.45,
        tilt_gravity_threshold: float = 0.50,
        enable_heightfield: bool = False,
        nominal_pose_mode: str = "straight",
        reward_mode: str = "existing",
    ):
        """Initializes the MuJoCo G1 Physics Adapter.

        Args:
            xml_path: Path to G1 scene XML (defaults to menagerie scene.xml).
            num_envs: Number of parallel simulation instances.
            control_dt: Policy control timestep (0.02s = 50 Hz).
            action_scale: Scaling factor mapping normalized action offsets to joint angles.
            fall_height_threshold: Pelvis height below which an episode terminates.
            tilt_gravity_threshold: Projected z-gravity below which an episode terminates.
            enable_heightfield: Whether to patch heightfield terrain into the model.
            nominal_pose_mode: Nominal standing posture ('straight' for original keyframe,
                'bent' for verified lower-body flexion keyframe).
            reward_mode: Locomotion reward mode ('existing' for baseline reward,
                'f1' or 'experiment_c' for Formulation 1 continuous upright gated tracking).
        """
        self.xml_path = Path(xml_path or DEFAULT_SCENE_XML)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MuJoCo G1 model file not found at: {self.xml_path}")

        self.num_envs = num_envs
        self.control_dt = control_dt
        self.action_scale = action_scale
        self.fall_height_threshold = fall_height_threshold
        self.tilt_gravity_threshold = tilt_gravity_threshold
        self.enable_heightfield = enable_heightfield
        self.nominal_pose_mode = nominal_pose_mode
        self.reward_mode = reward_mode

        # Load shared base model
        self.model: mujoco.MjModel = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.physics_dt = self.model.opt.timestep
        self.substeps = max(1, int(round(self.control_dt / self.physics_dt)))

        # Create independent MjData instances per environment
        self.data_list: List[mujoco.MjData] = [
            mujoco.MjData(self.model) for _ in range(self.num_envs)
        ]

        # Extract verified keyframe 'stand' values
        self.keyframe_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "stand"
        )
        if self.keyframe_id < 0:
            self.keyframe_id = 0

        self.qpos_stand = np.array(self.model.key_qpos[self.keyframe_id], dtype=np.float32)
        self.ctrl_stand = np.array(self.model.key_ctrl[self.keyframe_id], dtype=np.float32)

        if self.nominal_pose_mode in ("bent", "revised"):
            # Verified DeepMind G1 'home' lower-body pose:
            # hip_pitch: -0.10, knee: +0.30, ankle_pitch: -0.20
            # Pitch sum: -0.10 + 0.30 - 0.20 = 0.0 (foot remains strictly flat)
            # Pelvis height: 0.785m
            self.qpos_stand[2] = 0.785
            # Left leg
            self.qpos_stand[7] = -0.10   # left_hip_pitch
            self.qpos_stand[10] = +0.30  # left_knee
            self.qpos_stand[11] = -0.20  # left_ankle_pitch
            # Right leg
            self.qpos_stand[13] = -0.10  # right_hip_pitch
            self.qpos_stand[16] = +0.30  # right_knee
            self.qpos_stand[17] = -0.20  # right_ankle_pitch

            # Actuator targets matching joint targets
            self.ctrl_stand[0] = -0.10   # left_hip_pitch
            self.ctrl_stand[3] = +0.30   # left_knee
            self.ctrl_stand[4] = -0.20   # left_ankle_pitch
            self.ctrl_stand[6] = -0.10   # right_hip_pitch
            self.ctrl_stand[9] = +0.30   # right_knee
            self.ctrl_stand[10] = -0.20  # right_ankle_pitch

        # 23-dim default joint pose reference
        # Joint positions start at qpos[7] after floating base (x, y, z, qw, qx, qy, qz)
        all_default_joints = self.qpos_stand[7:]
        self.q_default_23 = np.array(
            [all_default_joints[i] for i in CONTROLLED_ACTUATOR_INDICES],
            dtype=np.float32,
        )

        # Cache joint limits for the 23 controlled joints
        self.joint_limits_23 = np.array(
            [self.model.actuator_ctrlrange[i] for i in CONTROLLED_ACTUATOR_INDICES],
            dtype=np.float32,
        )

        # Identify pelvis body and sensor indices
        self.pelvis_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )
        self.imu_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "imu"
        )

        # Track velocity commands per environment: (num_envs, 3) [vx_cmd, vy_cmd, wz_cmd]
        self.commands = np.zeros((self.num_envs, 3), dtype=np.float32)

    def set_commands(self, commands: np.ndarray, env_ids: Optional[Sequence[int]] = None):
        """Sets the target velocity commands (vx, vy, wz) for specified environments."""
        if env_ids is None:
            self.commands[:] = commands
        else:
            self.commands[env_ids] = commands

    def reset_single_env(
        self,
        env_idx: int,
        spawn_pos: Optional[np.ndarray] = None,
        spawn_yaw: float = 0.0,
        command: Optional[np.ndarray] = None,
    ):
        """Resets a single environment simulation instance to nominal standing pose."""
        d = self.data_list[env_idx]
        mujoco.mj_resetData(self.model, d)

        # Set initial qpos
        d.qpos[:] = self.qpos_stand.copy()

        # Update root spawn position if provided
        if spawn_pos is not None:
            d.qpos[0] = spawn_pos[0]
            d.qpos[1] = spawn_pos[1]
            # Maintain nominal pelvis standing elevation (0.79m) above terrain
            d.qpos[2] = spawn_pos[2] + self.qpos_stand[2]
        else:
            d.qpos[0:3] = self.qpos_stand[0:3]

        # Apply initial yaw rotation quaternion: [cos(yaw/2), 0, 0, sin(yaw/2)]
        half_yaw = spawn_yaw * 0.5
        d.qpos[3] = np.cos(half_yaw)
        d.qpos[4] = 0.0
        d.qpos[5] = 0.0
        d.qpos[6] = np.sin(half_yaw)

        # Zero velocities and controls
        d.qvel[:] = 0.0
        d.ctrl[:] = self.ctrl_stand.copy()

        # Forward kinematics
        mujoco.mj_forward(self.model, d)

        # Update command
        if command is not None:
            self.commands[env_idx] = command

    def reset(
        self,
        env_ids: Optional[Sequence[int]] = None,
        env_instance: Optional[UnifiedG1TerrainEnv] = None,
    ) -> np.ndarray:
        """Resets specified environments and returns initial 58-dimensional raw observations.

        Args:
            env_ids: Indices of environments to reset (None -> all).
            env_instance: Optional UnifiedG1TerrainEnv to sample safe terrain spawns & commands.

        Returns:
            Initial raw observations of shape (len(env_ids), 58).
        """
        targets = range(self.num_envs) if env_ids is None else env_ids

        spawn_positions = None
        spawn_headings = None
        if env_instance is not None:
            spawn_positions, spawn_headings = env_instance.sample_spawn_positions(len(targets))

        for i, env_idx in enumerate(targets):
            s_pos = spawn_positions[i] if spawn_positions is not None else None
            s_yaw = spawn_headings[i] if spawn_headings is not None else 0.0
            cmd = None
            if env_instance is not None:
                cmd = np.array(env_instance.sample_velocity_command(), dtype=np.float32)

            self.reset_single_env(env_idx, spawn_pos=s_pos, spawn_yaw=s_yaw, command=cmd)

        return self.get_observations(targets)

    def get_single_observation(self, env_idx: int) -> np.ndarray:
        """Assembles the approved 58-dimensional observation vector for a single environment.

        Components:
            0:3   - Base angular velocity (body frame, rad/s)
            3:6   - Projected gravity vector (body frame)
            6:9   - Target velocity commands (vx_cmd, vy_cmd, wz_cmd)
            9:12  - Base linear velocity (body frame, m/s)
            12:35 - Joint position error: q - q_default (23 controlled joints)
            35:58 - Joint velocity: qdot (23 controlled joints)
        """
        d = self.data_list[env_idx]

        # 1. Rotation matrix from body to world (3x3)
        # Pelvis rotation matrix
        r_mat = d.xmat[self.pelvis_body_id].reshape(3, 3)

        # 2. Base angular velocity in local pelvis frame: omega_local = R^T * omega_world
        omega_world = d.qvel[3:6]
        omega_local = r_mat.T @ omega_world

        # 3. Projected gravity vector in local pelvis frame: g_local = R^T * [0, 0, -1]
        gravity_world = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        proj_gravity = r_mat.T @ gravity_world

        # 4. Command velocities (3)
        cmd = self.commands[env_idx]

        # 5. Base linear velocity in local pelvis frame: v_local = R^T * v_world
        v_world = d.qvel[0:3]
        v_local = r_mat.T @ v_world

        # 6. Joint position errors (23) and velocities (23)
        all_q = d.qpos[7:]
        all_v = d.qvel[6:]

        q_controlled = all_q[list(CONTROLLED_ACTUATOR_INDICES)]
        v_controlled = all_v[list(CONTROLLED_ACTUATOR_INDICES)]
        joint_pos_error = q_controlled - self.q_default_23

        obs = np.concatenate([
            omega_local.astype(np.float32),      # 3
            proj_gravity.astype(np.float32),     # 3
            cmd.astype(np.float32),              # 3
            v_local.astype(np.float32),          # 3
            joint_pos_error.astype(np.float32),  # 23
            v_controlled.astype(np.float32),     # 23
        ], axis=0)

        return obs

    def get_observations(self, env_ids: Optional[Sequence[int]] = None) -> np.ndarray:
        """Returns stacked 58-dimensional observations for specified environments."""
        targets = range(self.num_envs) if env_ids is None else env_ids
        obs_list = [self.get_single_observation(idx) for idx in targets]
        return np.stack(obs_list, axis=0).astype(np.float32)

    def step(
        self,
        actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Advances physics across all environments for 1 control timestep (10 substeps).

        Args:
            actions: Policy action offsets of shape (num_envs, 23).

        Returns:
            raw_obs: Shape (num_envs, 58).
            rewards: Shape (num_envs,).
            dones: Shape (num_envs,).
            info: Diagnostics dictionary.
        """
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.num_envs, 23):
            raise ValueError(
                f"Expected actions of shape ({self.num_envs}, 23), got {actions.shape}"
            )

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)

        for env_idx in range(self.num_envs):
            d = self.data_list[env_idx]
            act = actions[env_idx]

            # 1. Map 23 policy actions to full 29 actuators
            ctrl_target = self.ctrl_stand.copy()

            # Controlled joints: target = nominal + action_scale * action
            controlled_targets = self.q_default_23 + self.action_scale * act
            # Clamp to physical joint limits
            controlled_targets = np.clip(
                controlled_targets,
                self.joint_limits_23[:, 0],
                self.joint_limits_23[:, 1],
            )

            for local_i, global_i in enumerate(CONTROLLED_ACTUATOR_INDICES):
                ctrl_target[global_i] = controlled_targets[local_i]

            # Excluded wrist joints: explicitly held at nominal angle (0.0)
            for wrist_i in EXCLUDED_WRIST_INDICES:
                ctrl_target[wrist_i] = 0.0

            d.ctrl[:] = ctrl_target

            # 2. Advance simulation for N substeps (10 x 0.002s = 0.02s)
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, d)

            # 3. Check fall and tilt termination conditions
            pelvis_z = float(d.xpos[self.pelvis_body_id, 2])
            r_mat = d.xmat[self.pelvis_body_id].reshape(3, 3)
            proj_gz = float(r_mat[2, 2])  # Dot product of pelvis z-axis with world z-axis

            has_fallen = pelvis_z < self.fall_height_threshold
            has_tilted = proj_gz < self.tilt_gravity_threshold
            is_done = has_fallen or has_tilted
            dones[env_idx] = is_done

            # 4. Compute locomotion reward
            # Tracking reward for linear velocity (vx, vy) and yaw velocity (wz)
            v_world = d.qvel[0:3]
            v_local = r_mat.T @ v_world
            omega_local = r_mat.T @ d.qvel[3:6]
            cmd = self.commands[env_idx]

            lin_vel_error = (v_local[0] - cmd[0]) ** 2 + (v_local[1] - cmd[1]) ** 2
            ang_vel_error = (omega_local[2] - cmd[2]) ** 2
            r_22 = float(r_mat[2, 2])

            if self.reward_mode in ("f1", "experiment_c"):
                # Formulation 1 (Approved Experiment C reward):
                # exp(-||v_xy_local - v_xy_cmd||^2 / 0.10) + 0.5 * exp(-(wz_local - wz_cmd)^2 / 0.10)
                r_track_lin = np.exp(-lin_vel_error / 0.10)
                r_track_ang = 0.5 * np.exp(-ang_vel_error / 0.10)
                # Continuous upright gate: clip((R_22 - 0.50) / 0.50, 0.0, 1.0)
                u_t = float(np.clip((r_22 - 0.50) / 0.50, 0.0, 1.0))
                # Alive bonus: 0.10 if not done else 0.0
                r_alive = 0.10 if not is_done else 0.0
                # Action penalty: -0.001 * sum(a_i^2)
                r_action_penalty = -0.001 * float(np.sum(np.square(act)))

                rewards[env_idx] = float((r_track_lin + r_track_ang) * u_t + r_alive + r_action_penalty)
            else:
                # Existing baseline reward
                r_tracking = np.exp(-lin_vel_error / 0.25) + 0.5 * np.exp(-ang_vel_error / 0.25)
                r_alive = 0.5 if not is_done else 0.0
                r_upright = 0.5 * max(0.0, r_22)
                r_action_penalty = -0.01 * float(np.sum(np.square(act)))

                rewards[env_idx] = float(r_tracking + r_alive + r_upright + r_action_penalty)

        raw_obs = self.get_observations()

        info: Dict[str, Any] = {
            "commands": self.commands.copy(),
        }

        return raw_obs, rewards, dones, info


# ---------------------------------------------------------------------------
# Integration Helper for UnifiedG1EnvAdapter
# ---------------------------------------------------------------------------

def create_physics_transition_fn(
    physics_adapter: MuJoCoG1PhysicsAdapter,
):
    """Creates a transition_fn compatible with UnifiedG1EnvAdapter.

    Signature:
        transition_fn(env: UnifiedG1TerrainEnv, actions: np.ndarray)
            -> (raw_obs, rewards, dones, info)
    """
    def transition_fn(env: UnifiedG1TerrainEnv, actions: np.ndarray):
        return physics_adapter.step(actions)

    return transition_fn
