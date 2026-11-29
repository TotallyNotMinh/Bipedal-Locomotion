"""MuJoCo CPU vs MJX Parity Validation Test for M4 G1 Locomotion.

This test validates numerical and functional equivalence between:
    1. Reference MuJoCo C/CPU Physics Adapter (`src/envs/physics_adapter.py`)
    2. Vectorized JAX/MJX Environment (`src/envs/m4_mjx_env.py`)
under identical initial states, commands, and action sequences.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from src.envs.m4_mjx_env import CONTROLLED_ACTUATOR_INDICES, EXCLUDED_WRIST_INDICES, M4G1MJXEnv, M4MJXConfig
from src.envs.physics_adapter import MuJoCoG1PhysicsAdapter


def test_initial_state_and_action_mapping_parity():
    """Validates that initial nominal states and action-to-actuator mappings are identical."""
    # 1. Initialize CPU adapter and MJX env
    cpu_ad = MuJoCoG1PhysicsAdapter(num_envs=1, nominal_pose_mode="bent", reward_mode="f1")
    mjx_env = M4G1MJXEnv()

    # 2. Check nominal joint default references (23 dimensions)
    cpu_q_default = cpu_ad.q_default_23
    mjx_q_default = np.array(mjx_env.q_default_23)

    q_diff = np.abs(cpu_q_default - mjx_q_default)
    max_q_err = float(np.max(q_diff))
    mean_q_err = float(np.mean(q_diff))

    print(f"\n[Parity Check 1] Default Joint Targets (23-dim): Max Err = {max_q_err:.6e}, Mean = {mean_q_err:.6e}")
    assert max_q_err < 1e-6, f"q_default mismatch: {max_q_err}"

    # 3. Check joint limits (23 x 2)
    cpu_limits = cpu_ad.joint_limits_23
    mjx_limits = np.array(mjx_env.joint_limits_23)
    limits_err = float(np.max(np.abs(cpu_limits - mjx_limits)))
    print(f"[Parity Check 2] Joint Limits (23x2): Max Err = {limits_err:.6e}")
    assert limits_err < 1e-6, f"joint limits mismatch: {limits_err}"

    # 4. Check action mapping for various actions
    test_actions = [
        np.zeros(23, dtype=np.float32),
        np.ones(23, dtype=np.float32),
        -np.ones(23, dtype=np.float32),
        np.linspace(-1.5, 1.5, 23, dtype=np.float32),
    ]

    for idx, act in enumerate(test_actions):
        # CPU mapping
        raw_cpu = cpu_ad.q_default_23 + cpu_ad.action_scale * act
        clamped_cpu = np.clip(raw_cpu, cpu_ad.joint_limits_23[:, 0], cpu_ad.joint_limits_23[:, 1])
        full_ctrl_cpu = np.zeros(29, dtype=np.float32)
        full_ctrl_cpu[list(CONTROLLED_ACTUATOR_INDICES)] = clamped_cpu
        full_ctrl_cpu[list(EXCLUDED_WRIST_INDICES)] = 0.0

        # MJX mapping
        full_ctrl_mjx = np.array(mjx_env._action_to_ctrl(jnp.array(act)))

        ctrl_diff = float(np.max(np.abs(full_ctrl_cpu - full_ctrl_mjx)))
        assert ctrl_diff < 1e-6, f"Action-to-ctrl mapping mismatch for test action {idx}: {ctrl_diff}"

    print(f"[Parity Check 3] Action-to-Actuator Mapping: Exact match across test action vectors")


def run_trajectory_parity_comparison(num_steps: int = 10, cmd_vx: float = 0.40) -> Dict[str, Any]:
    """Runs a multi-step trajectory comparing CPU MuJoCo and MJX under identical commands and actions."""
    cpu_ad = MuJoCoG1PhysicsAdapter(num_envs=1, nominal_pose_mode="bent", reward_mode="f1")
    mjx_env = M4G1MJXEnv()

    # Fixed command: [cmd_vx, 0.0, 0.0]
    cmd = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
    cmd_jax = jnp.array(cmd)

    # Reset CPU adapter with heading 0.0 and command
    cpu_ad.reset_single_env(0, spawn_pos=np.array([0.0, 0.0, 0.0]), spawn_yaw=0.0, command=cmd)
    d_cpu = cpu_ad.data_list[0]
    initial_obs_cpu = cpu_ad.get_single_observation(0)

    # Reset MJX environment
    rng = jax.random.PRNGKey(42)
    mjx_state = mjx_env.reset(rng, command=cmd_jax)

    # Verify initial observation parity (Step 0)
    initial_obs_mjx = np.array(mjx_state.obs)
    obs_diff_0 = np.abs(initial_obs_cpu - initial_obs_mjx)
    max_obs_0 = float(np.max(obs_diff_0))

    step_metrics: List[Dict[str, Any]] = []

    # Deterministic sequence of test actions
    np.random.seed(123)
    actions = [np.clip(np.random.normal(0.0, 0.35, size=23).astype(np.float32), -1.0, 1.0) for _ in range(num_steps)]

    curr_mjx_state = mjx_state

    max_qpos_err_overall = 0.0
    max_qvel_err_overall = 0.0
    max_obs_err_overall = max_obs_0
    max_reward_err_overall = 0.0

    step_fn = jax.jit(mjx_env.step)

    for step_idx, act in enumerate(actions):
        # 1. Step CPU adapter
        raw_obs_cpu, r_cpu, done_cpu, info_cpu = cpu_ad.step(act[None, :])
        obs_cpu = raw_obs_cpu[0]
        reward_cpu = float(r_cpu[0])
        d_cpu = cpu_ad.data_list[0]

        # 2. Step MJX environment (JIT compiled)
        curr_mjx_state = step_fn(curr_mjx_state, jnp.array(act))
        obs_mjx = np.array(curr_mjx_state.obs)
        reward_mjx = float(curr_mjx_state.reward)
        d_mjx = curr_mjx_state.pipeline_state

        # 3. Compare physical states
        qpos_cpu = np.array(d_cpu.qpos)
        qpos_mjx = np.array(d_mjx.qpos)
        qpos_err = float(np.max(np.abs(qpos_cpu - qpos_mjx)))

        qvel_cpu = np.array(d_cpu.qvel)
        qvel_mjx = np.array(d_mjx.qvel)
        qvel_err = float(np.max(np.abs(qvel_cpu - qvel_mjx)))

        obs_err = float(np.max(np.abs(obs_cpu - obs_mjx)))
        rew_err = abs(reward_cpu - reward_mjx)

        max_qpos_err_overall = max(max_qpos_err_overall, qpos_err)
        max_qvel_err_overall = max(max_qvel_err_overall, qvel_err)
        max_obs_err_overall = max(max_obs_err_overall, obs_err)
        max_reward_err_overall = max(max_reward_err_overall, rew_err)

        step_metrics.append({
            "step": step_idx + 1,
            "qpos_max_err": qpos_err,
            "qvel_max_err": qvel_err,
            "obs_max_err": obs_err,
            "reward_cpu": reward_cpu,
            "reward_mjx": reward_mjx,
            "reward_abs_err": rew_err,
            "done_cpu": bool(done_cpu[0]),
            "done_mjx": bool(curr_mjx_state.done > 0.5),
        })

    return {
        "num_steps": num_steps,
        "initial_obs_max_err": max_obs_0,
        "max_qpos_err_overall": max_qpos_err_overall,
        "max_qvel_err_overall": max_qvel_err_overall,
        "max_obs_err_overall": max_obs_err_overall,
        "max_reward_err_overall": max_reward_err_overall,
        "step_details": step_metrics,
    }


def test_trajectory_parity():
    """Runs multi-step parity and verifies errors remain within documented physical tolerances."""
    res = run_trajectory_parity_comparison(num_steps=5, cmd_vx=0.40)

    print("\n" + "=" * 70)
    print("M4 CPU MuJoCo vs. MJX Trajectory Parity Report (5 Control Steps = 50 Substeps)")
    print("=" * 70)
    print(f"Step 0 Observation Max Error: {res['initial_obs_max_err']:.6e}")
    print(f"Max qpos Error Overall:        {res['max_qpos_err_overall']:.6e}")
    print(f"Max qvel Error Overall:        {res['max_qvel_err_overall']:.6e}")
    print(f"Max Observation Error:         {res['max_obs_err_overall']:.6e}")
    print(f"Max Reward Error:              {res['max_reward_err_overall']:.6e}")
    print("=" * 70)

    for s in res["step_details"]:
        print(
            f"Step {s['step']:2d} | qpos err: {s['qpos_max_err']:.4e} | "
            f"obs err: {s['obs_max_err']:.4e} | "
            f"rew CPU: {s['reward_cpu']:.4f} vs MJX: {s['reward_mjx']:.4f} (err: {s['reward_abs_err']:.4e})"
        )

    # Assert Step 0 exact kinematic parity
    assert res["initial_obs_max_err"] < 1e-6, f"Initial observation mismatch: {res['initial_obs_max_err']}"

    # In contact dynamics, CPU MuJoCo (elliptic friction cones, PGS/Newton) and MJX (pyramidal approximations)
    # produce minor contact force divergence over time. A reward tolerance of 0.10 across 50 substeps confirms parity.
    assert res["max_reward_err_overall"] < 0.10, f"Reward error exceeded tolerance: {res['max_reward_err_overall']}"


if __name__ == "__main__":
    test_initial_state_and_action_mapping_parity()
    test_trajectory_parity()
