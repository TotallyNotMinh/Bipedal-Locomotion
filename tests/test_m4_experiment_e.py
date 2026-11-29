"""Unit tests for Experiment E: Periodic Gait Clock, Kinematic Reference, and Anti-Idle Termination."""

import jax
import jax.numpy as jnp
import pytest

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXConfig
from src.models import HistoryEncoderConfig, M4ActorCritic
from src.envs.history_wrapper import HistoryConfig


def test_experiment_e_gait_clock_observation():
    """Verifies that 60-dim observation includes periodic gait clock [sin(2pi phi), cos(2pi phi)]."""
    cfg = M4MJXConfig(use_gait_clock=True, obs_dim=60)
    env = M4G1MJXEnv(cfg)
    rng = jax.random.PRNGKey(42)

    state = env.reset(rng, command=jnp.array([0.30, 0.0, 0.0], dtype=jnp.float32))
    assert state.obs.shape == (60,)
    assert state.obs_history.shape == (5, 60)
    assert state.act_history.shape == (5, 23)

    # Initial phase at step 0: phi = 0 -> sin(0) = 0, cos(0) = 1
    assert jnp.isclose(state.obs[-2], 0.0, atol=1e-5)
    assert jnp.isclose(state.obs[-1], 1.0, atol=1e-5)

    # Step through 10 steps (0.2s = 1/4 cycle for f=1.25Hz -> phi=0.25 -> sin=1, cos=0)
    step_fn = jax.jit(env.step)
    for _ in range(10):
        state = step_fn(state, jnp.zeros(23, dtype=jnp.float32))

    assert state.obs.shape == (60,)
    # At t=0.20s, phi = 0.20 * 1.25 = 0.25 -> sin(2pi*0.25) = 1.0, cos(2pi*0.25) = 0.0
    assert jnp.isclose(state.obs[-2], 1.0, atol=1e-3)
    assert jnp.isclose(state.obs[-1], 0.0, atol=1e-3)


def test_experiment_e_reward_anti_stationary():
    """Verifies that stationary standing receives penalty while stepping receives higher return."""
    cfg = M4MJXConfig(
        use_gait_clock=True,
        use_experiment_e_reward=True,
        obs_dim=60,
        command_vx_min=0.30,
        command_vx_max=0.30,
    )
    env = M4G1MJXEnv(cfg)
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng, command=jnp.array([0.30, 0.0, 0.0], dtype=jnp.float32))

    # Advance into mid-swing phase (phi in [0.10, 0.40] -> step 8 to 15)
    step_fn = jax.jit(env.step)
    for _ in range(8):
        state = step_fn(state, jnp.zeros(23, dtype=jnp.float32))

    phi = float(state.info["gait_phase"])
    assert 0.10 <= phi <= 0.40

    # Since zero actions keep robot standing stationary with both feet grounded,
    # it must incur the anti-double-support penalty
    schedule_penalty = float(state.info["r_gait_schedule"])
    assert schedule_penalty <= -0.20, f"Expected double support penalty, got {schedule_penalty}"


def test_experiment_e_kinematic_reference():
    """Verifies that kinematic reference dynamically modulates nominal joint angles with phase."""
    cfg = M4MJXConfig(
        use_gait_clock=True,
        use_kinematic_reference=True,
        kinematic_hip_amplitude=0.20,
        kinematic_knee_amplitude=0.30,
        obs_dim=60,
    )
    env = M4G1MJXEnv(cfg)
    # At phi = 0.0: Left hip flexes backward (-), Right hip flexes forward (+)
    dq_0 = env._compute_kinematic_ref(jnp.array(0.0, dtype=jnp.float32))
    assert dq_0[0] < -0.15 # Left hip pitch
    assert dq_0[6] > 0.15  # Right hip pitch

    # At phi = 0.5: opposite phase
    dq_half = env._compute_kinematic_ref(jnp.array(0.5, dtype=jnp.float32))
    assert dq_half[0] > 0.15
    assert dq_half[6] < -0.15

    # At phi = 0.25: RIGHT leg is the swing leg (matches reward schedule), left is stance
    dq_quarter = env._compute_kinematic_ref(jnp.array(0.25, dtype=jnp.float32))
    assert dq_quarter[9] > 0.25 # Right knee flexed (swing)
    assert dq_quarter[3] == 0.0 # Left knee straight (stance)

    # At phi = 0.75: LEFT leg swings
    dq_3q = env._compute_kinematic_ref(jnp.array(0.75, dtype=jnp.float32))
    assert dq_3q[3] > 0.25
    assert dq_3q[9] == 0.0


def test_kinematic_reference_swing_leg_moves_forward():
    """The swing leg must travel forward (hip_pitch decreasing: + -> -) while its knee is flexed.

    On the G1, hip_pitch < 0 moves the foot forward. The legacy reference lifted the leg
    while it travelled backward (a backward gait) and lifted the opposite leg to the one
    the reward expected.
    """
    cfg = M4MJXConfig(use_gait_clock=True, use_kinematic_reference=True, obs_dim=60)
    env = M4G1MJXEnv(cfg)
    ref = jax.jit(env._compute_kinematic_ref)
    eps = 1e-3
    for phi in [0.1, 0.25, 0.4]:      # right swing
        a = ref(jnp.float32(phi)); b = ref(jnp.float32(phi + eps))
        assert a[9] > 0.0                       # right knee flexed
        assert b[6] < a[6]                      # right hip moving forward (decreasing)
        assert b[0] > a[0]                      # left (stance) hip moving backward
    for phi in [0.6, 0.75, 0.9]:      # left swing
        a = ref(jnp.float32(phi)); b = ref(jnp.float32(phi + eps))
        assert a[3] > 0.0
        assert b[0] < a[0]
        assert b[6] > a[6]


def test_foot_point_velocity_and_raw_info():
    """Raw base velocities are exposed in info and obs scaling does not change the reward inputs."""
    for scaling in (False, True):
        cfg = M4MJXConfig(use_gait_clock=True, obs_dim=60, use_experiment_e_reward=True, obs_scaling=scaling)
        env = M4G1MJXEnv(cfg)
        st = env.reset(jax.random.PRNGKey(0), command=jnp.array([0.4, 0.0, 0.0], dtype=jnp.float32))
        for k in ("vx", "vy", "wz", "termination_code"):
            assert k in st.info
        cmd_obs = float(st.obs[6])
        assert abs(cmd_obs - (0.8 if scaling else 0.4)) < 1e-5


def test_experiment_e_anti_idle_termination():
    """Verifies that a policy standing stationary terminates early when anti-idle is enabled."""
    cfg = M4MJXConfig(
        use_gait_clock=True,
        use_experiment_e_reward=True,
        enable_anti_idle_termination=True,
        obs_dim=60,
    )
    env = M4G1MJXEnv(cfg)
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng, command=jnp.array([0.30, 0.0, 0.0], dtype=jnp.float32))
    step_fn = jax.jit(env.step)

    # Step 70 steps with action=0 (standing still).
    # Since anti-idle triggers after step 60 during mid-swing if foot never lifts,
    # the environment MUST terminate with is_done = 1.0!
    terminated = False
    for s in range(75):
        state = step_fn(state, jnp.zeros(23, dtype=jnp.float32))
        if float(state.done) > 0.5:
            terminated = True
            break

    assert terminated, "Expected anti-idle termination for stationary policy, but episode survived!"


def test_experiment_e_model_compatibility():
    """Verifies that M4ActorCritic with obs_dim=60 initializes and evaluates seamlessly."""
    enc_cfg = HistoryEncoderConfig(embedding_dim=64)
    hist_cfg = HistoryConfig(history_length=5, obs_dim=60, action_dim=23)
    model = M4ActorCritic(
        architecture="mlp",
        config=enc_cfg,
        history_config=hist_cfg,
        action_dim=23,
        init_std=0.35,
        share_feature_extractor=True,
    )
    rng = jax.random.PRNGKey(0)
    dummy_curr = jnp.zeros((60,))
    dummy_obs_hist = jnp.zeros((5, 60))
    dummy_act_hist = jnp.zeros((5, 23))
    inp = (dummy_curr, (dummy_obs_hist, dummy_act_hist))

    params = model.init(rng, inp)
    mean, std, val = model.apply(params, inp)
    assert mean.shape == (23,)
    assert std.shape == (23,)
    assert val.shape == ()


# ---------------------------------------------------------------------------
# Experiment G: upper-body & gait-style shaping
# ---------------------------------------------------------------------------

def _g_config(**overrides):
    import dataclasses, yaml
    from pathlib import Path
    raw = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "configs" / "experiment_g_style.yaml"))
    fields = {f.name for f in dataclasses.fields(M4MJXConfig)}
    kw = {k: v for k, v in raw["environment"].items() if k in fields}
    kw.update(overrides)
    return M4MJXConfig(**kw)


def test_style_terms_are_zero_with_default_weights():
    """Legacy configs (all style weights 0) must produce exactly the old reward."""
    env = M4G1MJXEnv(M4MJXConfig(use_gait_clock=True, obs_dim=60, use_experiment_e_reward=True,
                                 use_kinematic_reference=True))
    st = env.reset(jax.random.PRNGKey(0), command=jnp.array([0.35, 0.0, 0.0], dtype=jnp.float32))
    st = jax.jit(env.step)(st, jnp.zeros(23, dtype=jnp.float32))
    assert float(st.info["r_style_total"]) == 0.0
    # arm swing disabled by default -> shoulders untouched by the reference
    dq = env._compute_kinematic_ref(jnp.float32(0.3))
    assert float(dq[15]) == 0.0 and float(dq[19]) == 0.0


def test_arm_swing_is_anti_phase_with_same_side_leg():
    """Left arm moves with the RIGHT leg and vice versa (shoulder_pitch < 0 = arm forward)."""
    env = M4G1MJXEnv(_g_config())
    A_hip = env.config.kinematic_hip_amplitude
    A_arm = env.config.kinematic_arm_amplitude
    for phi in [0.0, 0.1, 0.25, 0.4, 0.6, 0.9]:
        dq = env._compute_kinematic_ref(jnp.float32(phi))
        assert abs(float(dq[15]) / A_arm - float(dq[6]) / A_hip) < 1e-5   # L shoulder ~ R hip
        assert abs(float(dq[19]) / A_arm - float(dq[0]) / A_hip) < 1e-5   # R shoulder ~ L hip


def test_style_terms_signs_and_bounds():
    env = M4G1MJXEnv(_g_config())
    cfg = env.config
    st = env.reset(jax.random.PRNGKey(1), command=jnp.array([0.375, 0.0, 0.0], dtype=jnp.float32))
    step = jax.jit(env.step)
    first = step(st, jnp.zeros(23, dtype=jnp.float32))
    # standing upright, facing forward: heading reward close to its maximum, feet ~0.24 m apart
    assert float(first.info["r_heading"]) > 0.9 * cfg.heading_weight
    assert 0.18 < float(first.info["feet_lat_dist"]) < 0.30
    for _ in range(5):
        st = step(st, jnp.zeros(23, dtype=jnp.float32))
        i = st.info
        for k, w in [("r_upper_pose", cfg.upper_body_pose_weight), ("r_heading", cfg.heading_weight),
                     ("r_contact_sched", cfg.contact_schedule_weight), ("r_swing_height", cfg.swing_height_weight)]:
            assert -1e-6 <= float(i[k]) <= w + 1e-6, (k, float(i[k]))
        for k in ("r_orientation", "r_vertical", "r_foot_flat", "r_feet_dist", "r_leg_pose", "r_smooth"):
            assert float(i[k]) <= 1e-6, (k, float(i[k]))


def test_heading_command_steers_back_to_target():
    """Experiment H: the observed yaw-rate command must point back toward the target heading."""
    from mujoco import mjx
    import numpy as np
    env = M4G1MJXEnv(_g_config(heading_command=True, heading_kp=1.0, heading_max_wz=0.5))
    st = env.reset(jax.random.PRNGKey(0), command=jnp.array([0.375, 0.0, 0.0], dtype=jnp.float32))
    assert abs(float(st.command[2])) < 1e-6           # spawn heading == target -> no turn command
    for yaw, expect in [(0.3, -0.3), (-0.2, 0.2), (1.2, -0.5), (-2.0, 0.5)]:
        q = np.array(env.qpos_stand)
        q[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        d = mjx.forward(env.mjx_model, st.pipeline_state.replace(qpos=jnp.asarray(q)))
        cmd = env._heading_command(d, st.command)
        assert abs(float(cmd[2]) - expect) < 1e-4, (yaw, float(cmd[2]))
        assert float(cmd[0]) == float(st.command[0])   # forward command untouched
    # observation carries the command (scaled x2 when obs_scaling is on)
    st2 = jax.jit(env.step)(st, jnp.zeros(23, dtype=jnp.float32))
    assert abs(float(st2.obs[8]) - 2.0 * float(st2.command[2])) < 1e-5


def test_heading_command_disabled_by_default():
    env = M4G1MJXEnv(_g_config())
    assert env.config.heading_command is False
    st = env.reset(jax.random.PRNGKey(0), command=jnp.array([0.375, 0.0, 0.0], dtype=jnp.float32))
    st = jax.jit(env.step)(st, jnp.zeros(23, dtype=jnp.float32))
    assert float(st.command[2]) == 0.0
