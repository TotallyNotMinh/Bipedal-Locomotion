"""Left/right mirror symmetry for the Unitree G1 M4 policy (sagittal-plane reflection, y -> -y).

Used for a mirror-symmetry loss in PPO (Yu, Turk & Liu, "Learning Symmetric and Low-Energy Locomotion",
SIGGRAPH 2018): the policy is penalised when  mu(s) != M_a( mu( M_s(s) ) ).  A symmetric task + a
symmetric policy removes limping (unequal left/right step lengths) and the yaw drift it causes.

Mirror of the 23 controlled joints (order of CONTROLLED_ACTUATOR_INDICES):
    0-5   left leg  [hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll]
    6-11  right leg
    12-14 waist     [yaw, roll, pitch]
    15-18 left arm  [shoulder_pitch, shoulder_roll, shoulder_yaw, elbow]
    19-22 right arm
Left and right are swapped; joints rotating about x (roll) or z (yaw) change sign, joints rotating
about y (pitch, knee, elbow) keep their sign.

Observation (58 + optional 2-D gait clock):
    [omega(3), proj_gravity(3), command(3), v_local(3), dq(23), qdot(23), (sin 2pi phi, cos 2pi phi)]
    omega -> (-wx, wy, -wz) (axial vector), gravity -> (gx, -gy, gz), command -> (vx, -vy, -wz),
    v_local -> (vx, -vy, vz), joints as above, gait clock -> phase + 1/2 -> (-sin, -cos)
    (the mirrored robot is half a gait cycle later: the other leg is swinging).

The mapping is validated physically in tests/test_symmetry.py (mirrored MuJoCo state -> mirrored obs).
"""

from typing import Optional, Tuple

import jax.numpy as jnp
import numpy as np

_LEG_SIGN = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0]
_ARM_SIGN = [1.0, -1.0, -1.0, 1.0]

JOINT_PERM = np.array(
    list(range(6, 12)) + list(range(0, 6)) + [12, 13, 14] + list(range(19, 23)) + list(range(15, 19)),
    dtype=np.int32,
)
JOINT_SIGN = np.array(_LEG_SIGN + _LEG_SIGN + [-1.0, -1.0, 1.0] + _ARM_SIGN + _ARM_SIGN, dtype=np.float32)


def obs_mirror_spec(obs_dim: int, scan_shape: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(perm, sign) such that mirrored_obs = obs[..., perm] * sign.

    scan_shape = (nx, ny): an x-major height scan of nx * ny points appended after the proprioceptive
    part (Experiment J). Mirroring y -> -y reverses the y index; heights keep their sign.
    """
    n_scan = 0 if not scan_shape else int(scan_shape[0] * scan_shape[1])
    base = obs_dim - n_scan
    assert base in (58, 60), (obs_dim, scan_shape)
    obs_dim = base
    perm = list(range(12))
    sign = [-1.0, 1.0, -1.0,      # omega
            1.0, -1.0, 1.0,       # projected gravity
            1.0, -1.0, -1.0,      # command (vx, vy, wz)
            1.0, -1.0, 1.0]       # v_local
    perm += list(12 + JOINT_PERM) + list(35 + JOINT_PERM)
    sign += list(JOINT_SIGN) + list(JOINT_SIGN)
    if obs_dim == 60:
        perm += [58, 59]
        sign += [-1.0, -1.0]
    if n_scan:
        nx, ny = scan_shape
        perm += [base + ix * ny + (ny - 1 - iy) for ix in range(nx) for iy in range(ny)]
        sign += [1.0] * n_scan
    return np.array(perm, dtype=np.int32), np.array(sign, dtype=np.float32)


def make_mirror_fns(obs_dim: int, scan_shape: Optional[Tuple[int, int]] = None):
    """Returns (mirror_obs, mirror_act), both acting on the last axis (work for histories too)."""
    o_perm, o_sign = obs_mirror_spec(obs_dim, scan_shape)
    o_perm, o_sign = jnp.asarray(o_perm), jnp.asarray(o_sign)
    a_perm, a_sign = jnp.asarray(JOINT_PERM), jnp.asarray(JOINT_SIGN)

    def mirror_obs(x):
        return x[..., o_perm] * o_sign

    def mirror_act(a):
        return a[..., a_perm] * a_sign

    return mirror_obs, mirror_act
