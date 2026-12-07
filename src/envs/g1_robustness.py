"""Strong Push Recovery & Slippery-Floor Domain Randomization for Unitree G1 (MJX).

Implements Hướng 3 (PLAN-1.md Phase 6 alignment):
- Expanded floor/foot friction randomization down to ice-like surfaces (e.g. mu in [0.12, 1.10])
- Stronger, more frequent random velocity impulses (pushes up to 3.8 m/s every 2.5-5.5s)
- Expanded torso payload/mass randomization
- Lightweight JAX-JIT `G1RobustnessWrapper` with post-push upright recovery bonus and
  optional deterministic scripted pushes for side-by-side benchmark/demo videos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class RobustnessConfig:
    """Configuration for strong push recovery and slippery-floor training."""

    enabled: bool = True

    # Strong frequent pushes during training
    push_enabled: bool = True
    push_interval_range: Tuple[float, float] = (2.5, 5.5)   # seconds
    push_magnitude_range: Tuple[float, float] = (0.5, 3.8)  # m/s XY velocity impulse

    # Slippery-to-grippy floor friction range (default Playground is [0.4, 1.0])
    friction_range: Tuple[float, float] = (0.12, 1.10)

    # Extra torso mass perturbation (kg, default Playground is [-1.0, 1.0])
    torso_mass_range: Tuple[float, float] = (-2.0, 3.0)

    # Reward bonus for staying upright & damping body tilt during the 1.5s window after a push
    recovery_bonus_scale: float = 1.2
    recovery_window_steps: int = 75  # 75 @ 50Hz = 1.5s

    # Optional deterministic scripted push for controlled evaluation / demo rendering
    scripted_push_step: Optional[int] = None
    scripted_push_vel_xy: Tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "RobustnessConfig":
        if not data:
            return cls(enabled=False)
        kwargs: Dict[str, Any] = {}
        for f_name in cls.__dataclass_fields__:
            if f_name in data and data[f_name] is not None:
                val = data[f_name]
                if isinstance(val, list):
                    val = tuple(float(x) for x in val)
                kwargs[f_name] = val
        return cls(**kwargs)


def apply_robust_push_config(base_env: Any, cfg: RobustnessConfig) -> None:
    """Updates `base_env._config.push_config` with stronger/more frequent push settings."""
    push_cfg = getattr(getattr(base_env, "_config", None), "push_config", None)
    if push_cfg is None:
        return
    push_cfg.enable = bool(cfg.push_enabled)
    push_cfg.interval_range = [float(cfg.push_interval_range[0]), float(cfg.push_interval_range[1])]
    push_cfg.magnitude_range = [float(cfg.push_magnitude_range[0]), float(cfg.push_magnitude_range[1])]


def apply_fixed_floor_friction(base_env: Any, friction: float) -> None:
    """Sets a fixed floor/foot friction coefficient on both `mj_model` and `mjx_model` (for eval/demo)."""
    from mujoco import mjx

    mj_model = base_env._mj_model
    f_val = float(friction)
    if mj_model.npair >= 2:
        mj_model.pair_friction[0:2, 0:2] = f_val
    base_env._mjx_model = mjx.put_model(mj_model)


def make_robust_domain_randomizer(cfg: RobustnessConfig) -> Callable[..., Any]:
    """Builds a Brax-compatible `randomization_fn(model, rng)` with wide slippery friction & mass DR."""
    import jax

    f_min, f_max = float(cfg.friction_range[0]), float(cfg.friction_range[1])
    m_min, m_max = float(cfg.torso_mass_range[0]), float(cfg.torso_mass_range[1])

    # Torso body id in MuJoCo Playground Unitree G1 XML
    try:
        from mujoco_playground._src.locomotion.g1.randomize import TORSO_BODY_ID
    except Exception:
        TORSO_BODY_ID = 16

    def domain_randomize(model: Any, rng: Any):
        @jax.vmap
        def rand_dynamics(rng):
            # 1. Wide floor/foot friction: includes ice-slippery (0.12-0.35) up to grippy (1.10)
            rng, key = jax.random.split(rng)
            friction = jax.random.uniform(key, minval=f_min, maxval=f_max)
            pair_friction = model.pair_friction.at[0:2, 0:2].set(friction)

            # 2. Joint frictionloss: *U(0.5, 2.0)
            rng, key = jax.random.split(rng)
            frictionloss = model.dof_frictionloss[6:] * jax.random.uniform(
                key, shape=(29,), minval=0.5, maxval=2.0
            )
            dof_frictionloss = model.dof_frictionloss.at[6:].set(frictionloss)

            # 3. Joint armature: *U(1.0, 1.05)
            rng, key = jax.random.split(rng)
            armature = model.dof_armature[6:] * jax.random.uniform(
                key, shape=(29,), minval=1.0, maxval=1.05
            )
            dof_armature = model.dof_armature.at[6:].set(armature)

            # 4. Link masses: *U(0.9, 1.1)
            rng, key = jax.random.split(rng)
            dmass = jax.random.uniform(key, shape=(model.nbody,), minval=0.9, maxval=1.1)
            body_mass = model.body_mass.at[:].set(model.body_mass * dmass)

            # 5. Torso payload/mass perturbation: +U(m_min, m_max)
            rng, key = jax.random.split(rng)
            torso_dmass = jax.random.uniform(key, minval=m_min, maxval=m_max)
            body_mass = body_mass.at[TORSO_BODY_ID].set(
                body_mass[TORSO_BODY_ID] + torso_dmass
            )

            # 6. Initial joint pose jitter: +U(-0.05, 0.05)
            rng, key = jax.random.split(rng)
            qpos0 = model.qpos0
            qpos0 = qpos0.at[7:].set(
                qpos0[7:] + jax.random.uniform(key, shape=(29,), minval=-0.05, maxval=0.05)
            )

            return pair_friction, dof_frictionloss, dof_armature, body_mass, qpos0

        pair_friction, frictionloss, armature, body_mass, qpos0 = rand_dynamics(rng)

        in_axes = jax.tree_util.tree_map(lambda x: None, model)
        in_axes = in_axes.tree_replace({
            "pair_friction": 0,
            "dof_frictionloss": 0,
            "dof_armature": 0,
            "body_mass": 0,
            "qpos0": 0,
        })

        model = model.tree_replace({
            "pair_friction": pair_friction,
            "dof_frictionloss": frictionloss,
            "dof_armature": armature,
            "body_mass": body_mass,
            "qpos0": qpos0,
        })
        return model, in_axes

    return domain_randomize


class G1RobustnessWrapper:
    """JAX-JIT wrapper adding post-push recovery reward and optional scripted pushes."""

    def __init__(self, base_env: Any, config: Optional[RobustnessConfig] = None):
        self._env = base_env
        self.rob_cfg = config or RobustnessConfig()
        self._dt = float(getattr(base_env, "dt", 0.02))
        apply_robust_push_config(base_env, self.rob_cfg)

    @property
    def observation_size(self) -> Any:
        return self._env.observation_size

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

    def reset(self, rng: Any) -> Any:
        import jax.numpy as jp

        state = self._env.reset(rng)
        new_info = dict(state.info)
        new_info["rob_step"] = jp.int32(0)
        new_info["steps_since_push"] = jp.int32(9999)

        new_metrics = dict(state.metrics)
        new_metrics["reward/push_recovery"] = jp.float32(0.0)
        return state.replace(info=new_info, metrics=new_metrics)

    def step(self, state: Any, action: Any) -> Any:
        import jax.numpy as jp

        rob_step = state.info.get("rob_step", jp.int32(0)) + 1
        steps_since_push = state.info.get("steps_since_push", jp.int32(9999)) + 1

        # Optional deterministic scripted push (used for reproducible comparison demos)
        scripted_triggered = jp.bool_(False)
        if self.rob_cfg.scripted_push_step is not None:
            scripted_triggered = rob_step == jp.int32(self.rob_cfg.scripted_push_step)
            push_xy = jp.array(self.rob_cfg.scripted_push_vel_xy, dtype=jp.float32)
            qvel = state.data.qvel
            new_qvel = jp.where(scripted_triggered, qvel.at[:2].set(qvel[:2] + push_xy), qvel)
            state = state.replace(data=state.data.replace(qvel=new_qvel))

        next_state = self._env.step(state, action)

        # Detect whether a random or scripted push occurred on this step
        env_push = next_state.info.get("push", jp.zeros(2, dtype=jp.float32))
        push_occurred = (jp.linalg.norm(env_push) > 1e-4) | scripted_triggered
        steps_since_push = jp.where(push_occurred, jp.int32(0), steps_since_push)

        # Post-push recovery bonus: reward staying upright & damping roll/pitch angular velocity
        in_recovery = (steps_since_push < jp.int32(self.rob_cfg.recovery_window_steps)).astype(jp.float32)
        not_fallen = (1.0 - next_state.done).astype(jp.float32)
        ang_vel_xy = next_state.data.qvel[3:5]
        upright_stability = jp.exp(-jp.sum(jp.square(ang_vel_xy)) / 2.0)
        r_recovery = self.rob_cfg.recovery_bonus_scale * in_recovery * not_fallen * upright_stability

        new_info = dict(next_state.info)
        new_info["rob_step"] = rob_step
        new_info["steps_since_push"] = steps_since_push

        new_metrics = dict(next_state.metrics)
        new_metrics["reward/push_recovery"] = r_recovery

        return next_state.replace(
            reward=next_state.reward + r_recovery * self._dt,
            info=new_info,
            metrics=new_metrics,
        )
