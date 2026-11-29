"""Vectorized JAX/MJX PPO Training Pipeline for M4 Unitree G1 Locomotion.

Fully JAX-compatible, batched, and JIT-compiled for GPU (NVIDIA Tesla T4) acceleration.
Preserves the exact M4 data contract, Convention B history buffer, and PPO semantics.

Revision (Experiment F) — fixes that were preventing locomotion from being learned:
    * The model returns the action standard deviation ``std`` (already exponentiated).
      The previous trainer treated it as ``log_std`` and sampled with ``exp(std)``
      (>= 1.0, i.e. 0.25 rad of noise on every joint that could never shrink) while
      computing log-probs with ``std`` -> PPO ratios were meaningless (clip fraction
      0.7-1.0, KL 0.1-1.5). Sampling and log-probs now use the same ``std``.
    * Rollout collection and the PPO update are compiled end-to-end with ``lax.scan``.
    * Time-limit truncation with value bootstrapping, reward scaling, optional value
      clipping and KL-adaptive learning rate (rsl_rl style).
    * Vectorized, jitted deterministic evaluation.
"""

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.envs.m4_mjx_env import M4G1MJXEnv, M4MJXState
from src.training.symmetry import make_mirror_fns
from src.models import (
    M4ActorCritic,
    gaussian_entropy,
    gaussian_log_prob,
)


@dataclass
class MJXTrainConfig:
    """Configuration for GPU/MJX PPO Training."""
    exp_name: str = "experiment_d_gpu"
    output_dir: str = "results/experiments"
    seed: int = 42

    # Parallelization & Horizon
    num_envs: int = 64
    rollout_length: int = 64
    total_timesteps: int = 262144
    checkpoint_interval: int = 16
    eval_interval: int = 8
    eval_episodes: int = 5
    eval_max_steps: int = 250
    max_episode_steps: int = 0           # 0 disables the time limit (legacy behaviour)
    max_wall_clock_minutes: float = 0.0  # 0 disables the wall-clock budget

    # Model architecture (Strictly M4)
    model_id: str = "M4"
    encoder_architecture: str = "mlp"
    embedding_dim: int = 64
    share_feature_extractor: bool = True
    init_std: float = 0.35
    obs_dim: int = 58
    action_dim: int = 23
    history_length: int = 5

    # PPO hyperparameters
    learning_rate: float = 3.0e-4
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    update_epochs: int = 4
    num_minibatches: int = 4
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    reward_scale: float = 1.0
    clip_value_loss: bool = True
    desired_kl: Optional[float] = None   # e.g. 0.01 enables the adaptive LR schedule
    symmetry_coef: float = 0.0           # >0: mirror-symmetry loss ||mu(s) - M_a mu(M_s s)||^2 (anti-limp)
    symmetry_warmup_iters: int = 0       # ramp the symmetry coefficient 0 -> symmetry_coef over N updates

    # Terrain curriculum (Experiment I; ignored on flat ground)
    terrain_promote_distance: float = 4.0   # m walked in an episode -> next difficulty level
    terrain_demote_distance: float = 1.5    # fell before walking this far -> previous level
    terrain_init_level_max: int = 2         # initial levels drawn uniformly from [0, this]
    # Experiment J: also demote an env whose episode ended (fall OR time-out) after covering less than
    # this fraction of the commanded distance (vx_cmd * elapsed time) -> standing still is not "safe".
    terrain_demote_progress_frac: float = 0.0
    # Experiment K
    terrain_promote_requires_survival: bool = False  # only episodes that reach the time limit are promoted
    eval_terrain_seed: Optional[int] = None   # evaluate on a separate nominal env built with this (unseen) seed
    best_metric: str = "distance"             # "distance" (legacy) or "success" (walking success rate)
    eval_levels: Optional[List[int]] = None # difficulty levels evaluated (default: [0])
    min_learning_rate: float = 1.0e-5
    max_learning_rate: float = 1.0e-3

    # Experiment D Reward Shaping & Commands (kept for backward compatibility)
    command_vx_min: float = 0.25
    command_vx_max: float = 0.45
    torso_roll_weight: float = 0.10
    foot_clearance_weight: float = 0.20
    target_foot_clearance: float = 0.06

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class MJXTransition(NamedTuple):
    """Transition data collected during rollouts."""
    obs: jax.Array              # (num_envs, obs_dim)
    obs_hist: jax.Array         # (num_envs, K, obs_dim)
    act_hist: jax.Array         # (num_envs, K, 23)
    action: jax.Array           # (num_envs, 23)
    reward: jax.Array           # (num_envs,)
    done: jax.Array             # (num_envs,)
    value: jax.Array            # (num_envs,)
    log_prob: jax.Array         # (num_envs,)


class MJXPPOBatch(NamedTuple):
    """Complete batch of transitions for PPO training updates."""
    obs: jax.Array              # (B * H, obs_dim)
    obs_hist: jax.Array         # (B * H, K, obs_dim)
    act_hist: jax.Array         # (B * H, K, 23)
    actions: jax.Array          # (B * H, 23)
    old_log_probs: jax.Array    # (B * H,)
    old_values: jax.Array       # (B * H,)
    advantages: jax.Array       # (B * H,)
    returns: jax.Array          # (B * H,)


def compute_gae(
    rewards: jax.Array,        # (H, B)
    dones: jax.Array,          # (H, B)
    values: jax.Array,         # (H, B)
    last_value: jax.Array,     # (B,)
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[jax.Array, jax.Array]:
    """Computes Generalized Advantage Estimation backwards across the horizon."""
    horizon = rewards.shape[0]

    def _gae_step(carry, t):
        last_gae, next_val = carry
        rew = rewards[t]
        done = dones[t]
        val = values[t]
        not_done = 1.0 - done

        delta = rew + gamma * next_val * not_done - val
        gae = delta + gamma * gae_lambda * not_done * last_gae
        ret = gae + val
        return (gae, val), (gae, ret)

    _, (advantages, returns) = jax.lax.scan(
        _gae_step,
        (jnp.zeros_like(last_value), last_value),
        jnp.arange(horizon - 1, -1, -1),
    )
    # Reverse to restore forward chronological order: (H, B)
    advantages = jnp.flip(advantages, axis=0)
    returns = jnp.flip(returns, axis=0)
    return advantages, returns


def _tree_where(mask: jax.Array, on_true: Any, on_false: Any) -> Any:
    """Per-env select between two batched pytrees (mask shape: (B,))."""
    return jax.tree_util.tree_map(
        lambda a, b: jnp.where(mask.reshape(mask.shape[:1] + (1,) * (a.ndim - 1)), a, b),
        on_true,
        on_false,
    )


class MJXPPOTrainer:
    """High-performance JAX/GPU PPO Trainer for M4 Locomotion."""

    def __init__(
        self,
        config: MJXTrainConfig,
        env: M4G1MJXEnv,
        model: M4ActorCritic,
        init_params: Dict[str, Any],
    ):
        self.config = config
        self.env = env
        self.model = model
        self.params = init_params
        self.learning_rate = float(config.learning_rate)

        # Optimizer with gradient clipping; LR injected so it can be adapted from KL.
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.inject_hyperparams(optax.adam)(learning_rate=config.learning_rate, eps=1e-5),
        )
        self.opt_state = self.optimizer.init(self.params)

        self.vmap_reset = jax.jit(jax.vmap(env.reset))
        self.vmap_step = jax.jit(jax.vmap(env.step))

        # Running per-env episode statistics (for logging only)
        self.ep_return = jnp.zeros(config.num_envs, dtype=jnp.float32)
        self.ep_length = jnp.zeros(config.num_envs, dtype=jnp.float32)

        self.mirror_obs, self.mirror_act = make_mirror_fns(
            env.config.obs_dim, env.scan_shape if getattr(env, "scan_dim", 0) else None)

        self._rollout_jit = jax.jit(self._rollout_impl)
        self._update_jit = jax.jit(self._update_impl)

    # ------------------------------------------------------------------
    # Policy helpers
    # ------------------------------------------------------------------
    def _policy(self, params, obs, obs_hist, act_hist):
        """Returns (mean, std, value). NOTE: the model outputs std, not log_std."""
        mean, std, val = self.model.apply({"params": params}, (obs, (obs_hist, act_hist)))
        return mean, std, val.reshape(mean.shape[:-1])

    def sample_action(
        self,
        params: Dict[str, Any],
        obs: jax.Array,
        obs_hist: jax.Array,
        act_hist: jax.Array,
        rng: jax.Array,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        """Samples actions from the Gaussian policy (same std for sampling and log-prob)."""
        mean, std, val = self._policy(params, obs, obs_hist, act_hist)
        noise = jax.random.normal(rng, shape=mean.shape)
        action = mean + std * noise
        log_prob = gaussian_log_prob(action, mean, std)
        return action, log_prob, val

    # ------------------------------------------------------------------
    # Rollout (fully jitted)
    # ------------------------------------------------------------------
    def _rollout_impl(self, params, state, ep_return, ep_length, rng):
        cfg = self.config
        n = cfg.num_envs

        def _step(carry, _):
            st, ep_ret, ep_len, rng = carry
            rng, act_rng, reset_rng = jax.random.split(rng, 3)

            action, log_prob, val = self.sample_action(
                params, st.obs, st.obs_history, st.act_history, act_rng
            )
            nxt = jax.vmap(self.env.step)(st, action)

            terminated = nxt.done
            if cfg.max_episode_steps and cfg.max_episode_steps > 0:
                truncated = jnp.where(
                    (nxt.step_count >= cfg.max_episode_steps) & (terminated < 0.5), 1.0, 0.0
                )
            else:
                truncated = jnp.zeros_like(terminated)
            reset_flag = jnp.maximum(terminated, truncated)

            # Reward scaling + bootstrap on time-out (V(s_T) approximated by V(s_t)).
            reward = nxt.reward * cfg.reward_scale + cfg.gamma * val * truncated

            # Episode statistics (raw, unscaled rewards)
            ep_ret = ep_ret + nxt.reward
            ep_len = ep_len + 1.0
            finished_ret = ep_ret * reset_flag
            finished_len = ep_len * reset_flag
            ep_ret = ep_ret * (1.0 - reset_flag)
            ep_len = ep_len * (1.0 - reset_flag)

            # Terrain curriculum: move envs that finished an episode up / down one difficulty level.
            dist = nxt.pipeline_state.qpos[:, 0] - nxt.info["spawn_x"]
            n_levels = self.env.config.terrain_levels if self.env.is_terrain else 1
            up = dist > cfg.terrain_promote_distance
            if cfg.terrain_promote_requires_survival:
                up = up & (truncated > 0.5)
            up = up.astype(jnp.int32)
            down = (terminated > 0.5) & (dist < cfg.terrain_demote_distance)
            if cfg.terrain_demote_progress_frac > 0.0:
                expected = st.command[:, 0] * nxt.step_count.astype(jnp.float32) * self.env.config.control_dt
                down = down | ((reset_flag > 0.5) & (dist < cfg.terrain_demote_progress_frac * expected))
            down = down.astype(jnp.int32) * (1 - up)
            # Row = category block * n_levels + level: move only inside the env's own category block.
            cat_base = (nxt.info["level"] // n_levels) * n_levels
            new_level = cat_base + jnp.clip(nxt.info["level"] - cat_base + up - down, 0, n_levels - 1)
            reset_states = jax.vmap(lambda k, l: self.env.reset(k, level=l))(
                jax.random.split(reset_rng, n), new_level)
            new_st = _tree_where(reset_flag > 0.5, reset_states, nxt)

            tr = MJXTransition(
                obs=st.obs,
                obs_hist=st.obs_history,
                act_hist=st.act_history,
                action=action,
                reward=reward,
                done=reset_flag,
                value=val,
                log_prob=log_prob,
            )
            stats = {
                "raw_reward": nxt.reward,
                "terminated": terminated,
                "truncated": truncated,
                "vx": nxt.info["vx"],
                "finished_ret": finished_ret,
                "finished_len": finished_len,
                "r_track_lin": nxt.info["r_track_lin"],
                "r_clearance": nxt.info["r_clearance"],
                "r_swing_fwd": nxt.info["r_swing_fwd"],
                "r_gait_schedule": nxt.info["r_gait_schedule"],
                "action_abs": jnp.mean(jnp.abs(action), axis=-1),
                "r_style_total": nxt.info["r_style_total"],
                "r_upper_pose": nxt.info["r_upper_pose"],
                "r_heading": nxt.info["r_heading"],
                "r_contact_sched": nxt.info["r_contact_sched"],
                "r_swing_height": nxt.info["r_swing_height"],
                "abs_yaw": jnp.abs(nxt.info["yaw"]),
                "upper_body_err": nxt.info["upper_body_err"],
                "level": nxt.info["level"].astype(jnp.float32),
                "progress_gate": nxt.info["progress_gate"],
            }
            return (new_st, ep_ret, ep_len, rng), (tr, stats)

        (state, ep_return, ep_length, rng), (traj, stats) = jax.lax.scan(
            _step, (state, ep_return, ep_length, rng), None, length=cfg.rollout_length
        )

        _, _, last_val = self._policy(params, state.obs, state.obs_history, state.act_history)
        advantages, returns = compute_gae(
            rewards=traj.reward,
            dones=traj.done,
            values=traj.value,
            last_value=last_val,
            gamma=cfg.gamma,
            gae_lambda=cfg.gae_lambda,
        )

        def _flat(x):
            return x.reshape((-1,) + x.shape[2:])

        adv_flat = advantages.reshape(-1)
        adv_norm = (adv_flat - jnp.mean(adv_flat)) / (jnp.std(adv_flat) + 1e-8)
        batch = MJXPPOBatch(
            obs=_flat(traj.obs),
            obs_hist=_flat(traj.obs_hist),
            act_hist=_flat(traj.act_hist),
            actions=_flat(traj.action),
            old_log_probs=traj.log_prob.reshape(-1),
            old_values=traj.value.reshape(-1),
            advantages=adv_norm,
            returns=returns.reshape(-1),
        )

        n_finished = jnp.sum(stats["terminated"]) + jnp.sum(stats["truncated"])
        summary = {
            "rollout/reward_per_step": jnp.mean(stats["raw_reward"]),
            "rollout/termination_rate": jnp.mean(stats["terminated"]),
            "rollout/mean_vx": jnp.mean(stats["vx"]),
            "rollout/episodes_finished": n_finished,
            "rollout/mean_ep_return": jnp.sum(stats["finished_ret"]) / jnp.maximum(n_finished, 1.0),
            "rollout/mean_ep_length": jnp.sum(stats["finished_len"]) / jnp.maximum(n_finished, 1.0),
            "rollout/r_track_lin": jnp.mean(stats["r_track_lin"]),
            "rollout/r_clearance": jnp.mean(stats["r_clearance"]),
            "rollout/r_swing_fwd": jnp.mean(stats["r_swing_fwd"]),
            "rollout/r_gait_schedule": jnp.mean(stats["r_gait_schedule"]),
            "rollout/action_abs": jnp.mean(stats["action_abs"]),
            "rollout/r_style_total": jnp.mean(stats["r_style_total"]),
            "rollout/r_upper_pose": jnp.mean(stats["r_upper_pose"]),
            "rollout/r_heading": jnp.mean(stats["r_heading"]),
            "rollout/r_contact_sched": jnp.mean(stats["r_contact_sched"]),
            "rollout/r_swing_height": jnp.mean(stats["r_swing_height"]),
            "rollout/abs_yaw": jnp.mean(stats["abs_yaw"]),
            "rollout/upper_body_err": jnp.mean(stats["upper_body_err"]),
            "rollout/terrain_level_mean": jnp.mean(jnp.mod(stats["level"], self.env.config.terrain_levels)),
            "rollout/terrain_level_max_frac": jnp.mean(
                (jnp.mod(stats["level"], self.env.config.terrain_levels)
                 >= (self.env.config.terrain_levels - 1)).astype(jnp.float32))
            if self.env.is_terrain else jnp.float32(0.0),
            "rollout/value_mean": jnp.mean(traj.value),
            "rollout/return_mean": jnp.mean(returns),
            "rollout/progress_gate": jnp.mean(stats["progress_gate"]),
        }
        if self.env.is_terrain and len(getattr(self.env, "terrain_cats", [])) > 1:
            L = self.env.config.terrain_levels
            cat_idx = stats["level"] // (L * len(self.env.terrain_seed_list))
            for ci, cname in enumerate(self.env.terrain_cats):
                m = (cat_idx == ci).astype(jnp.float32)
                summary[f"rollout/level_{cname}"] = (
                    jnp.sum(m * jnp.mod(stats["level"], L)) / jnp.maximum(jnp.sum(m), 1.0))
        return state, ep_return, ep_length, batch, rng, summary

    def collect_rollout(
        self,
        state: M4MJXState,
        params: Dict[str, Any],
        rng: jax.Array,
    ) -> Tuple[M4MJXState, MJXPPOBatch, jax.Array]:
        """Collects H steps of simulation rollouts across B environments (jitted)."""
        state, self.ep_return, self.ep_length, batch, rng, summary = self._rollout_jit(
            params, state, self.ep_return, self.ep_length, rng
        )
        self.last_rollout_summary = summary
        return state, batch, rng

    # ------------------------------------------------------------------
    # PPO loss & update
    # ------------------------------------------------------------------
    def ppo_loss(
        self,
        params: Dict[str, Any],
        batch: MJXPPOBatch,
        sym_coef: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, Dict[str, jax.Array]]:
        """Computes clipped PPO actor-critic surrogate loss."""
        mean, std, values = self._policy(params, batch.obs, batch.obs_hist, batch.act_hist)

        # Log prob and entropy (std, NOT log_std)
        curr_log_prob = gaussian_log_prob(batch.actions, mean, std)
        entropy = jnp.mean(gaussian_entropy(std))

        # Actor loss (clipped ratio)
        log_ratio = curr_log_prob - batch.old_log_probs
        ratio = jnp.exp(log_ratio)
        surr1 = ratio * batch.advantages
        surr2 = jnp.clip(ratio, 1.0 - self.config.clip_epsilon, 1.0 + self.config.clip_epsilon) * batch.advantages
        actor_loss = -jnp.mean(jnp.minimum(surr1, surr2))

        # Critic loss
        critic_loss1 = (values - batch.returns) ** 2
        if self.config.clip_value_loss:
            v_clipped = batch.old_values + jnp.clip(
                values - batch.old_values,
                -self.config.clip_epsilon,
                self.config.clip_epsilon,
            )
            critic_loss2 = (v_clipped - batch.returns) ** 2
            critic_loss = 0.5 * jnp.mean(jnp.maximum(critic_loss1, critic_loss2))
        else:
            critic_loss = 0.5 * jnp.mean(critic_loss1)

        total_loss = actor_loss + self.config.value_coef * critic_loss - self.config.entropy_coef * entropy

        # Mirror-symmetry loss: the action for the mirrored state must be the mirrored action.
        if self.config.symmetry_coef > 0.0:
            mean_m, _, _ = self._policy(
                params,
                self.mirror_obs(batch.obs),
                self.mirror_obs(batch.obs_hist),
                self.mirror_act(batch.act_hist),
            )
            sym_loss = jnp.mean(jnp.sum((mean - self.mirror_act(mean_m)) ** 2, axis=-1))
            coef = self.config.symmetry_coef if sym_coef is None else sym_coef
            total_loss = total_loss + coef * sym_loss
        else:
            sym_loss = jnp.array(0.0, dtype=jnp.float32)

        # Diagnostics (k3 KL estimator: unbiased, always >= 0)
        approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
        clip_frac = jnp.mean(jnp.abs(ratio - 1.0) > self.config.clip_epsilon)

        metrics = {
            "total_loss": total_loss,
            "actor_loss": actor_loss,
            "critic_loss": critic_loss,
            "entropy": entropy,
            "approx_kl": approx_kl,
            "clip_fraction": clip_frac,
            "policy_std": jnp.mean(std),
            "symmetry_loss": sym_loss,
        }
        return total_loss, metrics

    def _update_impl(self, params, opt_state, batch: MJXPPOBatch, rng, sym_coef):
        cfg = self.config
        total = batch.obs.shape[0]
        nmb = cfg.num_minibatches
        mb_size = total // nmb
        grad_fn = jax.value_and_grad(self.ppo_loss, has_aux=True)

        def _epoch(carry, key):
            params, opt_state = carry
            perm = jax.random.permutation(key, total)[: nmb * mb_size]
            minibatches = jax.tree_util.tree_map(
                lambda x: x[perm].reshape((nmb, mb_size) + x.shape[1:]), batch
            )

            def _mb_step(carry, mb):
                params, opt_state = carry
                (_, metrics), grads = grad_fn(params, mb, sym_coef)
                updates, opt_state = self.optimizer.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
                return (params, opt_state), metrics

            (params, opt_state), metrics = jax.lax.scan(_mb_step, (params, opt_state), minibatches)
            return (params, opt_state), metrics

        keys = jax.random.split(rng, cfg.update_epochs)
        (params, opt_state), metrics = jax.lax.scan(_epoch, (params, opt_state), keys)
        metrics = jax.tree_util.tree_map(jnp.mean, metrics)
        return params, opt_state, metrics

    def _set_learning_rate(self, lr: float):
        self.learning_rate = float(lr)
        hp = self.opt_state[1].hyperparams
        hp["learning_rate"] = jnp.asarray(self.learning_rate, dtype=jnp.float32)

    def train_step(self, batch: MJXPPOBatch, rng: Optional[jax.Array] = None) -> Dict[str, float]:
        """Executes PPO update epochs with minibatches (single jitted call)."""
        if rng is None:
            rng = jax.random.PRNGKey(np.random.randint(0, 2**31 - 1))
        n_up = getattr(self, "_num_updates", 0)
        self._num_updates = n_up + 1
        ramp = 1.0
        if self.config.symmetry_warmup_iters and self.config.symmetry_warmup_iters > 0:
            ramp = min(1.0, (n_up + 1) / float(self.config.symmetry_warmup_iters))
        sym_coef = jnp.asarray(self.config.symmetry_coef * ramp, dtype=jnp.float32)
        self.params, self.opt_state, metrics = self._update_jit(self.params, self.opt_state, batch, rng, sym_coef)
        out = {k: float(v) for k, v in metrics.items()}
        out["symmetry_coef"] = float(sym_coef)

        # KL-adaptive learning rate (rsl_rl style)
        if self.config.desired_kl is not None and self.config.desired_kl > 0:
            kl = out["approx_kl"]
            lr = self.learning_rate
            if kl > 2.0 * self.config.desired_kl:
                lr = max(self.config.min_learning_rate, lr / 1.5)
            elif 0.0 <= kl < 0.5 * self.config.desired_kl:
                lr = min(self.config.max_learning_rate, lr * 1.5)
            if lr != self.learning_rate:
                self._set_learning_rate(lr)
        out["learning_rate"] = self.learning_rate
        return out


# ----------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------
_TERM_REASONS = {0: "horizon_reached", 1: "fall_height", 2: "excessive_tilt", 3: "anti_idle"}
_EVAL_CACHE: Dict[Any, Any] = {}


def _make_eval_fn(env: M4G1MJXEnv, model: M4ActorCritic, num_episodes: int, max_steps: int):
    key = (id(env), id(model), num_episodes, max_steps)
    if key in _EVAL_CACHE:
        return _EVAL_CACHE[key]

    def run(params, rng, cmd_vx, level):
        keys = jax.random.split(rng, num_episodes)
        cmd = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32) * cmd_vx
        levels = jnp.broadcast_to(level, (num_episodes,))
        st0 = jax.vmap(lambda k, l: env.reset(k, command=cmd, level=l))(keys, levels)
        x0 = st0.pipeline_state.qpos[:, 0]

        def body(carry, _):
            st, alive, steps, code, vx_sum = carry
            mean, _, _ = model.apply({"params": params}, (st.obs, (st.obs_history, st.act_history)))
            nst = jax.vmap(env.step)(st, mean)
            alive_f = alive.astype(jnp.float32)
            steps = steps + alive.astype(jnp.int32)
            vx_sum = vx_sum + nst.info["vx"] * alive_f
            newly_done = alive & (nst.done > 0.5)
            code = jnp.where(newly_done, nst.info["termination_code"], code)
            st = _tree_where(alive, nst, st)  # freeze finished episodes
            alive = alive & (nst.done < 0.5)
            return (st, alive, steps, code, vx_sum), None

        init = (
            st0,
            jnp.ones(num_episodes, dtype=bool),
            jnp.zeros(num_episodes, dtype=jnp.int32),
            jnp.zeros(num_episodes, dtype=jnp.int32),
            jnp.zeros(num_episodes, dtype=jnp.float32),
        )
        (st, alive, steps, code, vx_sum), _ = jax.lax.scan(body, init, None, length=max_steps)
        dist = st.pipeline_state.qpos[:, 0] - x0
        lateral = st.pipeline_state.qpos[:, 1] - st0.pipeline_state.qpos[:, 1]
        return steps, code, vx_sum / jnp.maximum(steps, 1), dist, lateral, st.info["yaw"]

    fn = jax.jit(run)
    _EVAL_CACHE[key] = fn
    return fn


def evaluate_mjx_policy(
    env: M4G1MJXEnv,
    model: M4ActorCritic,
    params: Dict[str, Any],
    num_episodes: int = 5,
    max_steps: int = 250,
    seed: int = 1000,
    command_vx: Optional[float] = None,
    level: int = 0,
) -> Dict[str, Any]:
    """Runs deterministic (mean-action) evaluation of the MJX policy, vectorized over episodes."""
    if command_vx is None:
        command_vx = 0.5 * (env.config.command_vx_min + env.config.command_vx_max)
    fn = _make_eval_fn(env, model, num_episodes, max_steps)
    steps, code, mean_vx, dist, lateral, yaw = jax.device_get(
        fn(params, jax.random.PRNGKey(seed), jnp.float32(command_vx), jnp.int32(level))
    )
    return _summarize_eval(env, command_vx, max_steps, level, steps, code, mean_vx, dist, lateral, yaw)


def evaluate_mjx_levels(env, model, params, levels: List[int], num_episodes: int, max_steps: int,
                        seed: int) -> List[Dict[str, Any]]:
    """Like evaluate_mjx_policy, but all difficulty rows run in one batch (one summary per row)."""
    command_vx = 0.5 * (env.config.command_vx_min + env.config.command_vx_max)
    fn = _make_eval_fn(env, model, num_episodes * len(levels), max_steps)
    res = jax.device_get(fn(params, jax.random.PRNGKey(seed), jnp.float32(command_vx),
                            jnp.repeat(jnp.asarray(levels, dtype=jnp.int32), num_episodes)))
    return [_summarize_eval(env, command_vx, max_steps, lv,
                            *(x[i * num_episodes:(i + 1) * num_episodes] for x in res))
            for i, lv in enumerate(levels)]


def _summarize_eval(env, command_vx, max_steps, level, steps, code, mean_vx, dist, lateral, yaw) -> Dict[str, Any]:
    num_episodes = len(steps)
    dt = env.config.control_dt
    target_dist = command_vx * max_steps * dt

    episodes_data = []
    for i in range(num_episodes):
        reason = _TERM_REASONS.get(int(code[i]), "unknown")
        if int(steps[i]) >= max_steps:
            reason = "horizon_reached"
        episodes_data.append({
            "episode": i + 1,
            "steps": int(steps[i]),
            "duration_s": round(float(steps[i]) * dt, 3),
            "fwd_dist_m": round(float(dist[i]), 4),
            "lateral_drift_m": round(float(lateral[i]), 4),
            "final_yaw_deg": round(float(np.degrees(yaw[i])), 2),
            "mean_fwd_vel_mps": round(float(mean_vx[i]), 4),
            "term_reason": reason,
        })

    durations = [ep["duration_s"] for ep in episodes_data]
    dists = [ep["fwd_dist_m"] for ep in episodes_data]
    falls = sum(1 for ep in episodes_data if ep["term_reason"] != "horizon_reached")
    walking = [
        ep for ep in episodes_data
        if ep["term_reason"] == "horizon_reached" and ep["fwd_dist_m"] >= 0.5 * target_dist
    ]

    return {
        "level": int(level),
        "difficulty": float(env.terrain_level_d[level]) if getattr(env, "is_terrain", False) else 0.0,
        "terrain": env.terrain_row_names[level] if getattr(env, "is_terrain", False) else "flat",
        "command_vx": float(command_vx),
        "mean_steps": float(np.mean(steps)),
        "mean_duration_s": float(np.mean(durations)),
        "max_duration_s": float(np.max(durations)),
        "mean_fwd_dist_m": float(np.mean(dists)),
        "target_dist_m": float(target_dist),
        "mean_fwd_vel_mps": float(np.mean(mean_vx)),
        "mean_abs_lateral_drift_m": float(np.mean(np.abs(lateral))),
        "mean_abs_final_yaw_deg": float(np.mean(np.abs(np.degrees(yaw)))),
        "fall_count": falls,
        "fall_rate": float(falls / num_episodes),
        "walking_success_rate": float(len(walking) / num_episodes),
        "achieved_5s_criterion": any(d >= 5.0 for d in durations),
        "episodes": episodes_data,
    }
