"""Proximal Policy Optimization (PPO) Training Algorithm for M4 Locomotion.

This module implements the PPO training algorithm for continuous control on the Unitree G1:
    - Clipped surrogate policy objective L_clip.
    - Mean-squared error value function loss L_value.
    - Differential entropy bonus L_entropy.
    - End-to-end gradient propagation through the M4FeatureExtractor (re-encoding raw histories).
    - Advantage normalization and global gradient clipping via Optax.
    - Full JIT-compilation support for minibatch updates.
    - Direct parameter synchronization with M4PolicyAdapter without stale weight lag.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union
import numpy as np
import jax
import jax.numpy as jnp
import optax

from src.training.rollout_buffer import RolloutBatch

if TYPE_CHECKING:
    from src.models.m4_actor_critic import M4ActorCritic, M4PolicyAdapter


# ---------------------------------------------------------------------------
# 1. PPO Configuration
# ---------------------------------------------------------------------------

@dataclass
class PPOConfig:
    """Hyperparameters for PPO optimization.

    Uses conservative, documented defaults for continuous bipedal locomotion.
    """

    learning_rate: float = 3e-4
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    update_epochs: int = 4
    num_minibatches: int = 4
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    target_kl: Optional[float] = None
    anneal_lr: bool = False


@dataclass
class PPOMetrics:
    """Recorded metrics from a PPO training update."""

    policy_loss: float
    value_loss: float
    entropy: float
    total_loss: float
    approximate_kl: float
    clip_fraction: float
    gradient_norm: float
    explained_variance: float
    learning_rate: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "policy_loss": self.policy_loss,
            "value_loss": self.value_loss,
            "entropy": self.entropy,
            "total_loss": self.total_loss,
            "approximate_kl": self.approximate_kl,
            "clip_fraction": self.clip_fraction,
            "gradient_norm": self.gradient_norm,
            "explained_variance": self.explained_variance,
            "learning_rate": self.learning_rate,
        }


# ---------------------------------------------------------------------------
# 2. PPO Loss Calculation Functions
# ---------------------------------------------------------------------------

def compute_ppo_losses(
    model: Any,
    params: Any,
    policy_obs: Tuple[jax.Array, Tuple[jax.Array, jax.Array]],
    actions: jax.Array,
    old_log_probs: jax.Array,
    advantages: jax.Array,
    returns: jax.Array,
    clip_epsilon: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
) -> Tuple[jax.Array, Dict[str, jax.Array]]:
    """Calculates clipped surrogate, value, and entropy losses for a minibatch.

    Args:
        model: M4ActorCritic Flax Linen module.
        params: Model parameters dict.
        policy_obs: Tuple of (current_obs, (obs_history, act_history)).
        actions: Actions taken during rollout, shape (B, action_dim).
        old_log_probs: Log probabilities under rollout policy, shape (B,).
        advantages: Estimated advantages (normalized if enabled), shape (B,).
        returns: Empirical discounted returns, shape (B,).
        clip_epsilon: PPO clipping threshold epsilon.
        value_coef: Coefficient c_v for value loss.
        entropy_coef: Coefficient c_e for entropy bonus.

    Returns:
        total_loss: Scalar loss for autodiff.
        metrics: Dictionary of diagnostic tensors.
    """
    # 1. Re-evaluate policy and critic on current parameters
    # This re-encodes raw histories from scratch through M4FeatureExtractor
    new_log_probs, entropy, values = model.apply(
        {"params": params},
        policy_obs,
        actions,
        method=model.evaluate_action,
    )

    # 2. Probability ratio r_t(theta) = exp(log_prob - old_log_prob)
    log_ratio = new_log_probs - old_log_probs
    ratio = jnp.exp(log_ratio)

    # 3. Clipped policy objective
    # L_clip = -mean(min(ratio * A, clip(ratio, 1-eps, 1+eps) * A))
    surr1 = ratio * advantages
    surr2 = jnp.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
    policy_loss = -jnp.mean(jnp.minimum(surr1, surr2))

    # 4. Squared error value loss
    # L_value = mean((V(s) - returns)^2)
    value_loss = jnp.mean(jnp.square(values - returns))

    # 5. Differential entropy bonus
    # L_entropy = mean(H(pi))
    mean_entropy = jnp.mean(entropy)

    # 6. Total combined objective
    total_loss = policy_loss + value_coef * value_loss - entropy_coef * mean_entropy

    # 7. Diagnostic metrics
    # Schulman approximate KL: mean((ratio - 1) - log(ratio))
    approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
    clip_fraction = jnp.mean(jnp.abs(ratio - 1.0) > clip_epsilon)

    # Explained variance: 1 - Var(returns - values) / Var(returns)
    var_returns = jnp.var(returns)
    explained_var = jnp.where(
        var_returns > 1e-8,
        1.0 - jnp.var(returns - values) / var_returns,
        0.0,
    )

    metrics = {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": mean_entropy,
        "total_loss": total_loss,
        "approximate_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "explained_variance": explained_var,
    }

    return total_loss, metrics


# ---------------------------------------------------------------------------
# 3. PPOTrainer Implementation
# ---------------------------------------------------------------------------

class PPOTrainer:
    """Trainer orchestrating PPO policy updates with Optax and JIT compilation."""

    def __init__(
        self,
        model: Any,
        params: Any,
        config: Optional[PPOConfig] = None,
        rng: Optional[jax.Array] = None,
    ):
        """Initializes the PPO trainer.

        Args:
            model: Instantiated M4ActorCritic Linen module.
            params: Initial model parameters (nested PyTree).
            config: PPOConfig hyperparameters.
            rng: Master JAX PRNGKey for minibatch shuffling.
        """
        self.model = model
        self.params = params
        self.config = config or PPOConfig()
        self.rng = rng if rng is not None else jax.random.PRNGKey(42)

        # Build Optax optimizer with gradient clipping and Adam
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(self.config.max_grad_norm),
            optax.adam(learning_rate=self.config.learning_rate, eps=1e-5),
        )
        self.opt_state = self.optimizer.init(self.params)

        # Compile the minibatch step function via jax.jit
        def _minibatch_step(
            current_params,
            opt_st,
            obs_curr,
            obs_h,
            act_h,
            acts,
            old_lp,
            advs,
            rets,
        ):
            def loss_fn(p):
                policy_obs = (obs_curr, (obs_h, act_h))
                return compute_ppo_losses(
                    model=self.model,
                    params=p,
                    policy_obs=policy_obs,
                    actions=acts,
                    old_log_probs=old_lp,
                    advantages=advs,
                    returns=rets,
                    clip_epsilon=self.config.clip_epsilon,
                    value_coef=self.config.value_coef,
                    entropy_coef=self.config.entropy_coef,
                )

            (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(current_params)
            grad_norm = optax.tree.norm(grads)
            updates, new_opt_st = self.optimizer.update(grads, opt_st, current_params)
            new_params = optax.apply_updates(current_params, updates)
            metrics["gradient_norm"] = grad_norm
            return new_params, new_opt_st, metrics

        self._minibatch_step = jax.jit(_minibatch_step)

    def train_step(self, batch: RolloutBatch) -> PPOMetrics:
        """Executes full PPO update over multiple epochs and minibatches.

        Args:
            batch: Completed RolloutBatch containing trajectory transitions.

        Returns:
            PPOMetrics summarizing optimization loss and convergence metrics.
        """
        # 1. Flatten trajectory dimensions (T, N, ...) -> (T*N, ...)
        flat_batch = batch.flatten()

        # 2. Extract constituent arrays as JAX arrays
        current_obs = jnp.asarray(flat_batch.current_obs)
        obs_history = jnp.asarray(flat_batch.obs_history)
        act_history = jnp.asarray(flat_batch.act_history)
        actions = jnp.asarray(flat_batch.actions)
        old_log_probs = jnp.asarray(flat_batch.log_probs)
        advantages = jnp.asarray(flat_batch.advantages)
        returns = jnp.asarray(flat_batch.returns)

        total_samples = current_obs.shape[0]

        # 3. Advantage normalization
        if self.config.normalize_advantages:
            adv_mean = jnp.mean(advantages)
            adv_std = jnp.std(advantages) + 1e-8
            advantages = (advantages - adv_mean) / adv_std

        # Determine minibatch size
        num_minibatches = max(1, self.config.num_minibatches)
        minibatch_size = total_samples // num_minibatches

        # Metric accumulators
        epoch_metrics_list: List[Dict[str, float]] = []

        early_stopped = False

        # 4. Multi-epoch optimization loop
        for epoch in range(self.config.update_epochs):
            if early_stopped:
                break

            self.rng, perm_rng = jax.random.split(self.rng)
            perm = jax.random.permutation(perm_rng, total_samples)

            for mb_idx in range(num_minibatches):
                start_i = mb_idx * minibatch_size
                end_i = start_i + minibatch_size
                mb_indices = perm[start_i:end_i]

                # Slice minibatch tensors
                mb_curr_obs = current_obs[mb_indices]
                mb_obs_h = obs_history[mb_indices]
                mb_act_h = act_history[mb_indices]
                mb_actions = actions[mb_indices]
                mb_old_lp = old_log_probs[mb_indices]
                mb_advs = advantages[mb_indices]
                mb_rets = returns[mb_indices]

                # Run compiled JAX update step
                self.params, self.opt_state, mb_metrics = self._minibatch_step(
                    self.params,
                    self.opt_state,
                    mb_curr_obs,
                    mb_obs_h,
                    mb_act_h,
                    mb_actions,
                    mb_old_lp,
                    mb_advs,
                    mb_rets,
                )

                # Convert metrics to float
                epoch_metrics_list.append({k: float(v) for k, v in mb_metrics.items()})

            # Check early stopping via target KL if configured
            if self.config.target_kl is not None:
                current_kl = float(np.mean([m["approximate_kl"] for m in epoch_metrics_list[-num_minibatches:]]))
                if current_kl > 1.5 * self.config.target_kl:
                    early_stopped = True

        # 5. Aggregate metrics across all minibatch updates
        aggregated_metrics = {
            k: float(np.mean([m[k] for m in epoch_metrics_list]))
            for k in epoch_metrics_list[0].keys()
        }

        return PPOMetrics(
            policy_loss=aggregated_metrics["policy_loss"],
            value_loss=aggregated_metrics["value_loss"],
            entropy=aggregated_metrics["entropy"],
            total_loss=aggregated_metrics["total_loss"],
            approximate_kl=aggregated_metrics["approximate_kl"],
            clip_fraction=aggregated_metrics["clip_fraction"],
            gradient_norm=aggregated_metrics["gradient_norm"],
            explained_variance=aggregated_metrics["explained_variance"],
            learning_rate=self.config.learning_rate,
        )

    def sync_to_policy(self, policy_adapter: Any):
        """Synchronizes current parameters with the M4PolicyAdapter.

        Ensures that the next trajectory rollout immediately samples actions
        using the updated network weights without stale parameter lag.
        """
        policy_adapter.set_variables({"params": self.params})
