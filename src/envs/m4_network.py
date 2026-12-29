"""M4 actor: an encoder compresses the observation-action history, joined with the current observation.

    state = [o_t (106), (o, a)_{t-5}, ..., (o, a)_{t-1} (5 x 135)]
    z_t = encoder(history); action distribution = MLP([o_t, z_t])

Trained end to end by PPO, no auxiliary loss. The critic is Brax's plain MLP, unchanged.
"""

from typing import Any, Sequence

from brax.training import networks, types
from brax.training.agents.ppo import checkpoint, networks as ppo_networks
from flax import linen
import jax
from jax import numpy as jnp

from src.envs.g1_v3 import ACTION_DIM, STATE_DIM

HISTORY = 5
ENCODER_SIZES = (128, 32)


class HistoryEncoderActor(linen.Module):
    encoder_sizes: Sequence[int]
    layer_sizes: Sequence[int]
    activation: Any = linen.swish

    @linen.compact
    def __call__(self, x):
        z = networks.MLP(self.encoder_sizes, self.activation, name='encoder')(x[..., STATE_DIM:])
        return networks.MLP(self.layer_sizes, self.activation, name='actor')(
            jnp.concatenate([x[..., :STATE_DIM], z], axis=-1))


def make_m4_networks(observation_size, action_size,
                     preprocess_observations_fn=types.identity_observation_preprocessor,
                     policy_hidden_layer_sizes=(512, 256, 128), value_hidden_layer_sizes=(512, 256, 128),
                     policy_obs_key='state', value_obs_key='privileged_state', encoder_sizes=ENCODER_SIZES):
    base = ppo_networks.make_ppo_networks(
        observation_size, action_size, preprocess_observations_fn,
        policy_hidden_layer_sizes=policy_hidden_layer_sizes, value_hidden_layer_sizes=value_hidden_layer_sizes,
        policy_obs_key=policy_obs_key, value_obs_key=value_obs_key)
    actor = HistoryEncoderActor(tuple(encoder_sizes), (*policy_hidden_layer_sizes,
                                                       base.parametric_action_distribution.param_size))
    dummy = jnp.zeros((1, _state_size(observation_size, policy_obs_key)))

    def apply(processor_params, params, obs):
        x = preprocess_observations_fn(obs[policy_obs_key],
                                       networks.normalizer_select(processor_params, policy_obs_key))
        return actor.apply(params, x)

    return base.replace(policy_network=networks.FeedForwardNetwork(init=lambda key: actor.init(key, dummy),
                                                                   apply=apply))


def _state_size(observation_size, key='state'):
    return jax.tree_util.tree_leaves(observation_size[key])[-1]


def network_factory(config):
    """Factory matching a loaded checkpoint config: M4, or Brax's MLP for every other model."""
    return make_m4_networks if 'encoder_sizes' in config.network_factory_kwargs else ppo_networks.make_ppo_networks


def checkpoint_history(path):
    """History length the environment needs to feed this checkpoint (0 without history)."""
    size = checkpoint.load_config(path).to_dict()['observation_size']
    return max(0, (_state_size(size) - STATE_DIM) // (STATE_DIM + ACTION_DIM))


def load_policy(path, deterministic=True):
    return checkpoint.load_policy(path, network_factory(checkpoint.load_config(path)), deterministic)
