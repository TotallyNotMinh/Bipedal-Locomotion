#!/usr/bin/env python3
"""Insert zero-weight observation inputs into a Brax PPO checkpoint (v3.7).

The v3.7 actor observation appends 3 features at index 103 (lift left, lift
right, single-leg hop); the privileged critic observation starts with the actor
observation, so the same 3 features are inserted at index 103 there too.

For every inserted input: first-layer kernel rows are zero and the observation
normaliser gets mean 0 / std 1, so the expanded network computes exactly the
same actions and values as the original on the old inputs.
"""

import argparse
import json
from pathlib import Path
import shutil

INSERT_AT = 103
N_NEW = 3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, required=True, help='Checkpoint step directory')
    p.add_argument('--dst', type=Path, required=True, help='Output step directory (must not exist)')
    a = p.parse_args()
    src, dst = a.src.resolve(), a.dst.resolve()
    if dst.exists():
        raise SystemExit(f'{dst} exists')

    import numpy as np
    import jax.numpy as jnp
    from brax.training.agents.ppo import checkpoint
    from orbax import checkpoint as ocp

    norm, policy, value = checkpoint.load(src)
    count = float(np.asarray(norm.count.hi, np.float64) * 2.0**32 + np.asarray(norm.count.lo, np.float64))

    def insert(x, fill):
        x = np.asarray(x)
        pad = np.full((N_NEW,) + x.shape[1:], fill, x.dtype)
        return jnp.asarray(np.concatenate([x[:INSERT_AT], pad, x[INSERT_AT:]], axis=0))

    def expand_stats(d, fill):
        return {k: insert(v, fill) for k, v in d.items()}

    # std 1 for the new inputs: summed_variance = count * 1.
    norm = norm.replace(mean=expand_stats(norm.mean, 0.), std=expand_stats(norm.std, 1.),
                        summed_variance=expand_stats(norm.summed_variance, count))

    def expand_net(net):
        net = jax_tree_copy(net)
        k = net['params']['hidden_0']['kernel']
        net['params']['hidden_0']['kernel'] = insert(k, 0.)
        return net

    def jax_tree_copy(t):
        return {k: jax_tree_copy(v) if isinstance(v, dict) else v for k, v in t.items()}

    policy, value = expand_net(policy), expand_net(value)
    params = [norm, policy, value]

    dst.parent.mkdir(parents=True, exist_ok=True)
    from flax.training import orbax_utils
    ocp.PyTreeCheckpointer().save(str(dst), params, force=True,
                                  save_args=orbax_utils.save_args_from_target(params))
    cfg = json.loads((src / 'ppo_network_config.json').read_text())
    for key, size in cfg['observation_size'].items():
        size['shape'] = [size['shape'][0] + N_NEW]
    (dst / 'ppo_network_config.json').write_text(json.dumps(cfg))
    (dst.parent / 'EXPANDED_FROM.txt').write_text(f'{src}\ninserted {N_NEW} zero inputs at {INSERT_AT}\n')
    print(f'wrote {dst}: state {cfg["observation_size"]["state"]["shape"]}, '
          f'privileged {cfg["observation_size"]["privileged_state"]["shape"]}')


if __name__ == '__main__':
    main()
