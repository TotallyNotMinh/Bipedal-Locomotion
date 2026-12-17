#!/usr/bin/env python3
"""Insert zero-weight observation inputs into a Brax PPO checkpoint (v3.7).

The v3.7 actor observation appends 3 features at index 103 (lift left, lift
right, single-leg hop); the privileged critic observation starts with the actor
observation, so the same 3 features are inserted at index 103 there too.

For every inserted input: first-layer kernel rows are zero and the observation
normaliser gets mean 0 / std 1, so the expanded network computes exactly the
same actions and values as the original on the old inputs.

Temporal-context study: ``--insert-at 106 --history-steps K`` inserts K history
frames (93 inputs each). With ``--stats-from-source`` (real history, M3) the new
inputs get the normaliser statistics of the observation entries they copy
(src.envs.g1_v3.HISTORY_SOURCE), so they are normalised like their source from
the first update; otherwise (noise control, M2) mean 0 / std 1, which matches
N(0, 1) inputs. Either way the first-layer rows are zero.
"""

import argparse
import json
from pathlib import Path
import shutil

INSERT_AT = 103
N_NEW = 3
FRAME_DIM = 93


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, required=True, help='Checkpoint step directory')
    p.add_argument('--dst', type=Path, required=True, help='Output step directory (must not exist)')
    p.add_argument('--insert-at', type=int, default=INSERT_AT, help='Input index of the first new entry')
    p.add_argument('--n-new', type=int, help=f'Number of new inputs (default {N_NEW})')
    p.add_argument('--history-steps', type=int, help=f'Insert K history frames ({FRAME_DIM} inputs each)')
    p.add_argument('--stats-from-source', action='store_true',
                   help='Copy normaliser stats from the history source entries (real history)')
    a = p.parse_args()
    if a.n_new is not None and a.history_steps is not None:
        p.error('give --n-new or --history-steps, not both')
    if a.stats_from_source and a.history_steps is None:
        p.error('--stats-from-source requires --history-steps')
    n_new = a.history_steps * FRAME_DIM if a.history_steps is not None else (a.n_new or N_NEW)
    at = a.insert_at
    if n_new <= 0 or at < 0:
        p.error('need a positive number of new inputs and a nonnegative index')
    src, dst = a.src.resolve(), a.dst.resolve()
    if dst.exists():
        raise SystemExit(f'{dst} exists')
    source = None
    if a.stats_from_source:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from src.envs.g1_v3 import HISTORY_SOURCE
        source = list(HISTORY_SOURCE) * a.history_steps

    import numpy as np
    import jax.numpy as jnp
    from brax.training.agents.ppo import checkpoint
    from orbax import checkpoint as ocp

    norm, policy, value = checkpoint.load(src)
    count = float(np.asarray(norm.count.hi, np.float64) * 2.0**32 + np.asarray(norm.count.lo, np.float64))

    def insert(x, fill):
        x = np.asarray(x)
        if x.shape[0] < at:
            raise SystemExit(f'input of size {x.shape[0]} is shorter than --insert-at {at}')
        pad = x[source] if fill is None else np.full((n_new,) + x.shape[1:], fill, x.dtype)
        return jnp.asarray(np.concatenate([x[:at], pad, x[at:]], axis=0))

    def expand_stats(d, fill):
        return {k: insert(v, fill) for k, v in d.items()}

    # New inputs: the source entries' stats (real history), else std 1: summed_variance = count * 1.
    copy = source is not None
    norm = norm.replace(mean=expand_stats(norm.mean, None if copy else 0.),
                        std=expand_stats(norm.std, None if copy else 1.),
                        summed_variance=expand_stats(norm.summed_variance, None if copy else count))

    def expand_net(net):
        net = jax_tree_copy(net)
        k = net['params']['hidden_0']['kernel']
        net['params']['hidden_0']['kernel'] = insert(k, 0.)  # zero rows: outputs unchanged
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
        # Training writes {'shape': [n], 'dtype': ...}; plain (n,) tuples are stored as [n].
        if isinstance(size, dict):
            size['shape'] = [size['shape'][0] + n_new]
        else:
            cfg['observation_size'][key] = [size[0] + n_new]
    (dst / 'ppo_network_config.json').write_text(json.dumps(cfg))
    (dst.parent / 'EXPANDED_FROM.txt').write_text(
        f'{src}\ninserted {n_new} zero-weight inputs at {at}'
        f'{" (normaliser stats copied from history source)" if copy else ""}\n')
    print(f'wrote {dst}: observation sizes {cfg["observation_size"]}')


if __name__ == '__main__':
    main()
