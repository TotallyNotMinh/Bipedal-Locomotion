#!/usr/bin/env python3
"""Insert zero-weight observation inputs into a Brax PPO checkpoint.

For every inserted input the first-layer kernel rows are zero, so the expanded network
computes exactly the same actions and values as the original on the old inputs. The
observation normaliser gets statistics for the new inputs (see below).

The actor observation is ``obs[:106]`` + history + (oracle) scan; the privileged critic
observation starts with the actor observation, so inputs added to the actor are inserted
at the same index in the critic input too. Insertions, in this order:

* ``--history-steps K`` (temporal study): K history frames (93 inputs each) at
  ``--insert-at`` (106). With ``--stats-from-source`` (real history, M3) the new inputs get
  the normaliser statistics of the observation entries they copy
  (src.envs.g1_v3.HISTORY_SOURCE); otherwise (noise control, M2) mean 0 / std 1, which
  matches N(0, 1) inputs.
* ``--actor-scan`` (terrain study, oracle model): the 35-point height scan at the end of
  the actor input (after any history), i.e. ``HistoryConfig(scan=True)``.
* ``--critic-scan`` (terrain study, every model): the height scan at the end of the
  privileged critic input only, which is where the terrain env puts it.

Scan inputs get the mean / std of src.envs.terrain_v3.scan_statistics on the terrain of
``--terrain-stage`` (a stage JSON with a ``terrain`` entry); std 1 would scale the scan
down about tenfold for the network.

Legacy (v3.7): with no options, 3 inputs at index 103 (lift left / right, single-leg hop).
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
INSERT_AT = 103
N_NEW = 3
FRAME_DIM = 93


def is_critic_key(key):
    return 'privileged' in key


def plan(a, scan_stats):
    """Insertions as (critic_only, at_or_None, n, kind, payload); at None = end of input.

    kind 'fill': payload (mean, std); 'copy': payload = source indices; actor-scan's index
    is resolved later from the actor size after the history insertion."""
    ops = []
    if a.history_steps is not None or a.n_new is not None or not (a.actor_scan or a.critic_scan):
        if a.history_steps is not None:
            n = a.history_steps * FRAME_DIM
            if a.stats_from_source:
                sys.path.insert(0, str(ROOT))
                from src.envs.g1_v3 import HISTORY_SOURCE
                ops.append((False, a.insert_at, n, 'copy', list(HISTORY_SOURCE) * a.history_steps))
            else:
                ops.append((False, a.insert_at, n, 'fill', (0., 1.)))
        else:
            ops.append((False, a.insert_at, a.n_new or N_NEW, 'fill', (0., 1.)))
    if a.actor_scan:
        ops.append((False, 'actor_end', len(scan_stats[0]), 'fill', scan_stats))
    if a.critic_scan:
        ops.append((True, None, len(scan_stats[0]), 'fill', scan_stats))
    return ops


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', type=Path, required=True, help='Checkpoint step directory')
    p.add_argument('--dst', type=Path, required=True, help='Output step directory (must not exist)')
    p.add_argument('--insert-at', type=int, default=None, help='Input index of the history / legacy inputs (default 106 with --history-steps, else 103)')
    p.add_argument('--n-new', type=int, help=f'Number of new inputs (default {N_NEW})')
    p.add_argument('--history-steps', type=int, help=f'Insert K history frames ({FRAME_DIM} inputs each)')
    p.add_argument('--stats-from-source', action='store_true',
                   help='Copy normaliser stats from the history source entries (real history)')
    p.add_argument('--actor-scan', action='store_true', help='Append the height scan to the actor input (oracle)')
    p.add_argument('--critic-scan', action='store_true', help='Append the height scan to the critic input')
    p.add_argument('--terrain-stage', type=Path, help='Stage JSON whose terrain gives the scan statistics')
    a = p.parse_args()
    if a.n_new is not None and a.history_steps is not None:
        p.error('give --n-new or --history-steps, not both')
    if a.stats_from_source and a.history_steps is None:
        p.error('--stats-from-source requires --history-steps')
    if (a.actor_scan or a.critic_scan) != (a.terrain_stage is not None):
        p.error('--actor-scan / --critic-scan need --terrain-stage (and vice versa)')
    if a.insert_at is None:
        a.insert_at = 106 if a.history_steps is not None else INSERT_AT
    if a.insert_at < 0 or (a.n_new is not None and a.n_new <= 0) or (a.history_steps is not None
                                                                    and a.history_steps <= 0):
        p.error('need a positive number of new inputs and a nonnegative index')
    src, dst = a.src.resolve(), a.dst.resolve()
    if dst.exists():
        raise SystemExit(f'{dst} exists')

    scan_stats = None
    if a.terrain_stage is not None:
        sys.path.insert(0, str(ROOT))
        from src.envs import terrain_v3 as tv3
        from src.envs.g1_v3 import SCAN_X, SCAN_Y
        terrain = json.loads(a.terrain_stage.read_text()).get('terrain')
        if terrain is None:
            raise SystemExit(f'{a.terrain_stage} has no terrain entry')
        scan_stats = tv3.scan_statistics(tv3.TerrainSpec.from_dict(terrain), [(x, y) for x in SCAN_X for y in SCAN_Y])
    ops = plan(a, scan_stats)

    import numpy as np
    import jax.numpy as jnp
    from brax.training.agents.ppo import checkpoint
    from orbax import checkpoint as ocp

    cfg = json.loads((src / 'ppo_network_config.json').read_text())
    kw = cfg.get('network_factory_kwargs', {})
    policy_key, value_key = kw.get('policy_obs_key', 'state'), kw.get('value_obs_key', 'state')
    norm, policy, value = checkpoint.load(src)
    count = float(np.asarray(norm.count.hi, np.float64) * 2.0**32 + np.asarray(norm.count.lo, np.float64))
    actor_dim = int(np.asarray(norm.mean[policy_key]).shape[0])

    # Resolve indices against the actor size once, so actor and critic use the same ones.
    resolved, size = [], actor_dim
    for critic_only, at, n, kind, payload in ops:
        if at == 'actor_end':
            at = size
        if not critic_only:
            if at > size:
                raise SystemExit(f'actor input of size {size} is shorter than the insertion index {at}')
            size += n
        resolved.append((critic_only, at, n, kind, payload))

    def pad(x, n, kind, payload, stat):
        if stat == 'kernel':
            return np.zeros((n,) + x.shape[1:], x.dtype)
        if kind == 'copy':
            return x[payload]
        mean, std = (np.broadcast_to(np.asarray(v, x.dtype), (n,)) for v in payload)
        return {'mean': mean, 'std': std, 'summed_variance': count * std**2}[stat].astype(x.dtype)

    def expand(x, critic, stat):
        x = np.asarray(x)
        for critic_only, at, n, kind, payload in resolved:
            if critic_only and not critic:
                continue
            at = x.shape[0] if at is None else at
            if x.shape[0] < at:
                raise SystemExit(f'input of size {x.shape[0]} is shorter than the insertion index {at}')
            x = np.concatenate([x[:at], pad(x, n, kind, payload, stat), x[at:]], axis=0)
        return jnp.asarray(x)

    norm = norm.replace(**{stat: {k: expand(v, is_critic_key(k), stat) for k, v in getattr(norm, stat).items()}
                           for stat in ('mean', 'std', 'summed_variance')})

    def tree_copy(t):
        return {k: tree_copy(v) if isinstance(v, dict) else v for k, v in t.items()}

    def expand_net(net, key):
        net = tree_copy(net)
        k = net['params']['hidden_0']['kernel']
        net['params']['hidden_0']['kernel'] = expand(k, is_critic_key(key), 'kernel')  # zero rows
        return net

    policy, value = expand_net(policy, policy_key), expand_net(value, value_key)
    params = [norm, policy, value]

    dst.parent.mkdir(parents=True, exist_ok=True)
    from flax.training import orbax_utils
    ocp.PyTreeCheckpointer().save(str(dst), params, force=True,
                                  save_args=orbax_utils.save_args_from_target(params))
    for key, size in cfg['observation_size'].items():
        added = sum(n for critic_only, _, n, _, _ in resolved if is_critic_key(key) or not critic_only)
        # Training writes {'shape': [n], 'dtype': ...}; plain (n,) tuples are stored as [n].
        if isinstance(size, dict):
            size['shape'] = [size['shape'][0] + added]
        else:
            cfg['observation_size'][key] = [size[0] + added]
    (dst / 'ppo_network_config.json').write_text(json.dumps(cfg))
    names = {False: 'actor+critic', True: 'critic only'}
    lines = [f'{n} zero-weight inputs at {"end" if at is None else at} ({names[c]}, '
             f'{"stats copied from history source" if kind == "copy" else "filled stats"})'
             for c, at, n, kind, _ in resolved]
    (dst.parent / 'EXPANDED_FROM.txt').write_text(f'{src}\n' + '\n'.join(lines) + '\n')
    print(f'wrote {dst}: observation sizes {cfg["observation_size"]}')


if __name__ == '__main__':
    main()
