"""Warm-starting an M4 policy whose observation grew (Experiment J: proprio 60-D -> proprio + height scan).

Input layouts of the two Dense layers that see the observation:
    history encoder Dense_0 : K blocks of [obs (D_obs), act (D_act)]   (flattened (K, D_obs + D_act))
    actor / critic head 0   : [obs (D_obs), z (D_emb)]
The new observation is the old one with extra features APPENDED, so every old input row is copied to its
new position and the rows of the new features are ZERO. The expanded network therefore computes exactly
the same function as the old one at the start of fine-tuning (the new inputs are ignored until PPO
learns weights for them, which it can because their gradients are non-zero).
"""

from typing import Any

import jax
import numpy as np


def _expand_rows(old: np.ndarray, new_shape, old_obs: int, new_obs: int, history_length: int,
                 action_dim: int, embedding_dim: int, idx: np.ndarray) -> np.ndarray:
    out = np.zeros(new_shape, dtype=old.dtype)
    r_old, r_new = old.shape[0], new_shape[0]
    K, A = history_length, action_dim
    if r_old == K * (old_obs + A) and r_new == K * (new_obs + A):          # encoder, with actions
        for k in range(K):
            o0, n0 = k * (old_obs + A), k * (new_obs + A)
            out[n0 + idx] = old[o0:o0 + old_obs]
            out[n0 + new_obs:n0 + new_obs + A] = old[o0 + old_obs:o0 + old_obs + A]
        return out
    if r_old == K * old_obs and r_new == K * new_obs:                      # encoder, obs only
        for k in range(K):
            out[k * new_obs + idx] = old[k * old_obs:(k + 1) * old_obs]
        return out
    if r_old == old_obs + embedding_dim and r_new == new_obs + embedding_dim:  # head input [obs, z]
        out[idx] = old[:old_obs]
        out[new_obs:] = old[old_obs:]
        return out
    raise ValueError(f"cannot map kernel rows {r_old} -> {r_new} (obs {old_obs} -> {new_obs})")


def expand_params_for_obs(old_params: Any, new_params: Any, old_obs: int, new_obs: int,
                          history_length: int, action_dim: int, embedding_dim: int, old_index=None) -> Any:
    """Returns new_params filled with old_params (see module docstring). Shapes must otherwise match.

    old_index[i] = position of old observation entry i in the new observation (default: unchanged).
    """
    idx = np.arange(old_obs) if old_index is None else np.asarray(old_index)
    assert len(set(idx.tolist())) == old_obs and idx.max() < new_obs
    old_flat = {jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_flatten_with_path(old_params)[0]}
    n_expanded = [0]

    def fill(path, new_leaf):
        key = jax.tree_util.keystr(path)
        if key not in old_flat:
            raise KeyError(f"warm-start checkpoint has no parameter {key}")
        old = np.asarray(old_flat[key])
        if old.shape == tuple(new_leaf.shape):
            return old
        if old.ndim == 2 and old.shape[1] == new_leaf.shape[1]:
            n_expanded[0] += 1
            return _expand_rows(old, tuple(new_leaf.shape), old_obs, new_obs, history_length,
                                action_dim, embedding_dim, idx)
        raise ValueError(f"{key}: {old.shape} vs {tuple(new_leaf.shape)}")

    out = jax.tree_util.tree_map_with_path(fill, new_params)
    if len(old_flat) != len(jax.tree_util.tree_leaves(new_params)):
        raise ValueError("parameter trees differ in size")
    print(f"[✓] Warm start expanded {n_expanded[0]} input kernels for obs {old_obs} -> {new_obs} (new rows = 0)")
    return out


def scan_obs_index(proprio_dim: int, old_xs, old_ys, new_xs, new_ys) -> np.ndarray:
    """Position of every old observation entry when the height-scan grid is replaced by a superset grid."""
    def pos(v, grid):
        hits = np.flatnonzero(np.isclose(np.asarray(grid, dtype=float), v, atol=1e-6))
        if len(hits) != 1:
            raise ValueError(f"old scan coordinate {v} is not on the new grid {list(grid)}")
        return int(hits[0])
    ny = len(new_ys)
    scan = [proprio_dim + pos(x, new_xs) * ny + pos(y, new_ys) for x in old_xs for y in old_ys]
    return np.array(list(range(proprio_dim)) + scan)
