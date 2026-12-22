"""Terrain study plumbing: scan statistics, checkpoint expansion with scans, study runner setup."""

import json
from pathlib import Path
import subprocess
import sys

import jax
import numpy as np
import pytest

from src.envs import terrain_v3 as tv3
from src.envs.g1_v3 import (FRAME_DIM, PRIVILEGED, PRIVILEGED_DIM, SCAN_DIM, SCAN_X, SCAN_Y, STATE_DIM,
                            G1PeriodicV3, HistoryConfig, V3Stage)

ROOT = Path(__file__).resolve().parents[1]
TERRAIN_STAGE = ROOT / 'configs/stages/periodic_v3_T_terrain.json'
FLAT_STAGE = ROOT / 'configs/stages/periodic_v3_T_robust.json'
POINTS = [(x, y) for x in SCAN_X for y in SCAN_Y]
K = 2


def test_terrain_stage_parses():
    stage = V3Stage.from_dict(json.loads(TERRAIN_STAGE.read_text()))
    assert stage.terrain is not None and stage.terrain['curriculum']
    assert stage.mode_probabilities['walk'] == 1. and stage.push and stage.friction_range == (0.3, 1.2)
    assert min(lo for lo, _ in stage.walk_speed_bins) == 0.3 and max(hi for _, hi in stage.walk_speed_bins) == 1.0


def test_scan_statistics_are_terrain_sized():
    spec = tv3.TerrainSpec.from_dict(json.loads(TERRAIN_STAGE.read_text())['terrain'])
    mean, std = tv3.scan_statistics(spec, POINTS, samples=4000)
    assert mean.shape == std.shape == (SCAN_DIM,)
    assert np.abs(mean).max() < 0.02  # pyramids up and down cancel
    assert 0.03 <= std.min() and std.max() < 0.3  # ~10x smaller than std 1
    # Points farther from the pelvis see larger height differences.
    far = [i for i, (x, _) in enumerate(POINTS) if x == max(SCAN_X)]
    near = [i for i, (x, y) in enumerate(POINTS) if x == 0. and y == 0.]
    assert std[far].min() > std[near].max()
    flat = tv3.TerrainSpec(types={'flat': 1.})
    np.testing.assert_allclose(tv3.scan_statistics(flat, POINTS, samples=500)[1], 0.03)


def _expand(tmp_path, *flags):
    from tests.test_temporal_study import _save_tiny_checkpoint
    src, nets = _save_tiny_checkpoint(tmp_path / 'src')
    dst = tmp_path / 'dst' / '000000000001'
    subprocess.run([sys.executable, str(ROOT / 'scripts/expand_obs_checkpoint.py'), '--src', str(src),
                    '--dst', str(dst), *flags], check=True, cwd=ROOT, capture_output=True)
    return src, dst, nets


@pytest.mark.parametrize('model', ['M1', 'M3', 'M_oracle'])
def test_expand_with_scans_keeps_outputs(tmp_path, model):
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    from scripts.train import checkpoint_obs_dims
    hist = K * FRAME_DIM if model == 'M3' else 0
    actor_scan = SCAN_DIM if model == 'M_oracle' else 0
    flags = ['--critic-scan', '--terrain-stage', str(TERRAIN_STAGE)]
    if model == 'M3':
        flags += ['--history-steps', str(K), '--stats-from-source']
    if model == 'M_oracle':
        flags += ['--actor-scan']
    src, dst, nets = _expand(tmp_path, *flags)
    actor = STATE_DIM + hist + actor_scan
    assert checkpoint_obs_dims(dst) == {'state': actor, PRIVILEGED: PRIVILEGED_DIM + hist + actor_scan + SCAN_DIM}
    norm0, pol0, val0 = ppo_checkpoint.load(src)
    norm1, pol1, val1 = ppo_checkpoint.load(dst)
    spec = tv3.TerrainSpec.from_dict(json.loads(TERRAIN_STAGE.read_text())['terrain'])
    mean, std = tv3.scan_statistics(spec, POINTS)
    # Critic scan at the end of the privileged input; oracle scan at the end of the actor input.
    np.testing.assert_allclose(np.asarray(norm1.mean[PRIVILEGED])[-SCAN_DIM:], mean, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(norm1.std[PRIVILEGED])[-SCAN_DIM:], std, rtol=1e-5)
    for key in ('state', PRIVILEGED):
        old = np.asarray(norm0.mean[key])
        new = np.asarray(norm1.mean[key])
        np.testing.assert_allclose(new[:STATE_DIM], old[:STATE_DIM])
        if actor_scan:
            np.testing.assert_allclose(np.asarray(norm1.std[key])[actor - SCAN_DIM:actor], std, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(norm1.mean[PRIVILEGED])[actor:actor + PRIVILEGED_DIM - STATE_DIM],
                               np.asarray(norm0.mean[PRIVILEGED])[STATE_DIM:])
    rng = np.random.default_rng(0)
    s0, p0 = rng.normal(size=(4, STATE_DIM)), rng.normal(size=(4, PRIVILEGED_DIM))
    extra = rng.normal(size=(4, hist + actor_scan)) * 5
    s1 = np.concatenate([s0, extra], axis=1)
    p1 = np.concatenate([p0[:, :STATE_DIM], extra, p0[:, STATE_DIM:], rng.normal(size=(4, SCAN_DIM)) * 5], axis=1)
    with jax.default_matmul_precision('highest'):
        np.testing.assert_allclose(nets.policy_network.apply(norm0, pol0, {'state': s0, PRIVILEGED: p0}),
                                   nets.policy_network.apply(norm1, pol1, {'state': s1, PRIVILEGED: p1}), atol=1e-5)
        np.testing.assert_allclose(nets.value_network.apply(norm0, val0, {'state': s0, PRIVILEGED: p0}),
                                   nets.value_network.apply(norm1, val1, {'state': s1, PRIVILEGED: p1}), atol=1e-5)


def test_expand_scan_requires_stage(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        _expand(tmp_path, '--critic-scan')


def test_env_layout_matches_expansion():
    """Oracle + history on terrain: actor = obs | history | scan; critic = actor | privileged | scan."""
    stage = V3Stage(mode_probabilities=dict(stand=0., walk=1.), terrain=dict(levels=3, tile=4.0, border=2.0, init_max_level=1))
    env = G1PeriodicV3(stage, history=HistoryConfig(K, 'real', scan=True))
    assert env.state_dim == STATE_DIM + K * FRAME_DIM + SCAN_DIM
    assert env.privileged_dim == PRIVILEGED_DIM + K * FRAME_DIM + 2 * SCAN_DIM
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    obs, priv, scan = (np.asarray(x) for x in (state.obs['state'], state.obs[PRIVILEGED], state.info['v3_scan']))
    np.testing.assert_allclose(obs[-SCAN_DIM:], scan)
    np.testing.assert_allclose(priv[:env.state_dim], obs)
    np.testing.assert_allclose(priv[-SCAN_DIM:], scan)


def _args(stage, *extra):
    from scripts.run_temporal_study import parse_args
    return parse_args(['--run-dir', '/tmp/unused', '--base-checkpoint', '/tmp/base/checkpoints/000000000001',
                       '--stage', str(stage), *extra])


def test_study_terrain_setup():
    from scripts.run_temporal_study import eval_sets, expand_command, missing_results, terrain_cases, train_command
    a = _args(TERRAIN_STAGE, '--history-steps', '25')
    assert a.terrain and a.models == ['M1', 'M2', 'M3', 'M_oracle']
    cases = terrain_cases(a.terrain_difficulties)
    assert len(cases) == 19 and cases[0] == ('flat', 'flat', 0.)
    assert 'stairs_up_d1p33' in {c[0] for c in cases} and len({c[0] for c in cases}) == 19
    sets = list(eval_sets(a, True))
    assert len(sets) == 19 and all(k == 'terrain' and c[0][1] == 0.6 for k, c, _, _ in sets)
    assert sets[-1][2] == ('--eval-scenario', 'nominal', '--eval-terrain', 'stairs_down', repr(4 / 3))
    assert len(missing_results(a, {'terrain': {'flat': {}}})) == 18
    base, dst = Path('/b'), Path('/d')
    m1 = expand_command(a, 'M1', base, dst)
    assert '--critic-scan' in m1 and '--actor-scan' not in m1 and '--history-steps' not in m1
    oracle = expand_command(a, 'M_oracle', base, dst)
    assert '--actor-scan' in oracle and '--critic-scan' in oracle and '--history-steps' not in oracle
    m3 = expand_command(a, 'M3', base, dst)
    assert m3[m3.index('--history-steps') + 1] == '25' and '--stats-from-source' in m3 and '--critic-scan' in m3
    assert '--terrain-scan' in train_command(a, 'M_oracle', 0, 1, base, dst)
    m2 = train_command(a, 'M2', 0, 1, base, dst)
    assert '--terrain-scan' not in m2 and m2[m2.index('--history-source') + 1] == 'noise'


def test_study_flat_setup_unchanged():
    from scripts.run_temporal_study import eval_sets, expand_command
    a = _args(FLAT_STAGE)
    assert not a.terrain and a.models == ['M1', 'M2', 'M3']
    assert expand_command(a, 'M1', Path('/b'), Path('/d')) is None
    assert '--critic-scan' not in expand_command(a, 'M3', Path('/b'), Path('/d'))
    assert [k for k, _, _, _ in eval_sets(a, True)] == ['nominal', 'low_friction', 'friction_switch', 'push']
    with pytest.raises(SystemExit):
        _args(FLAT_STAGE, '--models', 'M_oracle')
