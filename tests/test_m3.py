"""Tests for M3 (5-step (o, a) history stacking MLP) aligned with origin/M4 (docs/PLAN.md)."""

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_cli_exposes_m3_and_devices():
    t_help = subprocess.check_output([sys.executable, str(ROOT / 'scripts/train_kaggle.py'), '--help'], text=True)
    assert 'M3' in t_help and '--no-zero-history-init' in t_help
    c_help = subprocess.check_output([sys.executable, str(ROOT / 'scripts/run_v3_curriculum.py'), '--help'], text=True)
    assert 'M3' in c_help and '--devices' in c_help and '--s2-loose-blocks' in c_help


def test_kaggle_2gpu_aligns_with_plan(tmp_path):
    from scripts.kaggle_train_2gpu import merge_eval_shards, parse_args, seed_run_dir_from_previous

    a = parse_args(['--model', 'M3'])
    assert a.model == 'M3' and a.devices == 2 and a.difficulty == 0.25 and a.promote == 'fixed'
    assert a.stage_blocks == [8, 16, 7] and a.s2_loose_blocks == 5 and a.terrain_seed == 1949594168
    assert a.terrain_stage.name == 'periodic_v3_S3_terrain_v2.json'

    prev = tmp_path / 'prev'
    ckpt = prev / 'S2_block03/train/checkpoints/000049152000'
    ckpt.mkdir(parents=True)
    (prev / 'S2_block03/train/m1_config.json').write_text('{"model": "M3"}')
    (prev / 'state.json').write_text(json.dumps({
        'stage': 'S2', 'block': 3,
        'checkpoint': '/old/working/S2_block03/train/checkpoints/000049152000',
        'args': {'run_dir': '/old/working'},
    }))
    dst = tmp_path / 'new'
    seed_run_dir_from_previous(prev, dst)
    st = json.loads((dst / 'state.json').read_text())
    assert Path(st['checkpoint']).is_dir()

    g0, g1, out = tmp_path / 'g0', tmp_path / 'g1', tmp_path / 'out'
    g0.mkdir()
    g1.mkdir()
    (g0 / 'results.json').write_text(json.dumps({'flat/stand': {'survival': 1.0, 'err1s': 0.03, 'passed': True}}))
    (g1 / 'results.json').write_text(json.dumps({'rough_terrain/run2p0': {'survival': 0.8, 'err1s': 0.5, 'passed': False}}))
    merged, summary = merge_eval_shards([g0, g1], out, 0.25, ckpt)
    assert len(merged) == 2 and '1/2 passed' in summary


def test_kaggle_notebook_valid_json_and_python():
    nb = json.loads((ROOT / 'notebooks/Kaggle_Obs_Frame_Stacking_2GPU.ipynb').read_text(encoding='utf-8'))
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))


def test_m3_zero_history_kernel_and_param_count_on_781_dims():
    import pytest

    jax = pytest.importorskip('jax')
    pytest.importorskip('brax')
    from brax.training.acme import running_statistics
    from scripts.train_kaggle import m1_network_factory, network_spec, zero_history_kernel
    from src.envs.g1_v3 import ACTION_DIM, STATE_DIM
    from src.envs.m4_network import HISTORY

    state_dim = STATE_DIM + HISTORY * (STATE_DIM + ACTION_DIM)
    assert state_dim == 781
    spec = network_spec((512, 256, 128), (512, 256, 128), 'privileged_state')
    nets = m1_network_factory(spec)(
        {'state': (state_dim,), 'privileged_state': (224,)}, 29,
        preprocess_observations_fn=running_statistics.normalize,
    )
    raw = nets.policy_network.init(jax.random.PRNGKey(0))
    n_params = sum(int(np.prod(x.shape)) for x in jax.tree.leaves(raw))
    assert 560_000 < n_params < 580_000  # ~572k per docs/PLAN.md
    z = zero_history_kernel(raw, STATE_DIM)
    k_raw = np.asarray(raw['params']['hidden_0']['kernel'])
    k_z = np.asarray(z['params']['hidden_0']['kernel'])
    np.testing.assert_allclose(k_z[STATE_DIM:, :], 0.0, atol=0.0)
    np.testing.assert_allclose(k_z[:STATE_DIM, :], k_raw[:STATE_DIM, :] * np.sqrt(state_dim / STATE_DIM), rtol=1e-5)
