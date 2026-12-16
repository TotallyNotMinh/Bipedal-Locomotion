import json
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def test_cli_has_real_training_and_evaluation_options():
    output = subprocess.check_output([sys.executable, str(ROOT / 'scripts/train_kaggle.py'), '--help'], text=True)
    for flag in ('--smoke', '--steps', '--restore', '--eval-only', '--require-gpu'):
        assert flag in output


def test_gate_counts_early_falls_and_penalizes_remaining_steps():
    from scripts.train_kaggle import gate_report

    result = gate_report(np.array([1000, 1000, 1]), np.array([0.1, 0.3, 1.499]), 1000)
    assert result['survivals'] == 2
    np.testing.assert_allclose(result['mean_tracking_error_mps'], (0.1 + 0.3 + 1.499) / 3)
    assert result['passed'] is False
    assert json.loads(json.dumps(result)) == result


def test_boundary_targets_bootstrap_only_timeout_and_do_not_cross_reset():
    import pytest

    jnp = pytest.importorskip('jax.numpy')
    from src.envs.g1_m1 import timeout_rewards

    rewards = timeout_rewards(jnp.array([2., 2., 2.]), jnp.array([1., 0., 0.]), jnp.array([10., 10., float('nan')]), 0.9)
    np.testing.assert_allclose(rewards, [11., 2., 2.])


def test_brax_network_config_round_trips(tmp_path):
    import pytest

    jax = pytest.importorskip('jax')
    pytest.importorskip('brax')
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    from scripts.train_kaggle import m1_network_factory

    factory = m1_network_factory()
    spec = ppo_checkpoint.network_config({'state': (103,)}, 29, True, factory)
    ppo_checkpoint.save(tmp_path, 1, (np.zeros(1),), spec)
    loaded = ppo_checkpoint.load_config(tmp_path / '000000000001')
    assert tuple(loaded.observation_size.state) == (103,)
    assert loaded.network_factory_kwargs.mean_kernel_init_fn is jax.nn.initializers.lecun_uniform


def test_m1_flat_asset_contract():
    import pytest

    pytest.importorskip('mujoco_playground')
    from mujoco_playground._src import mjx_env
    from src.envs.g1_m1 import G1M1

    if not mjx_env.MENAGERIE_PATH.exists():
        pytest.skip('Run scripts/setup_m1_assets.py first')
    env = G1M1(fixed_command=(0.5, 0.0, 0.0))
    assert env.action_size == 29
    assert env.n_substeps == 10
    assert env.dt == 0.02
    assert not env._config.push_config.enable
    np.testing.assert_array_equal(np.asarray(env.mjx_model.pair_friction)[list(env.foot_pair_ids), :2], 1.0)
