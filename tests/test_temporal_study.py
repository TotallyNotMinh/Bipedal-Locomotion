"""Temporal-context study: history inputs, friction / push perturbations, checkpoint expansion."""

import json
from pathlib import Path
import subprocess
import sys

import jax
from jax import numpy as jnp
import numpy as np
import pytest

from src.envs.g1_v3 import (EVAL_SCENARIOS, FRAME_DIM, HISTORY_SOURCE, PRIVILEGED, PRIVILEGED_DIM, STATE_DIM,
                            EvalPerturbation, G1PeriodicV3, HistoryConfig, V3Stage)

ROOT = Path(__file__).resolve().parents[1]
K = 2
# Push at step 1 (0.02 s), friction switch at step 3 (0.06 s).
PERTURB = EvalPerturbation(friction=1.0, friction_after=0.3, switch_s=0.06, push_s=0.02, push_vel=(0., 1.0))


@pytest.fixture(scope='module')
def env():
    return G1PeriodicV3(V3Stage(), fixed_command=(0., 0., 0.), history=HistoryConfig(K, 'real'),
                        perturbation=PERTURB)


@pytest.fixture(scope='module')
def rollout(env):
    """reset + 5 zero-action steps, states kept on the host."""
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    states = [reset(jax.random.PRNGKey(0))]
    for _ in range(5):
        states.append(step(states[-1], jnp.zeros(29)))
    return jax.device_get(states)


def test_config_validation():
    assert HistoryConfig(5).dim == 5 * FRAME_DIM == 465 and len(HISTORY_SOURCE) == FRAME_DIM
    for bad in (dict(steps=-1), dict(steps=1.5), dict(source='lstm')):
        with pytest.raises(ValueError):
            HistoryConfig(**bad)
    with pytest.raises(ValueError):
        EvalPerturbation(friction=0.)
    with pytest.raises(ValueError):
        V3Stage(friction_switch_prob=2.)
    with pytest.raises(ValueError):
        V3Stage(friction_range=(1.2, 0.3))
    assert set(EVAL_SCENARIOS) == {'nominal', 'low_friction', 'friction_switch', 'push'}


def test_robust_stage_file_parses_and_holds_out_eval_friction():
    stage = V3Stage.from_dict(json.loads((ROOT / 'configs/stages/periodic_v3_T_robust.json').read_text()))
    assert stage.push and stage.friction_switch_prob > 0
    assert EVAL_SCENARIOS['low_friction'].friction < stage.friction_range[0]
    assert stage.to_dict()['friction_range'] == list(stage.friction_range)


def test_eval_scenarios_disable_random_stage_pushes():
    stage = V3Stage(push=True)
    assert G1PeriodicV3(stage)._config.push_config.enable
    for scenario in ('nominal', 'push'):
        assert not G1PeriodicV3(stage, perturbation=EVAL_SCENARIOS[scenario])._config.push_config.enable


def test_obs_and_privileged_sizes_grow_by_history(env, rollout):
    assert env.state_dim == STATE_DIM + K * FRAME_DIM and env.privileged_dim == PRIVILEGED_DIM + K * FRAME_DIM
    for s in rollout:
        obs, priv = np.asarray(s.obs['state']), np.asarray(s.obs[PRIVILEGED])
        assert obs.shape == (env.state_dim,) and priv.shape == (env.privileged_dim,)
        assert np.isfinite(obs).all()
        np.testing.assert_allclose(priv[:env.state_dim], obs)
    record = env._config.periodic_v3.to_dict()
    assert record['history'] == dict(steps=K, source='real', scan=False) and record['perturbation']['friction_after'] == 0.3


def test_real_history_starts_as_copies_then_shifts(rollout):
    src = list(HISTORY_SOURCE)
    first = np.asarray(rollout[0].obs['state'])
    hist0 = first[STATE_DIM:].reshape(K, FRAME_DIM)
    np.testing.assert_allclose(hist0, np.tile(first[src], (K, 1)))
    for prev, cur in zip(rollout[1:-1], rollout[2:]):
        prev_obs, obs = np.asarray(prev.obs['state']), np.asarray(cur.obs['state'])
        hist, prev_hist = obs[STATE_DIM:].reshape(K, FRAME_DIM), prev_obs[STATE_DIM:].reshape(K, FRAME_DIM)
        np.testing.assert_allclose(hist[0], prev_obs[src], atol=1e-6)   # slot 0 = frame t-1
        np.testing.assert_allclose(hist[1], prev_hist[0], atol=1e-6)    # older frames shift back


def test_noise_history_is_fresh_and_uninformative():
    e = G1PeriodicV3.__new__(G1PeriodicV3)  # only the pure helpers are needed
    e.history = HistoryConfig(3, 'noise')
    e._history_source = jnp.asarray(HISTORY_SOURCE)
    obs = jnp.arange(STATE_DIM, dtype=jnp.float32)
    h0 = e._initial_history(obs, jax.random.PRNGKey(0))
    h1 = e._next_history(h0, obs, jax.random.PRNGKey(1))
    assert h0.shape == h1.shape == (3, FRAME_DIM)
    assert not np.allclose(h0, h1) and not np.allclose(h1[0], obs[jnp.asarray(HISTORY_SOURCE)])
    big = e._next_history(jnp.zeros((3, FRAME_DIM)), obs, jax.random.PRNGKey(2)).ravel()
    assert abs(float(big.mean())) < 0.2 and 0.8 < float(big.std()) < 1.2


def test_eval_push_kicks_sideways_once(env, rollout):
    # rollout[1] has v3_t == 1, so the push lands in the step to rollout[2].
    assert int(rollout[1].info['v3_t']) == 1
    vy = [float(env.get_local_linvel(s.data, 'pelvis')[1]) for s in rollout]
    assert vy[2] > 0.6 and abs(vy[1]) < 0.3


def test_friction_switches_at_the_scheduled_step(rollout):
    friction = [float(s.metrics['v3/friction']) for s in rollout[1:]]  # metric of the step just taken
    assert friction[:3] == pytest.approx([1.0, 1.0, 1.0]) and friction[3:] == pytest.approx([0.3, 0.3])


def test_stage_friction_sampling_and_per_env_models():
    e = G1PeriodicV3(V3Stage(friction_range=(0.3, 1.2), friction_switch_prob=0.5))
    mu0, mu1, switch = map(np.asarray, jax.vmap(e._sample_friction)(jax.random.split(jax.random.PRNGKey(0), 2000)))
    assert mu0.min() >= 0.3 and mu0.max() <= 1.2 and mu0.std() > 0.2
    switching = switch < 2**30
    assert abs(switching.mean() - 0.5) < 0.05
    assert switch[switching].min() >= 50 and switch[switching].max() < 950
    models = jax.vmap(e._model_with_friction)(jnp.array([0.3, 1.1]))
    pf = np.asarray(models.pair_friction)[:, list(e.foot_pair_ids), :2]
    np.testing.assert_allclose(pf[0], 0.3)
    np.testing.assert_allclose(pf[1], 1.1)
    np.testing.assert_allclose(np.asarray(e.mjx_model.pair_friction)[list(e.foot_pair_ids), :2], 1.0)


def test_default_env_is_unchanged():
    e = G1PeriodicV3(V3Stage())
    assert e.state_dim == STATE_DIM and e.privileged_dim == PRIVILEGED_DIM and e.perturbation is None
    # No history: the history update must keep an empty (0, 93) buffer.
    empty = jnp.zeros((0, FRAME_DIM))
    assert e._next_history(empty, jnp.zeros(STATE_DIM), jax.random.PRNGKey(0)).shape == (0, FRAME_DIM)
    assert e._initial_history(jnp.zeros(STATE_DIM), jax.random.PRNGKey(0)).shape == (0, FRAME_DIM)


def test_trainer_history_resolution():
    from scripts.train import resolve_history
    rec = {'history': {'steps': 5, 'source': 'noise'}}
    assert resolve_history(None, None, rec, eval_only=True) == dict(steps=5, source='noise', scan=False)
    assert resolve_history(None, None, {}, eval_only=False) == dict(steps=0, source='real', scan=False)
    assert resolve_history(5, 'real', {}, eval_only=False) == dict(steps=5, source='real', scan=False)
    assert resolve_history(None, None, {'history': {'steps': 0, 'scan': True}}, eval_only=True)['scan']
    with pytest.raises(ValueError):
        resolve_history(None, None, {'history': {'steps': 0, 'scan': True}}, eval_only=True, scan=False)
    with pytest.raises(ValueError):
        resolve_history(3, None, rec, eval_only=True)


def _save_tiny_checkpoint(path, hidden=(8,)):
    from brax.training.acme import running_statistics, specs
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    from scripts.train import m1_network_factory, network_spec
    spec = network_spec(hidden, hidden, PRIVILEGED)
    sizes = {'state': (STATE_DIM,), PRIVILEGED: (PRIVILEGED_DIM,)}
    factory = m1_network_factory(spec)
    nets = factory(sizes, 29, preprocess_observations_fn=running_statistics.normalize)
    key = jax.random.PRNGKey(0)
    norm = running_statistics.init_state({k: specs.Array(v, jnp.dtype('float32')) for k, v in sizes.items()})
    batch = {k: jax.random.normal(jax.random.fold_in(key, i), (64,) + v) * (1 + i) + 3.
             for i, (k, v) in enumerate(sizes.items())}
    norm = running_statistics.update(norm, batch)
    params = (norm, nets.policy_network.init(key), nets.value_network.init(key))
    config = ppo_checkpoint.network_config(sizes, 29, True, factory)
    ppo_checkpoint.save(path, 1, params, config)
    return path / '000000000001', nets


@pytest.mark.parametrize('copy_stats', [False, True])
def test_expand_checkpoint_keeps_outputs_and_sets_stats(tmp_path, copy_stats):
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    src, nets = _save_tiny_checkpoint(tmp_path / 'src')
    dst = tmp_path / 'dst' / '000000000001'
    cmd = [sys.executable, str(ROOT / 'scripts/expand_obs_checkpoint.py'), '--src', str(src), '--dst', str(dst),
           '--insert-at', str(STATE_DIM), '--history-steps', str(K)] + (['--stats-from-source'] if copy_stats else [])
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
    norm0, pol0, val0 = ppo_checkpoint.load(src)
    norm1, pol1, val1 = ppo_checkpoint.load(dst)
    n = K * FRAME_DIM
    cfg = json.loads((dst / 'ppo_network_config.json').read_text())
    from scripts.train import checkpoint_obs_dims
    assert checkpoint_obs_dims(dst) == {'state': STATE_DIM + n, PRIVILEGED: PRIVILEGED_DIM + n}
    new = slice(STATE_DIM, STATE_DIM + n)
    for key in ('state', PRIVILEGED):
        mean1, std1 = np.asarray(norm1.mean[key]), np.asarray(norm1.std[key])
        if copy_stats:
            np.testing.assert_allclose(mean1[new], np.tile(np.asarray(norm0.mean[key])[list(HISTORY_SOURCE)], K))
        else:
            np.testing.assert_allclose(mean1[new], 0.)
            np.testing.assert_allclose(std1[new], 1.)
    rng = np.random.default_rng(0)
    obs0 = {'state': rng.normal(size=(4, STATE_DIM)), PRIVILEGED: rng.normal(size=(4, PRIVILEGED_DIM))}
    obs1 = {k: np.concatenate([v[:, :STATE_DIM], rng.normal(size=(4, n)) * 5, v[:, STATE_DIM:]], axis=1)
            for k, v in obs0.items()}
    # Full float32 matmuls: on GPU the default (TF32) rounding differs between input sizes by ~1e-3.
    with jax.default_matmul_precision('highest'):
        np.testing.assert_allclose(nets.policy_network.apply(norm0, pol0, obs0),
                                   nets.policy_network.apply(norm1, pol1, obs1), atol=1e-5)
        np.testing.assert_allclose(nets.value_network.apply(norm0, val0, obs0),
                                   nets.value_network.apply(norm1, val1, obs1), atol=1e-5)
