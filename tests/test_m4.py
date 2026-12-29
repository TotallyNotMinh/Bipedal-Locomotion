"""M4: observation-action history in the env, history-encoder actor, S1-S3 curriculum options."""

import json
from pathlib import Path
import sys

import jax
from jax import numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
O, A, H = 106, 29, 5


# ---------------------------------------------------------------- env history
@pytest.fixture(scope='module')
def rollout():
    """obs dicts and actions of 5 training-wrapper steps with 3-step episodes."""
    from src.envs.g1_m1 import training_wrapper
    from src.envs.g1_v3 import G1PeriodicV3, V3Stage
    env = training_wrapper(G1PeriodicV3(V3Stage(), history=H), 3, 1)
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    step = jax.jit(env.step)
    actions = np.random.default_rng(0).uniform(-0.3, 0.3, (5, 2, A)).astype(np.float32)
    obs = [jax.device_get(state.obs)]
    for a in actions:
        state = step(state, jnp.asarray(a))
        obs.append(jax.device_get(state.obs))
    return obs, actions


def split(x):
    return x[:, :O], x[:, O:].reshape(-1, H, O + A)


def test_history_starts_empty(rollout):
    obs, _ = rollout
    assert obs[0]['state'].shape == (2, O + H * (O + A))
    assert not split(obs[0]['state'])[1].any()


def test_history_holds_past_pairs_oldest_first_without_current_step(rollout):
    obs, actions = rollout
    hist = split(obs[2]['state'])[1]
    assert not hist[:, :3].any()
    for slot, t in ((3, 0), (4, 1)):
        np.testing.assert_array_equal(hist[:, slot, :O], split(obs[t]['state'])[0])
        np.testing.assert_array_equal(hist[:, slot, O:], actions[t])


def test_history_is_cleared_at_episode_end_but_kept_in_the_final_observation(rollout):
    obs, actions = rollout
    assert not split(obs[3]['state'])[1].any()
    np.testing.assert_array_equal(split(obs[3]['timeout_state'])[1][:, -1, O:], actions[2])
    after = split(obs[4]['state'])[1]
    assert not after[:, :4].any()
    np.testing.assert_array_equal(after[:, 4, O:], actions[3])


def test_critic_input_has_no_history(rollout):
    obs, _ = rollout
    assert obs[2]['privileged_state'].shape == (2, 224)
    np.testing.assert_array_equal(obs[2]['privileged_state'][:, :O], split(obs[2]['state'])[0])


def test_terrain_env_supports_history():
    import yaml
    from src.envs.g1_v3 import V3Stage
    from src.envs.g1_v3_terrain import G1PeriodicV3Terrain
    env = G1PeriodicV3Terrain(V3Stage(), yaml.safe_load((ROOT / 'configs/terrain.yaml').read_text()), 0.25,
                              history=H)
    assert jax.eval_shape(env.reset, jax.random.PRNGKey(0)).obs['state'].shape == (O + H * (O + A),)


# -------------------------------------------------------------------- network
SIZES = {'state': (O + H * (O + A),), 'privileged_state': (224,)}
SPEC = dict(policy_hidden_layer_sizes=(512, 256, 128), value_hidden_layer_sizes=(512, 256, 128),
            policy_obs_key='state', value_obs_key='privileged_state')


def make(sizes, factory):
    from brax.training.acme import running_statistics, specs
    nets = factory(sizes, A, preprocess_observations_fn=running_statistics.normalize)
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    norm = running_statistics.init_state({k: specs.Array(v, jnp.dtype('float32')) for k, v in sizes.items()})
    return nets, (norm, nets.policy_network.init(k1), nets.value_network.init(k2))


def m4_factory():
    import functools
    from src.envs.m4_network import make_m4_networks
    return functools.partial(make_m4_networks, **SPEC)


def count(tree):
    return sum(int(np.prod(x.shape)) for x in jax.tree.leaves(tree))


def test_m4_parameter_counts():
    _, (_, policy, value) = make(SIZES, m4_factory())
    # encoder 675-128-32 (90,656) + actor 138-512-256-128-58 (242,874)
    assert count(policy) == 333_530
    # the critic is the same 224-512-256-128-1 network the other models use
    assert count(value) == 279_553


def test_m4_policy_uses_both_history_and_current_observation():
    nets, (norm, policy, _) = make(SIZES, m4_factory())
    x = jnp.ones((3, SIZES['state'][0]))
    base = nets.policy_network.apply(norm, policy, {'state': x})
    assert base.shape == (3, 2 * A)
    for index in (0, O):
        changed = nets.policy_network.apply(norm, policy, {'state': x.at[:, index].set(5.)})
        assert float(jnp.abs(changed - base).max()) > 1e-4


def save(path, sizes, factory):
    from brax.training.agents.ppo import checkpoint
    nets, params = make(sizes, factory)
    checkpoint.save(path, 1, params, checkpoint.network_config(sizes, A, True, factory))
    return nets, params, path / '000000000001'


def test_m4_checkpoint_round_trip_gives_the_same_action(tmp_path):
    from brax.training.agents.ppo import networks
    from src.envs.m4_network import checkpoint_history, load_policy
    nets, params, path = save(tmp_path, SIZES, m4_factory())
    obs = {'state': jax.random.normal(jax.random.PRNGKey(3), SIZES['state'])}
    key = jax.random.PRNGKey(4)
    expected, _ = networks.make_inference_fn(nets)(params, deterministic=True)(obs, key)
    actual, _ = load_policy(path)(obs, key)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert checkpoint_history(path) == H


@pytest.mark.parametrize('state_dim', [103, 106])
def test_loader_still_reads_plain_mlp_checkpoints(tmp_path, state_dim):
    from scripts.train_kaggle import m1_network_factory
    from src.envs.m4_network import checkpoint_history, load_policy
    _, _, path = save(tmp_path, {'state': (state_dim,)}, m1_network_factory())
    action, _ = load_policy(path)({'state': jnp.zeros(state_dim)}, jax.random.PRNGKey(0))
    assert action.shape == (A,) and checkpoint_history(path) == 0


# ----------------------------------------------------------------- curriculum
def run_curriculum(monkeypatch, tmp_path, passing, *args):
    """Runs the supervisor with training / evaluation processes replaced; returns (code, state, train commands)."""
    import run_v3_curriculum as cur
    commands = []

    def fake_call(cmd, **_):
        out = Path(cmd[cmd.index('--output-dir') + 1])
        out.mkdir(parents=True)
        if '--eval-only' in cmd:
            (out / 'tracking.json').write_text(json.dumps(dict(
                trials=100, survival_rate=1. if passing else 0., mean_tracking_error_mps=0.,
                mean_avg1s_tracking_error_mps=0., flight_fraction=0.3, double_support_fraction=0.,
                per_trial=[dict(survived_steps=1000)])))
        else:
            commands.append(cmd)
            (out / 'checkpoints/000000000001').mkdir(parents=True)
        return 0

    monkeypatch.setattr(cur.subprocess, 'call', fake_call)
    monkeypatch.setattr(sys, 'argv', ['run_v3_curriculum.py', '--run-dir', str(tmp_path), *args])
    code = cur.main()
    return code, json.loads((tmp_path / 'state.json').read_text()), commands


def stages(commands):
    return [Path(c[c.index('--v3-stage') + 1]).stem.removeprefix('periodic_v3_') for c in commands]


def test_default_curriculum_still_stops_when_a_stage_does_not_improve(monkeypatch, tmp_path):
    code, state, commands = run_curriculum(monkeypatch, tmp_path, False)
    assert code == 2 and state['stage'] == 'S1' and len(commands) == 4  # first block + patience 3
    assert '--model' not in commands[0]


def test_gate_promotion_ends_after_last_stage(monkeypatch, tmp_path):
    code, state, commands = run_curriculum(monkeypatch, tmp_path, True, '--last-stage', 'S3', '--model', 'M4')
    assert code == 0 and state['stage'] == 'DONE' and stages(commands) == ['S1', 'S2', 'S3']
    assert all(c[c.index('--model') + 1] == 'M4' for c in commands)


def test_gate_or_cap_moves_on_and_records_stages_that_did_not_pass(monkeypatch, tmp_path):
    code, state, commands = run_curriculum(monkeypatch, tmp_path, False, '--last-stage', 'S3', '--promote',
                                           'gate-or-cap', '--stage-blocks', '5', '3', '2', '--s2-loose-blocks', '2')
    assert code == 0 and state['not_passed'] == ['S1', 'S2', 'S3']
    assert stages(commands) == ['S1'] * 5 + ['S2_loose'] * 2 + ['S2'] + ['S3'] * 2


def test_fixed_budget_trains_every_block_even_when_gates_pass(monkeypatch, tmp_path):
    _, state, commands = run_curriculum(monkeypatch, tmp_path, True, '--last-stage', 'S3', '--promote', 'fixed',
                                        '--stage-blocks', '2', '1', '2')
    assert stages(commands) == ['S1', 'S1', 'S2', 'S3', 'S3'] and state['not_passed'] == []


def test_eval_jobs_runs_gate_tests_concurrently_with_the_same_results(monkeypatch, tmp_path):
    import threading
    import run_v3_curriculum as cur
    both_running = threading.Barrier(2, timeout=5)  # breaks unless two tests overlap

    def fake_call(cmd, **_):
        out = Path(cmd[cmd.index('--output-dir') + 1])
        if out.name in ('eval_stand', 'eval_fwd0p2'):
            both_running.wait()
        out.mkdir(parents=True)
        (out / 'tracking.json').write_text(json.dumps(dict(
            trials=100, survival_rate=1., mean_tracking_error_mps=0., per_trial=[dict(survived_steps=1000)])))
        return 1 if out.name == 'eval_fwd0p5' else 0

    monkeypatch.setattr(cur.subprocess, 'call', fake_call)
    results = cur.evaluate(tmp_path, tmp_path, 'ckpt', 'stage.json', cur.CASES['S1'], jobs=2)
    assert list(results) == ['stand', 'fwd0p2', 'fwd0p5']
    assert [r['passed'] for r in results.values()] == [True, True, False]


def test_s2_loose_only_changes_tracking_strictness():
    load = lambda n: json.loads((ROOT / f'configs/stages/periodic_v3_{n}.json').read_text())
    tight, loose = load('S2'), load('S2_loose')
    assert loose.pop('gait_overrides') == {'track_sigma_min': 0.25, 'track_sigma_gain': 0.2}
    tight.pop('gait_overrides')
    assert {**loose, 'description': ''} == {**tight, 'description': ''}
