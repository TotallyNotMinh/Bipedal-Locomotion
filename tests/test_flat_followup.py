"""CPU-only handoff fixtures; no GPU libraries or training subprocesses."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.run_campaign import checkpoint_sha256, file_sha256


def complete_upstream(plan):
    root = Path(plan['upstream_campaign'])
    stage = dict(plan['stages'][0], id='F1_continue_41920000', block_steps=40896000, max_blocks=1)
    stage_file = put(root / 'stages' / (stage['id'] + '.json'), stage)
    config = dict(version=1, seed=42, stages=[stage], maximum_new_training_steps=41920000,
                  initial_checkpoint={'inherited_steps': 15360000})
    config_path = put(root / 'campaign.json', config)
    checkpoint = root / 'runs' / 'F1_continue_41920000-block-01' / 'checkpoints' / '000040896000'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'fixture-only').write_bytes(b'checkpoint protocol fixture, NOT training')
    trial = dict(finite=True, success=True, survived_steps=1000,
                 first_termination_step=None, segments=[{'passed': True}])
    report = dict(stage_id=stage['id'], smoke=False, checkpoint=str(checkpoint),
                  checkpoint_sha256=checkpoint_sha256(checkpoint),
                  stage_config_sha256=file_sha256(stage_file), trials=100, horizon_steps=1000,
                  dt_seconds=.02, command_frame='world_xy', gate_errors=[], passed=True,
                  checkpoint_metadata=dict(smoke=False, actor_observation_dim=103, action_dim=29),
                  cases=[dict(id='stand', passed=True, trials=100, successes=100,
                              per_trial=[trial] * 100)])
    report_path = put(root / 'evaluations' / 'F1_continue_41920000-block-01' / 'report.json', report)
    proof = dict(report=str(report_path), report_sha256=file_sha256(report_path), passed=True,
                 stage_config_sha256=file_sha256(stage_file), checkpoint=str(checkpoint),
                 checkpoint_sha256=checkpoint_sha256(checkpoint), stage_id=stage['id'], block=1)
    state = dict(phase='complete', terminal=True, active=None, needs_recovery=False,
                 started_at=1000., dispatch_started_at=1001., stage_id=stage['id'], block=1,
                 config_sha256=file_sha256(config_path), checkpoint=str(checkpoint),
                 checkpoint_sha256=checkpoint_sha256(checkpoint), inherited_steps=15360000,
                 global_new_steps=41920000, last_block_evaluations=[proof])
    put(root / 'state.json', state)
    return state, report_path, report


class ChildFixture:
    """Records the contract and persists a real terminal child state."""
    def __init__(self, calls, phase='complete'):
        self.calls, self.phase = calls, phase

    def __call__(self, config_path):
        self.path = Path(config_path)
        self.calls.append(self.path)
        return self

    def run(self):
        config = json.loads(self.path.read_text())
        result = dict(phase=self.phase, terminal=True, needs_recovery=False)
        if self.phase == 'stopped':
            result['stop_reason'] = 'cutoff: fixture child guard'
        put(Path(config['output_dir']) / 'state.json', result)
        return result


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def handoff(tmp_path):
    repo = tmp_path / 'source'
    (repo / 'scripts').mkdir(parents=True)
    for name in ('train_kaggle.py', 'evaluate_campaign.py'):
        (repo / 'scripts' / name).write_text('# CPU fixture only\n')
    upstream = tmp_path / 'upstream'
    state = dict(terminal=False, phase='training', started_at=1000., global_new_steps=0)
    put(upstream / 'state.json', state)
    stages = [dict(id=name, terrain='flat', num_envs=128, checkpoints=25,
                   block_steps=20480000, max_blocks=None, difficulty=0,
                   categories=['flat'], category_weights=[1.], category_difficulties={'flat': 0},
                   command=dict(zero_probability=.3, speed_bins=[[.1, .4]],
                                headings_deg=[0], resample_steps=200),
                   eval_cases=[dict(id='stand', command=[0, 0, 0])],
                   eval_trials=100, eval_horizon_steps=1000)
              for name in ('F2', 'F3', 'F4')]
    plan = dict(upstream_campaign=str(upstream), output_dir=str(tmp_path / 'followup'),
                repo=str(repo), python=sys.executable,
                deadline_at=datetime.fromtimestamp(1000 + 168 * 3600, timezone.utc).isoformat(),
                min_free_gb=15, stages=stages, monitor_job_id='e9226f0afe3e', poll_seconds=10,
                expected_upstream_new_steps=41920000)
    path = put(tmp_path / 'plan.json', plan)
    return path, plan


def test_waiting_is_read_only_and_deadline_bounded(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    upstream = Path(plan['upstream_campaign'])
    before = {str(p): p.read_bytes() for p in upstream.rglob('*') if p.is_file()}
    calls, now = [], [1001.]
    def sleeper(seconds):
        assert seconds == 10
        saved = json.loads((Path(plan['output_dir']) / 'state.json').read_text())
        assert saved['phase'] == 'waiting_upstream' and saved['terminal'] is False
        now[0] = 1000 + 168 * 3600
    controller = FollowupController(path, runner_factory=lambda p: calls.append(p),
                                    clock=lambda: now[0], sleep=sleeper, free_gb=lambda p: 100)
    result = controller.run()
    assert result['phase'] == 'stopped' and 'cutoff' in result['stop_reason']
    assert calls == [] and not (Path(plan['output_dir']) / 'campaign').exists()
    assert {str(p): p.read_bytes() for p in upstream.rglob('*') if p.is_file()} == before


def test_verified_handoff_pins_checkpoint_and_mirrors_child(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    parent, report_path, report = complete_upstream(plan)
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls), clock=lambda: 1002.,
                                free_gb=lambda p: 100).run()
    assert result['phase'] == 'complete' and result['terminal'] is True
    assert calls == [Path(plan['output_dir']) / 'campaign' / 'campaign.json']
    child = json.loads(calls[0].read_text())
    assert child['initial_checkpoint'] == dict(path=parent['checkpoint'],
            sha256=report['checkpoint_sha256'], inherited_steps=15360000 + 41920000)
    assert child['stages'] == plan['stages']
    assert child['skip_pilot'] is True and child['pilot_steps'] == 0
    assert child['repeat_until_pass'] is True and child['promotion_checkpoints'] == 1
    assert child['stop_at'] == plan['deadline_at'] and child['deadline_hours'] == 168
    assert child['maximum_new_training_steps'] is None
    assert child['min_free_gb'] == 15 and child['seed'] == 42
    assert result['dispatch_proof']['report_sha256'] == file_sha256(report_path)
    assert result['dispatch_proof']['child_config_sha256'] == file_sha256(calls[0])
    assert result['active_campaign'] == str(calls[0].parent)
    assert json.loads((Path(plan['output_dir']) / 'state.json').read_text()) == result


def test_completed_restart_is_idempotent(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    complete_upstream(plan)
    calls = []
    kwargs = dict(runner_factory=ChildFixture(calls), clock=lambda: 1002., free_gb=lambda p: 100)
    result = FollowupController(path, **kwargs).run()
    assert FollowupController(path, **kwargs).run() == result
    assert len(calls) == 1


@pytest.mark.parametrize('phase', ['running', 'dispatching'])
def test_ambiguous_restart_requires_recovery_without_dispatch(handoff, phase):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    complete_upstream(plan)
    saved = dict(phase=phase, terminal=False, config_sha256=file_sha256(path),
                 upstream_campaign=plan['upstream_campaign'],
                 downstream_campaign=str(Path(plan['output_dir']) / 'campaign'))
    put(Path(plan['output_dir']) / 'state.json', saved)
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls), clock=lambda: 1002.,
                                free_gb=lambda p: 100).run()
    assert result['phase'] == 'error' and result['terminal'] is True
    assert result['needs_recovery'] is True and calls == []


@pytest.mark.parametrize('phase', ['quality_failed', 'stopped', 'error'])
def test_failed_upstream_is_terminal_blocked_without_bypass(handoff, phase):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    root = Path(plan['upstream_campaign'])
    put(root / 'state.json', dict(phase=phase, terminal=True, started_at=1000.))
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls), clock=lambda: 1002.,
                                free_gb=lambda p: 100).run()
    assert result['phase'] == 'blocked_upstream' and result['terminal'] is True
    assert phase in result['stop_reason'] and calls == []
    assert not (Path(plan['output_dir']) / 'campaign').exists()


@pytest.mark.parametrize('change', ['naive_deadline', 'relative_output', 'overlap', 'small_disk',
    'bad_poll', 'wrong_order', 'wrong_steps', 'extra_envs', 'extra_saves', 'bounded_blocks',
    'extra_trials', 'short_horizon', 'source_is_upstream', 'wrong_upstream_budget', 'missing_upstream_budget'])
def test_plan_rejects_unauthorized_or_unsafe_contract(handoff, change):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    if change == 'naive_deadline': plan['deadline_at'] = '2030-01-01T00:00:00'
    elif change == 'relative_output': plan['output_dir'] = 'relative'
    elif change == 'overlap': plan['output_dir'] = plan['upstream_campaign']
    elif change == 'small_disk': plan['min_free_gb'] = 1
    elif change == 'bad_poll': plan['poll_seconds'] = 0
    elif change == 'wrong_order': plan['stages'].reverse()
    elif change == 'wrong_steps': plan['stages'][0]['block_steps'] = 40960000
    elif change == 'extra_envs': plan['stages'][0]['num_envs'] = 256
    elif change == 'extra_saves': plan['stages'][0]['checkpoints'] = 50
    elif change == 'bounded_blocks': plan['stages'][0]['max_blocks'] = 8
    elif change == 'extra_trials': plan['stages'][0]['eval_trials'] = 200
    elif change == 'short_horizon': plan['stages'][0]['eval_horizon_steps'] = 999
    elif change == 'source_is_upstream': plan['repo'] = plan['upstream_campaign']
    elif change == 'wrong_upstream_budget': plan['expected_upstream_new_steps'] = 1
    elif change == 'missing_upstream_budget': plan.pop('expected_upstream_new_steps')
    put(path, plan)
    with pytest.raises(ValueError):
        FollowupController(path)


def test_waiting_heartbeat_reports_observed_upstream(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    put(Path(plan['upstream_campaign']) / 'state.json', dict(terminal=False, phase='training',
         started_at=1000., updated_at=990.))
    now = [1002.]
    def sleep(seconds):
        saved = json.loads((Path(plan['output_dir']) / 'state.json').read_text())
        if now[0] >= 1062:
            assert saved['heartbeat_at'] == now[0]
            assert saved['upstream_phase'] == 'training' and saved['upstream_updated_at'] == 990.
            (Path(plan['output_dir']) / 'STOP').touch()
        now[0] += seconds
    result = FollowupController(path, clock=lambda: now[0], sleep=sleep, free_gb=lambda p: 100).run()
    assert result['phase'] == 'stopped' and 'STOP' in result['stop_reason']


def test_signal_stops_waiting_and_restores_handlers(handoff):
    import os
    import signal
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    previous = signal.getsignal(signal.SIGTERM)
    def sleep(seconds):
        assert signal.getsignal(signal.SIGTERM) != previous
        os.kill(os.getpid(), signal.SIGTERM)
    result = FollowupController(path, clock=lambda: 1002.,
        sleep=sleep, free_gb=lambda p: 100).run()
    assert result['phase'] == 'stopped' and 'signal' in result['stop_reason']
    assert signal.getsignal(signal.SIGTERM) == previous
    assert not (Path(plan['output_dir']) / 'campaign').exists()


def test_cli_honors_cutoff_without_dispatch(handoff):
    import subprocess
    path, plan = handoff
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_flat_followup.py'
    result = subprocess.run([sys.executable, str(script), '--config', str(path)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 4
    assert json.loads(result.stdout)['phase'] == 'stopped'
    assert not (Path(plan['output_dir']) / 'campaign').exists()


@pytest.mark.parametrize('corruption', ['missing_report', 'stale_report', 'report_hash', 'checkpoint_bytes',
    'config_hash', 'stage_bytes', 'bad_steps', 'bad_inheritance', 'wrong_stage', 'extra_proof',
    'proof_failed', 'checkpoint_state', 'proof_stage_hash', 'smoke', 'passed_integer', 'failed_gate',
    'trials', 'horizon', 'missing_case', 'duplicate_case', 'case_pass_integer', 'missing_trials',
    'nonfinite_trial', 'nonfinite_metric', 'success_count', 'trial_failure', 'metadata_smoke', 'gate_errors'])
def test_bad_or_missing_final_evidence_never_promotes(handoff, corruption):
    import os
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    state, report_path, report = complete_upstream(plan)
    root = Path(plan['upstream_campaign'])
    proof = state['last_block_evaluations'][0]
    if corruption == 'missing_report': report_path.unlink()
    elif corruption == 'stale_report': os.utime(report_path, (0, 0))
    elif corruption == 'report_hash': report_path.write_text(report_path.read_text() + '\n')
    elif corruption == 'checkpoint_bytes': (Path(state['checkpoint']) / 'fixture-only').write_bytes(b'changed')
    elif corruption == 'config_hash': state['config_sha256'] = '0' * 64
    elif corruption == 'stage_bytes': (root / 'stages' / (state['stage_id'] + '.json')).write_text('{}')
    elif corruption == 'bad_steps': state['global_new_steps'] -= 1
    elif corruption == 'bad_inheritance': state['inherited_steps'] -= 1
    elif corruption == 'wrong_stage': state['stage_id'] = 'F1'
    elif corruption == 'extra_proof': state['last_block_evaluations'].append(dict(proof))
    elif corruption == 'proof_failed': proof['passed'] = False
    elif corruption == 'checkpoint_state': state['checkpoint_sha256'] = '0' * 64
    elif corruption == 'proof_stage_hash': proof['stage_config_sha256'] = '0' * 64
    else:
        if corruption == 'smoke': report['smoke'] = True
        elif corruption == 'passed_integer': report['passed'] = 1
        elif corruption == 'failed_gate': report['passed'] = False
        elif corruption == 'trials': report['trials'] = 200
        elif corruption == 'horizon': report['horizon_steps'] = 999
        elif corruption == 'missing_case': report['cases'] = []
        elif corruption == 'duplicate_case': report['cases'].append(dict(report['cases'][0]))
        elif corruption == 'case_pass_integer': report['cases'][0]['passed'] = 1
        elif corruption == 'missing_trials': report['cases'][0]['per_trial'].pop()
        elif corruption == 'nonfinite_trial': report['cases'][0]['per_trial'][0]['finite'] = False
        elif corruption == 'nonfinite_metric': report['cases'][0]['per_trial'][0]['metric'] = float('inf')
        elif corruption == 'success_count': report['cases'][0]['successes'] = 99
        elif corruption == 'trial_failure': report['cases'][0]['per_trial'][0]['success'] = False
        elif corruption == 'metadata_smoke': report['checkpoint_metadata']['smoke'] = True
        elif corruption == 'gate_errors': report['gate_errors'] = ['nonfinite_trial:stand']
        put(report_path, report)
        proof['report_sha256'] = file_sha256(report_path)
    put(root / 'state.json', state)
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls), clock=lambda: 1002.,
                                free_gb=lambda p: 100).run()
    assert result['phase'] == 'error' and result['terminal'] is True
    assert result['error'] and calls == []
    assert not (Path(plan['output_dir']) / 'campaign').exists()


def test_waiting_rejects_deadline_not_anchored_to_upstream(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    put(Path(plan['upstream_campaign']) / 'state.json',
        dict(terminal=False, phase='training', started_at=999.))
    sleeps = []
    result = FollowupController(path, clock=lambda: 1002., sleep=lambda n: sleeps.append(n) or
        (_ for _ in ()).throw(AssertionError('Must fail before sleeping')), free_gb=lambda p: 100).run()
    assert result['phase'] == 'error' and 'Deadline' in result['error'] and sleeps == []


def test_signal_during_child_construction_does_not_start_child(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    complete_upstream(plan)
    calls = []
    class NotStarted:
        def run(self):
            calls.append('ran')
            raise AssertionError('Child must not start after outer signal')
    def factory(child_path):
        controller.request_stop()
        return NotStarted()
    controller = FollowupController(path, runner_factory=factory, clock=lambda: 1002., free_gb=lambda p: 100)
    result = controller.run()
    assert result['phase'] == 'stopped' and 'signal' in result['stop_reason'] and calls == []


@pytest.mark.parametrize('phase', ['quality_failed', 'stopped', 'error'])
def test_outer_mirrors_real_persisted_child_terminal_phase(handoff, phase):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    complete_upstream(plan)
    result = FollowupController(path, runner_factory=ChildFixture([], phase), clock=lambda: 1002.,
                                free_gb=lambda p: 100).run()
    assert result['phase'] == phase and result['terminal'] is True
    if phase == 'stopped': assert result['stop_reason'] == 'cutoff: fixture child guard'


def test_lifetime_lock_rejects_contender_without_rewriting_state(handoff):
    from scripts.run_flat_followup import FollowupController, CampaignLocked
    path, plan = handoff
    complete_upstream(plan)
    child = ChildFixture([])
    original = child.run
    def run():
        state_file = Path(plan['output_dir']) / 'state.json'
        before = state_file.read_bytes()
        with pytest.raises(CampaignLocked):
            FollowupController(path).run()
        assert state_file.read_bytes() == before
        return original()
    child.run = run
    assert FollowupController(path, runner_factory=child, clock=lambda: 1002.,
                               free_gb=lambda p: 100).run()['phase'] == 'complete'


@pytest.mark.parametrize('guard', ['STOP', 'disk'])
def test_outer_guard_stops_before_verifying_or_starting_child(handoff, guard):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    complete_upstream(plan)
    output = Path(plan['output_dir'])
    output.mkdir()
    if guard == 'STOP': (output / 'STOP').touch()
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls), clock=lambda: 1002.,
                                free_gb=lambda p: 14 if guard == 'disk' else 100).run()
    assert result['phase'] == 'stopped' and guard in result['stop_reason'] and calls == []
    assert not (output / 'campaign').exists()


def test_real_child_runner_repeats_failed_stage_without_pilot(handoff):
    from scripts.run_flat_followup import FollowupController
    from scripts.run_campaign import CampaignRunner
    path, plan = handoff
    complete_upstream(plan)
    calls, outcomes = [], iter([False, True, True, True])
    def command(argv, *, cwd, log_path, on_tick, on_pid):
        calls.append(argv)
        on_pid(12345)
        on_tick()
        stage_file = Path(argv[argv.index('--stage-config') + 1])
        stage = json.loads(stage_file.read_text())
        out = Path(argv[argv.index('--output-dir') + 1])
        if argv[1].endswith('train_kaggle.py'):
            steps = int(argv[argv.index('--steps') + 1])
            for save in range(1, stage['checkpoints'] + 1):
                checkpoint = out / 'checkpoints' / f'{steps * save // stage["checkpoints"]:012d}'
                checkpoint.mkdir(parents=True)
                (checkpoint / 'fixture-only').write_text(f'{len(calls)}:{save}')
        else:
            checkpoint = Path(argv[argv.index('--restore') + 1])
            passed = next(outcomes)
            put(out / 'report.json', dict(passed=passed, smoke=False, stage_id=stage['id'], gate_errors=[],
                checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_sha256(checkpoint),
                stage_config_sha256=file_sha256(stage_file), trials=100, horizon_steps=1000,
                cases=[dict(id=case['id'], passed=passed) for case in stage['eval_cases']]))
        return 0
    def factory(child_path):
        return CampaignRunner(child_path, command_runner=command, clock=lambda: 1002., free_gb=lambda p: 100)
    result = FollowupController(path, runner_factory=factory, clock=lambda: 1002., free_gb=lambda p: 100).run()
    assert result['phase'] == 'complete'
    training = [argv for argv in calls if argv[1].endswith('train_kaggle.py')]
    assert len(training) == 4
    assert [Path(argv[argv.index('--stage-config') + 1]).stem for argv in training] == ['F2', 'F2', 'F3', 'F4']
    assert all(argv[argv.index('--steps') + 1] == '20480000' and '--restore' in argv for argv in training)
    config = json.loads((Path(plan['output_dir']) / 'campaign' / 'campaign.json').read_text())
    assert config['stop_file'] == str(Path(plan['output_dir']) / 'STOP')
    child = json.loads((Path(plan['output_dir']) / 'campaign' / 'state.json').read_text())
    assert child['pilot_new_steps'] == 0 and child['max_new_steps'] is None
    assert child['global_new_steps'] == 4 * 20480000


def test_waiting_restart_safely_resumes_without_child_artifacts(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    output = Path(plan['output_dir'])
    put(output / 'state.json', dict(phase='waiting_upstream', terminal=False,
        upstream_campaign=plan['upstream_campaign'], downstream_campaign=str(output / 'campaign'),
        config_sha256=file_sha256(path), cli_pid=-1))
    def sleep(seconds):
        (output / 'STOP').touch()
    result = FollowupController(path, clock=lambda: 1002., sleep=sleep, free_gb=lambda p: 100).run()
    assert result['phase'] == 'stopped' and result['cli_pid'] != -1
    assert not (output / 'campaign').exists()


def test_child_return_without_persisted_state_is_not_success(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    complete_upstream(plan)
    class Unproven:
        def run(self): return dict(phase='complete', terminal=True)
    result = FollowupController(path, runner_factory=lambda p: Unproven(),
                                clock=lambda: 1002., free_gb=lambda p: 100).run()
    assert result['phase'] == 'error' and result['needs_recovery'] is True


def test_plan_drift_on_restart_never_dispatches(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    output = Path(plan['output_dir'])
    put(output / 'state.json', dict(phase='waiting_upstream', terminal=False,
        upstream_campaign=plan['upstream_campaign'], downstream_campaign=str(output / 'campaign'),
        config_sha256='0' * 64))
    complete_upstream(plan)
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls),
                                clock=lambda: 1002., free_gb=lambda p: 100).run()
    assert result['phase'] == 'error' and 'plan changed' in result['error'] and calls == []


def test_consistently_changed_upstream_budget_cannot_override_authorized_steps(handoff):
    from scripts.run_flat_followup import FollowupController
    path, plan = handoff
    state, _, _ = complete_upstream(plan)
    root = Path(plan['upstream_campaign'])
    config_path = root / 'campaign.json'
    config = json.loads(config_path.read_text())
    config['maximum_new_training_steps'] = 1
    put(config_path, config)
    state.update(global_new_steps=1, config_sha256=file_sha256(config_path))
    put(root / 'state.json', state)
    calls = []
    result = FollowupController(path, runner_factory=ChildFixture(calls),
                                clock=lambda: 1002., free_gb=lambda p: 100).run()
    assert result['phase'] == 'error' and result['terminal'] is True
    assert calls == [] and not (Path(plan['output_dir']) / 'campaign').exists()

