"""CPU-only protocol fixtures: no trainer imports, GPU access, or real training."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def campaign(tmp_path):
    repo = tmp_path / 'snapshot'
    (repo / 'scripts').mkdir(parents=True)
    for name in ('train_kaggle.py', 'evaluate_campaign.py'):
        (repo / 'scripts' / name).write_text('# fixture only\n')
    stages = [dict(id=name, terrain='flat', num_envs=256, difficulty=0,
                   categories=['flat'], category_weights=[1], category_difficulties=[0],
                   command={'vx': [0.3, 0.5]}, eval_cases=[{'id': 'straight'}, {'id': 'turn'}],
                   block_steps=10240000, max_blocks=2, checkpoints=10)
              for name in ('first', 'second')]
    import sys
    config = dict(version=1, seed=42, python=sys.executable, repo=str(repo),
                  output_dir=str(tmp_path / 'output'), deadline_hours=168,
                  min_free_gb=0.001, pilot_steps=1024000, stages=stages)
    path = tmp_path / 'campaign.json'
    path.write_text(json.dumps(config))
    return path, config


class FixtureCommands:
    """Dependency-injected protocol double, not simulated training results."""
    def __init__(self, outcomes=()):
        self.calls = []
        self.outcomes = iter(outcomes)

    def __call__(self, argv, *, cwd, log_path, on_tick, on_pid):
        from scripts.run_campaign import checkpoint_sha256, file_sha256
        argv = list(map(str, argv))
        self.calls.append(argv)
        out = Path(argv[argv.index('--output-dir') + 1])
        assert out.is_dir() and not list(out.iterdir())
        on_pid(12345)
        on_tick()
        stage_file = Path(argv[argv.index('--stage-config') + 1])
        stage = json.loads(stage_file.read_text())
        if argv[1].endswith('train_kaggle.py'):
            steps = int(argv[argv.index('--steps') + 1])
            for save in range(1, stage['checkpoints'] + 1):
                ckpt = out / 'checkpoints' / f'{steps * save // stage["checkpoints"]:012d}'
                ckpt.mkdir(parents=True)
                (ckpt / 'fixture-protocol-only').write_text(f'{len(self.calls)}:{save}')
        else:
            ckpt = Path(argv[argv.index('--restore') + 1])
            passed = next(self.outcomes, True)
            report = dict(passed=passed, stage_id=stage['id'], smoke=False, gate_errors=[],
                          checkpoint_sha256=checkpoint_sha256(ckpt), checkpoint=str(ckpt),
                          stage_config_sha256=file_sha256(stage_file),
                          cases=[dict(id=case['id'], passed=passed) for case in stage['eval_cases']],
                          trials=int(argv[argv.index('--trials') + 1]),
                          horizon_steps=int(argv[argv.index('--horizon') + 1]))
            (out / 'report.json').write_text(json.dumps(report))
        return 0


def test_pilot_then_warm_started_blocks_gate_each_stage(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    commands = FixtureCommands([True, True])
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'complete'
    assert state['terminal'] is True
    assert state['stage_id'] == 'second' and state['block'] == 1
    assert state['pilot_new_steps'] == 1024000
    assert state['block_new_steps'] == 20480000
    assert state['global_new_steps'] == 21504000
    assert len(commands.calls) == 5
    pilot, block1, evaluation1, block2, evaluation2 = commands.calls
    assert '--restore' not in pilot
    assert '--require-gpu' in pilot and '--reward-profile' in pilot
    assert block1[block1.index('--restore') + 1].endswith('000001024000')
    assert block2[block2.index('--restore') + 1].endswith('000010240000')
    assert evaluation1[evaluation1.index('--trials') + 1] == '100'
    assert evaluation2[evaluation2.index('--horizon') + 1] == '1000'
    assert all(item['checkpoint_sha256'] for item in state['lineage'])
    assert state['lineage'][1]['parent_checkpoint_sha256'] == state['lineage'][0]['checkpoint_sha256']
    persisted = json.loads((Path(config['output_dir']) / 'state.json').read_text())
    assert persisted == state
    before = len(commands.calls)
    assert CampaignRunner(path, command_runner=commands).run() == state
    assert len(commands.calls) == before


def test_failed_quality_gate_stops_at_max_blocks(campaign):
    from scripts.run_campaign import CampaignRunner
    path, _ = campaign
    commands = FixtureCommands([False, False, True])
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'quality_failed'
    assert state['stage_id'] == 'first'
    assert state['block'] == 2 and state['terminal']
    assert len(commands.calls) == 5


@pytest.mark.parametrize('corruption', ['missing', 'wrong_stage', 'smoke', 'checkpoint_hash',
    'config_hash', 'checkpoint_path', 'missing_case', 'extra_case', 'duplicate_case',
    'case_failed', 'trials', 'horizon', 'passed_not_boolean', 'stale', 'checkpoint_mutated'])
def test_invalid_evaluation_cannot_promote(campaign, corruption):
    from scripts.run_campaign import CampaignRunner
    path, _ = campaign
    commands = FixtureCommands()
    def runner(argv, **kwargs):
        code = commands(argv, **kwargs)
        if str(argv[1]).endswith('evaluate_campaign.py'):
            report_path = Path(argv[argv.index('--output-dir') + 1]) / 'report.json'
            report = json.loads(report_path.read_text())
            if corruption == 'missing':
                report_path.unlink()
                return code
            if corruption == 'wrong_stage': report['stage_id'] = 'second'
            if corruption == 'smoke': report['smoke'] = True
            if corruption == 'checkpoint_hash': report['checkpoint_sha256'] = '0' * 64
            if corruption == 'config_hash': report['stage_config_sha256'] = '0' * 64
            if corruption == 'checkpoint_path': report['checkpoint'] = '/elsewhere'
            if corruption == 'missing_case': report['cases'].pop()
            if corruption == 'extra_case': report['cases'].append(dict(id='foreign', passed=True))
            if corruption == 'duplicate_case': report['cases'].append(report['cases'][0])
            if corruption == 'case_failed': report['cases'][0]['passed'] = False
            if corruption == 'trials': report['trials'] = 99
            if corruption == 'horizon': report['horizon_steps'] = 999
            if corruption == 'passed_not_boolean': report['passed'] = 1
            if corruption == 'checkpoint_mutated':
                (Path(report['checkpoint']) / 'fixture-protocol-only').write_text('changed')
            report_path.write_text(json.dumps(report))
            if corruption == 'stale':
                import os
                os.utime(report_path, (1, 1))
        return code
    state = CampaignRunner(path, command_runner=runner).run()
    assert state['phase'] == 'error'
    assert state['stage_id'] == 'first' and state['terminal']
    assert state['error']
    assert len(commands.calls) == 3


def test_lock_prevents_duplicate_submission(campaign):
    from scripts.run_campaign import CampaignRunner, CampaignLocked
    path, _ = campaign
    commands = FixtureCommands()
    def runner(argv, **kwargs):
        duplicate = FixtureCommands()
        with pytest.raises(CampaignLocked):
            CampaignRunner(path, command_runner=duplicate).run()
        assert not duplicate.calls
        return commands(argv, **kwargs)
    assert CampaignRunner(path, command_runner=runner).run()['phase'] == 'complete'


@pytest.mark.parametrize('status', ['dispatching', 'running', 'exited'])
def test_ambiguous_restart_requires_recovery(campaign, status):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    commands = FixtureCommands()
    def interrupted(argv, **kwargs):
        kwargs['on_pid'](12345)
        raise SystemExit('fixture supervisor crash')
    with pytest.raises(SystemExit):
        CampaignRunner(path, command_runner=interrupted).run()
    state_path = Path(config['output_dir']) / 'state.json'
    state = json.loads(state_path.read_text())
    state['active']['status'] = status
    state_path.write_text(json.dumps(state))
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'error'
    assert state['needs_recovery'] is True and state['terminal']
    assert not commands.calls


def test_restart_after_proved_training_dispatches_evaluation_not_training(campaign):
    from scripts.run_campaign import CampaignRunner
    path, _ = campaign
    commands = FixtureCommands()
    class CrashBeforeEvaluation(CampaignRunner):
        def evaluate(self, *args):
            raise SystemExit('fixture clean boundary crash')
    with pytest.raises(SystemExit):
        CrashBeforeEvaluation(path, command_runner=commands).run()
    assert len(commands.calls) == 2
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'complete'
    assert commands.calls[2][1].endswith('evaluate_campaign.py')
    assert len(commands.calls) == 5


def test_config_drift_is_rejected_without_dispatch(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    CampaignRunner(path, command_runner=FixtureCommands()).run()
    config['seed'] = 43
    path.write_text(json.dumps(config))
    commands = FixtureCommands()
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'error' and 'config' in state['error'].lower()
    assert not commands.calls


def test_promotion_requires_last_three_checkpoints_without_extra_training(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    config['promotion_checkpoints'] = 3
    config['stages'] = config['stages'][:1]
    config['stages'][0].update(eval_trials=120, eval_horizon_steps=1500)
    path.write_text(json.dumps(config))
    commands = FixtureCommands([True, False, True, True, True, True])
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'complete'
    assert state['block_new_steps'] == 20480000
    assert len(commands.calls) == 9
    evaluations = [c for c in commands.calls if c[1].endswith('evaluate_campaign.py')]
    assert len(evaluations) == 6
    expected_steps = ['000008192000', '000009216000', '000010240000'] * 2
    assert [Path(c[c.index('--restore') + 1]).name for c in evaluations] == expected_steps
    assert len({c[c.index('--output-dir') + 1] for c in evaluations}) == 6
    assert all(c[c.index('--trials') + 1] == '120' for c in evaluations)
    assert all(c[c.index('--horizon') + 1] == '1500' for c in evaluations)
    assert len(state['last_block_evaluations']) == 3


def test_three_checkpoint_gate_rejects_missing_saved_checkpoints(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    config['promotion_checkpoints'] = 3
    path.write_text(json.dumps(config))
    commands = FixtureCommands()
    def runner(argv, **kwargs):
        code = commands(argv, **kwargs)
        if len(commands.calls) == 2:
            import shutil
            checkpoints = Path(argv[argv.index('--output-dir') + 1]) / 'checkpoints'
            for checkpoint in sorted(checkpoints.iterdir())[:-1]:
                shutil.rmtree(checkpoint)
        return code
    state = CampaignRunner(path, command_runner=runner).run()
    assert state['phase'] == 'error' and len(commands.calls) == 2


@pytest.mark.parametrize('change', ['relative_repo', 'duplicate_stage', 'duplicate_case',
    'invalid_envs', 'bad_promotion', 'low_trials', 'short_horizon', 'nonquantized_steps'])
def test_config_validation_fails_closed(campaign, change):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    if change == 'relative_repo': config['repo'] = 'relative'
    if change == 'duplicate_stage': config['stages'][1]['id'] = 'first'
    if change == 'duplicate_case': config['stages'][0]['eval_cases'][1]['id'] = 'straight'
    if change == 'invalid_envs': config['stages'][0]['num_envs'] = 1
    if change == 'bad_promotion': config['promotion_checkpoints'] = 11
    if change == 'low_trials': config['stages'][0]['eval_trials'] = 99
    if change == 'short_horizon': config['stages'][0]['eval_horizon_steps'] = 999
    if change == 'nonquantized_steps': config['stages'][0]['block_steps'] += 1
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        CampaignRunner(path, command_runner=FixtureCommands())


@pytest.mark.parametrize('reason', ['disk', 'deadline', 'signal'])
@pytest.mark.parametrize('during_child', [False, True])
def test_resource_or_stop_guard_stops_without_retry(campaign, reason, during_child):
    from scripts.run_campaign import CampaignRunner
    path, _ = campaign
    clock = [1000.0]
    free = [100.0]
    commands = FixtureCommands()
    def trigger():
        if reason == 'disk': free[0] = 0.0
        if reason == 'deadline': clock[0] += 169 * 3600
        if reason == 'signal': supervisor.request_stop()
    def runner(argv, **kwargs):
        trigger()
        kwargs['on_tick']()
        pytest.fail('guard failed to stop child')
    supervisor = CampaignRunner(path, command_runner=runner if during_child else commands,
                                clock=lambda: clock[0], free_gb=lambda p: free[0])
    if not during_child:
        if reason == 'deadline':
            # Ensure the deadline advances after started_at is persisted.
            class DeadlineBeforeDispatch(CampaignRunner):
                def dispatch(self, *args):
                    trigger()
                    return super().dispatch(*args)
            supervisor = DeadlineBeforeDispatch(path, command_runner=commands,
                        clock=lambda: clock[0], free_gb=lambda p: free[0])
        else:
            trigger()
    state = supervisor.run()
    assert state['phase'] == 'stopped' and state['terminal']
    assert reason in state['stop_reason']
    assert state['global_new_steps'] == 0
    before = len(commands.calls)
    assert CampaignRunner(path, command_runner=commands).run()['phase'] == 'stopped'
    assert len(commands.calls) == before


def test_status_reads_only_matching_real_metric_records(campaign):
    from scripts.campaign_status import build_status, format_status
    path, config = campaign
    output = Path(config['output_dir'])
    metrics = output / 'runs' / 'first-block-01' / 'metrics.jsonl'
    metrics.parent.mkdir(parents=True)
    metrics.write_text('\n'.join(json.dumps(row) for row in [
        {'steps': 10, 'elapsed_seconds': 2},
        {'steps': 30, 'elapsed_seconds': 6},
        {'steps': 999, 'elapsed_seconds': 7, 'stage_id': 'foreign'},
    ]) + '\n{partial')
    state = dict(phase='training', terminal=False, stage_id='first', block=1, pid=123,
                 started_at=900, metrics_path=str(metrics), current_run='first-block-01',
                 current_target_steps=100, global_new_steps=1024000)
    state_path = output / 'state.json'
    state_path.write_text(json.dumps(state))
    before = {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
    status = build_status(path, now=1000)
    assert status['metric_steps'] == 30
    assert status['eta_seconds'] == 14
    assert status['elapsed_seconds'] == 100
    assert status['metric_age_seconds'] is not None
    assert status['terminal'] is False
    text = format_status(status)
    assert 'training' in text and '30' in text and 'ETA' in text
    assert 'TERMINAL=0' in text
    assert before == {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}


@pytest.mark.parametrize('rows', [[], [{'steps': 10, 'elapsed_seconds': 2}],
    [{'steps': 30, 'elapsed_seconds': 6}, {'steps': 10, 'elapsed_seconds': 7}]])
def test_status_has_no_eta_without_two_monotonic_matching_records(campaign, rows):
    from scripts.campaign_status import build_status
    _, config = campaign
    output = Path(config['output_dir'])
    output.mkdir()
    metrics = output / 'metrics.jsonl'
    metrics.write_text('\n'.join(map(json.dumps, rows)))
    (output / 'state.json').write_text(json.dumps(dict(phase='training', started_at=1,
        metrics_path=str(metrics), current_target_steps=100)))
    assert build_status(output, now=100)['eta_seconds'] is None


def test_status_marks_terminal_and_handles_startup(campaign):
    from scripts.campaign_status import build_status, format_status
    _, config = campaign
    output = Path(config['output_dir'])
    assert build_status(output)['phase'] == 'startup'
    assert not output.exists()
    output.mkdir()
    (output / 'state.json').write_text(json.dumps(dict(phase='quality_failed', started_at=1, ended_at=50)))
    status = build_status(output, now=100)
    assert status['terminal'] and status['eta_seconds'] is None
    assert status['elapsed_seconds'] == 49
    assert 'TERMINAL=1' in format_status(status)


def test_process_runner_streams_both_channels_and_ticks_during_silence(tmp_path, capsys):
    from scripts.run_campaign import ProcessCommands
    import os
    import sys
    log = tmp_path / 'child.log'
    ticks, pids = [], []
    def on_pid(pid):
        pids.append(pid)
        assert os.getpgid(pid) == pid
    code = ProcessCommands(poll_seconds=0.02)(
        [sys.executable, '-u', '-c', 'import time,sys;print("out");print("err",file=sys.stderr);time.sleep(0.1)'],
        cwd=str(tmp_path), log_path=log, on_tick=lambda: ticks.append(1), on_pid=on_pid)
    assert code == 0 and len(pids) == 1 and len(ticks) >= 3
    assert 'out' in log.read_text() and 'err' in log.read_text()
    captured = capsys.readouterr()
    assert 'out' in captured.out and 'err' in captured.out


def test_process_runner_terminates_child_group_on_guard_stop(tmp_path):
    from scripts.run_campaign import ProcessCommands, CampaignStopped
    import os
    import sys
    import time
    child_file = tmp_path / 'grandchild.pid'
    source = ('import subprocess,sys,time;'
              'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]);'
              f'open({str(child_file)!r},"w").write(str(p.pid));time.sleep(60)')
    parent = []
    def tick():
        if child_file.exists() and child_file.read_text():
            raise CampaignStopped('fixture stop')
    with pytest.raises(CampaignStopped):
        ProcessCommands(poll_seconds=0.02)([sys.executable, '-c', source],
            cwd=str(tmp_path), log_path=tmp_path / 'child.log', on_tick=tick, on_pid=parent.append)
    with pytest.raises(ProcessLookupError):
        os.kill(parent[0], 0)
    grandchild = int(child_file.read_text())
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        stat = Path(f'/proc/{grandchild}/stat')
        if not stat.exists() or stat.read_text().split()[2] == 'Z':
            break
        time.sleep(0.01)
    else:
        pytest.fail('grandchild still running after process group termination')


def test_heartbeat_during_child_jit_does_not_invent_steps(campaign, capsys):
    from scripts.run_campaign import CampaignRunner
    path, _ = campaign
    now = [1000.0]
    commands = FixtureCommands()
    def runner(argv, **kwargs):
        now[0] += 61
        return commands(argv, **kwargs)
    state = CampaignRunner(path, command_runner=runner, clock=lambda: now[0]).run()
    assert state['phase'] == 'complete'
    output = capsys.readouterr().out
    assert 'bước thực=?' in output
    assert 'training' in output
    assert state['max_new_steps'] == 41984000
    assert state['dispatched_new_steps'] == state['global_new_steps']
    assert state['metrics_path'].endswith('second-block-01/metrics.jsonl')


def test_cli_smoke_is_validation_only_and_monitor_is_script_only(campaign):
    import subprocess
    import sys
    path, config = campaign
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_campaign.py'),
                             '--config', str(path), '--smoke'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['dispatch'] is False
    assert not Path(config['output_dir']).exists()
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/campaign_status.py'),
                             '--campaign', str(path), '--json'], capture_output=True, text=True,
                            cwd=str(path.parent))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['phase'] == 'startup'
    assert not Path(config['output_dir']).exists()


def test_cli_sigterm_stops_fixture_child_and_persists_terminal_state(campaign):
    import os
    import signal
    import subprocess
    import sys
    import time
    path, config = campaign
    ready = path.parent / 'fixture-child.pid'
    trainer = Path(config['repo']) / 'scripts/train_kaggle.py'
    trainer.write_text('# CPU-only signal fixture, not training\nimport os,time\n'
                       f'open({str(ready)!r}, "w").write(str(os.getpid()))\n'
                       'time.sleep(60)\n')
    with (path.parent / 'fixture-supervisor.log').open('w') as log:
        process = subprocess.Popen([sys.executable, str(ROOT / 'scripts/run_campaign.py'),
                                   '--config', str(path)], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert ready.exists(), 'fixture child did not start'
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=5) == 4
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    state = json.loads((Path(config['output_dir']) / 'state.json').read_text())
    assert state['phase'] == 'stopped' and state['terminal']
    assert state['pid'] is None
    assert state['needs_recovery']
    with pytest.raises(ProcessLookupError):
        os.kill(int(ready.read_text()), 0)


def test_saved_report_tampering_cannot_promote_three_checkpoint_gate(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    config['promotion_checkpoints'] = 3
    path.write_text(json.dumps(config))
    commands = FixtureCommands()
    first_report = []
    def runner(argv, **kwargs):
        code = commands(argv, **kwargs)
        if argv[1].endswith('evaluate_campaign.py'):
            report = Path(argv[argv.index('--output-dir') + 1]) / 'report.json'
            if not first_report:
                first_report.append(report)
            else:
                first_report[0].write_text('{}')
        return code
    state = CampaignRunner(path, command_runner=runner).run()
    assert state['phase'] == 'error'
    assert state['stage_id'] == 'first'


def test_three_failed_checkpoint_sets_stop_at_stage_cap(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    config['promotion_checkpoints'] = 3
    path.write_text(json.dumps(config))
    commands = FixtureCommands([True, False, True] * 2)
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'quality_failed' and state['terminal']
    assert state['block'] == 2 and state['stage_id'] == 'first'
    assert len(commands.calls) == 9
    assert state['global_new_steps'] == 21504000


def test_restart_between_proved_checkpoint_evaluations_does_not_repeat(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    config['promotion_checkpoints'] = 3
    path.write_text(json.dumps(config))
    commands = FixtureCommands()
    class CrashAfterOneReport(CampaignRunner):
        def evaluate(self, *args):
            super().evaluate(*args)
            raise SystemExit('fixture crash after durable proof')
    with pytest.raises(SystemExit):
        CrashAfterOneReport(path, command_runner=commands).run()
    assert len(commands.calls) == 3
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'complete'
    assert len(commands.calls) == 9
    outputs = [c[c.index('--output-dir') + 1] for c in commands.calls]
    assert len(outputs) == len(set(outputs))


def test_child_failure_is_terminal_without_retry_even_if_checkpoint_exists(campaign):
    from scripts.run_campaign import CampaignRunner
    path, _ = campaign
    commands = FixtureCommands()
    def runner(argv, **kwargs):
        commands(argv, **kwargs)
        return 17
    state = CampaignRunner(path, command_runner=runner).run()
    assert state['phase'] == 'error' and state['needs_recovery']
    assert state['global_new_steps'] == 0 and state['dispatched_new_steps'] == 1024000
    assert len(commands.calls) == 1
    again = CampaignRunner(path, command_runner=commands).run()
    assert again == state and len(commands.calls) == 1


def test_authorized_exact_continuation_counts_only_new_steps_and_evaluates_at_end(campaign):
    from scripts.run_campaign import CampaignRunner, checkpoint_sha256
    path, config = campaign
    parent = path.parent / 'previous/checkpoints/000004096000'
    parent.mkdir(parents=True)
    (parent / 'fixture-protocol-only').write_text('verified test parent')
    config['initial_checkpoint'] = dict(path=str(parent), sha256=checkpoint_sha256(parent), inherited_steps=15360000)
    stage = config['stages'][0]
    stage.update(num_envs=128, checkpoints=25, max_blocks=1, block_steps=40896000)
    config['stages'] = [stage]
    config['promotion_checkpoints'] = 1
    path.write_text(json.dumps(config))
    commands = FixtureCommands([True])
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'complete'
    assert state['global_new_steps'] == state['max_new_steps'] == 41920000
    assert state['inherited_steps'] == 15360000
    assert state['cumulative_lineage_steps'] == 57280000
    assert len(commands.calls) == 3
    assert commands.calls[0][commands.calls[0].index('--restore') + 1] == str(parent)
    assert all(call[1].endswith('train_kaggle.py') for call in commands.calls[:2])
    assert commands.calls[2][1].endswith('evaluate_campaign.py')
    assert sum(int(call[call.index('--steps') + 1]) for call in commands.calls[:2]) == 41920000
    assert all(call[call.index('--num-envs') + 1] == '128' for call in commands.calls[:2])
    assert state['lineage'][0]['parent_checkpoint_sha256'] == config['initial_checkpoint']['sha256']


def test_continuation_rejects_changed_parent_before_any_dispatch(campaign):
    from scripts.run_campaign import CampaignRunner, checkpoint_sha256
    path, config = campaign
    parent = path.parent / 'previous/checkpoints/000004096000'
    parent.mkdir(parents=True)
    marker = parent / 'fixture-protocol-only'
    marker.write_text('parent before mutation')
    config['initial_checkpoint'] = dict(path=str(parent), sha256=checkpoint_sha256(parent), inherited_steps=15360000)
    path.write_text(json.dumps(config))
    marker.write_text('changed parent')
    commands = FixtureCommands()
    with pytest.raises(ValueError, match='checkpoint'):
        CampaignRunner(path, command_runner=commands)
    assert not commands.calls


def repeat_followup_config(path, config):
    from scripts.run_campaign import checkpoint_sha256
    parent = path.parent / 'upstream/checkpoints/000040896000'
    parent.mkdir(parents=True)
    (parent / 'fixture-protocol-only').write_text('approved upstream parent')
    config['initial_checkpoint'] = dict(path=str(parent), sha256=checkpoint_sha256(parent), inherited_steps=57280000)
    config.update(skip_pilot=True, pilot_steps=0, repeat_until_pass=True, promotion_checkpoints=1)
    first = config['stages'][0]
    config['stages'] = []
    for name in ('F2', 'F3', 'F4'):
        config['stages'].append(dict(first, id=name, num_envs=128, checkpoints=25, block_steps=20480000, max_blocks=None))
    path.write_text(json.dumps(config))


def test_followup_skips_pilot_repeats_each_stage_until_pass_without_changing_block_budget(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    repeat_followup_config(path, config)
    commands = FixtureCommands([False, True, False, True, True])
    state = CampaignRunner(path, command_runner=commands).run()
    assert state['phase'] == 'complete' and state['stage_id'] == 'F4'
    training = [call for call in commands.calls if call[1].endswith('train_kaggle.py')]
    assert len(training) == 5 and len(commands.calls) == 10
    assert all(call[call.index('--steps') + 1] == '20480000' for call in training)
    assert all('--restore' in call for call in training)
    assert [json.loads(Path(call[call.index('--stage-config') + 1]).read_text())['id'] for call in training] == ['F2','F2','F3','F3','F4']
    assert state['pilot_new_steps'] == 0
    assert state['global_new_steps'] == 5 * 20480000
    assert state['cumulative_lineage_steps'] == 57280000 + 5 * 20480000
    assert state['max_new_steps'] is None


def test_repeat_until_pass_still_stops_at_absolute_deadline(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    repeat_followup_config(path, config)
    config['stop_at'] = '2026-11-28T16:50:00+07:00'
    path.write_text(json.dumps(config))
    from datetime import datetime
    now = datetime.fromisoformat(config['stop_at']).timestamp()
    commands = FixtureCommands([False])
    state = CampaignRunner(path, command_runner=commands, clock=lambda: now).run()
    assert state['phase'] == 'stopped' and not commands.calls


def test_unbounded_stage_requires_explicit_repeat_protocol(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    repeat_followup_config(path, config)
    config['repeat_until_pass'] = False
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='max_blocks'):
        CampaignRunner(path)


def test_skip_pilot_without_verified_parent_is_rejected(campaign):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    config.update(skip_pilot=True, pilot_steps=0)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='checkpoint'):
        CampaignRunner(path)


@pytest.mark.parametrize('gate_errors', [
    ['checkpoint_not_proven_non_smoke'], ['checkpoint_dimensions_not_103_29'],
    ['nonfinite_trial:straight'], 'invalid', None, 'missing'])
def test_repeat_protocol_stops_on_invalid_gate_evidence_instead_of_retraining(campaign, gate_errors):
    from scripts.run_campaign import CampaignRunner
    path, config = campaign
    repeat_followup_config(path, config)
    commands = FixtureCommands([False, True, True, True])
    def runner(argv, **kwargs):
        code = commands(argv, **kwargs)
        if argv[1].endswith('evaluate_campaign.py'):
            report_path = Path(argv[argv.index('--output-dir') + 1]) / 'report.json'
            report = json.loads(report_path.read_text())
            if gate_errors == 'missing':
                report.pop('gate_errors')
            else:
                report['gate_errors'] = gate_errors
            report_path.write_text(json.dumps(report))
        return code
    state = CampaignRunner(path, command_runner=runner).run()
    assert state['phase'] == 'error' and state['terminal'] is True
    assert state['stage_id'] == 'F2' and state['block'] == 1
    assert len(commands.calls) == 2  # exactly one train, one invalid evaluation; no retry
    assert 'gate' in state['error'].lower()

