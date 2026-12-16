#!/usr/bin/env python3
"""Read-only upstream wait, verified F1 handoff, then one bounded child campaign."""
import argparse
import fcntl
import json
import os
import signal
import sys
import threading
from pathlib import Path
import shutil
import time
from datetime import datetime

try:
    from .run_campaign import (CampaignLocked, CampaignStopped, CampaignRunner, atomic_json,
                               file_sha256, checkpoint_sha256, validate_config)
except ImportError:
    from run_campaign import (CampaignLocked, CampaignStopped, CampaignRunner, atomic_json,
                              file_sha256, checkpoint_sha256, validate_config)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    value = json.loads(Path(path).read_text())
    json.dumps(value, allow_nan=False)  # Reject nonfinite evidence at any depth.
    require(isinstance(value, dict), 'Expected a JSON object')
    return value


class FollowupController:
    def __init__(self, config_path, *, runner_factory=None, clock=time.time,
                 sleep=time.sleep, free_gb=None):
        self.config_path = Path(config_path).resolve()
        self.plan = read_json(self.config_path)
        require(type(self.plan.get('expected_upstream_new_steps')) is int
                and self.plan['expected_upstream_new_steps'] == 41920000,
                'Explicit authorized F1 budget must be 41920000 new steps')
        for key in ('output_dir', 'upstream_campaign', 'repo', 'python'):
            require(isinstance(self.plan.get(key), str) and Path(self.plan[key]).is_absolute(),
                    key + ' must be an absolute path')
        self.output = Path(self.plan['output_dir']).resolve()
        self.upstream = Path(self.plan['upstream_campaign']).resolve()
        repo = Path(self.plan['repo']).resolve()
        require(not self.output.is_relative_to(self.upstream) and not self.upstream.is_relative_to(self.output)
                and not repo.is_relative_to(self.upstream) and self.output != repo,
                'Followup output/source must not overlap upstream')
        self.child = self.output / 'campaign'
        cutoff = datetime.fromisoformat(self.plan['deadline_at'])
        require(cutoff.utcoffset() is not None, 'deadline_at must include a timezone')
        self.deadline = cutoff.timestamp()
        require(type(self.plan.get('min_free_gb')) in (int, float) and self.plan['min_free_gb'] >= 15,
                'min_free_gb must be >=15')
        require(type(self.plan.get('poll_seconds')) in (int, float) and 0 < self.plan['poll_seconds'] <= 60,
                'poll_seconds must be >0 and <=60')
        stages = self.plan['stages']
        require([s['id'] for s in stages] == ['F2', 'F3', 'F4'], 'Expected sequential F2/F3/F4')
        for stage in stages:
            require(stage['terrain'] == 'flat' and stage['num_envs'] == 128 and stage['checkpoints'] == 25
                    and stage['block_steps'] == 20480000 and stage['max_blocks'] is None
                    and stage.get('eval_trials', 100) == 100 and stage.get('eval_horizon_steps', 1000) >= 1000,
                    'Unauthorized followup stage training/evaluation contract')
        self.runner_factory, self.clock, self.sleep = runner_factory, clock, sleep
        self.free_gb = free_gb or (lambda p: shutil.disk_usage(p).free / 1024 ** 3)
        self.stop_requested = False
        self.state = None

    def save(self):
        self.state['updated_at'] = self.clock()
        atomic_json(self.output / 'state.json', self.state)

    def request_stop(self, *_):
        self.stop_requested = True

    def guard(self):
        if self.stop_requested:
            raise CampaignStopped('signal: followup termination requested')
        if (self.output / 'STOP').exists():
            raise CampaignStopped('STOP: followup termination requested')
        if self.clock() >= self.deadline:
            raise CampaignStopped('cutoff: absolute upstream deadline reached')
        if self.free_gb(self.output) < self.plan['min_free_gb']:
            raise CampaignStopped('disk: free space below configured minimum')

    def verify_upstream(self, state):
        require(state['phase'] == 'complete' and state['terminal'] is True
                and not state.get('active') and not state.get('needs_recovery'),
                'Upstream is not a clean terminal completion')
        config_file = self.upstream / 'campaign.json'
        config = read_json(config_file)
        require(file_sha256(config_file) == state['config_sha256'], 'Upstream config changed')
        name = 'F1_continue_41920000'
        require(len(config['stages']) == 1 and config['stages'][0]['id'] == state['stage_id'] == name,
                'Unexpected upstream stage')
        require(type(state['global_new_steps']) is int and state['global_new_steps'] > 0
                and state['global_new_steps'] == config['maximum_new_training_steps']
                == self.plan['expected_upstream_new_steps'],
                'Upstream new-step total is not the authorized total')
        require(type(state['inherited_steps']) is int and state['inherited_steps'] >= 0
                and state['inherited_steps'] == config['initial_checkpoint']['inherited_steps'],
                'Upstream inherited-step total changed')
        require(abs(self.deadline - (state['started_at'] + 168 * 3600)) < 1e-6,
                'Deadline must equal upstream started_at + 168 hours')
        stage_file = self.upstream / 'stages' / (name + '.json')
        stage = read_json(stage_file)
        require(stage == config['stages'][0], 'Upstream stage config changed')
        proofs = state['last_block_evaluations']
        require(isinstance(proofs, list) and len(proofs) == 1, 'Expected exactly one final proof')
        proof = proofs[0]
        require(proof['passed'] is True and proof['stage_id'] == name and proof['block'] == state['block'],
                'Final proof did not pass the expected block')
        for key in ('checkpoint', 'checkpoint_sha256'):
            require(proof[key] == state[key], 'Final proof/checkpoint mismatch')
        report_path, checkpoint = Path(proof['report']), Path(proof['checkpoint'])
        require(report_path.is_absolute() and report_path.resolve().is_relative_to(self.upstream.resolve())
                and checkpoint.is_absolute() and checkpoint.resolve().is_relative_to(self.upstream.resolve()),
                'Upstream evidence must belong to the upstream campaign')
        require(file_sha256(report_path) == proof['report_sha256'], 'Final report hash changed')
        require(report_path.stat().st_mtime_ns >= int(state['dispatch_started_at'] * 1e9),
                'Stale final report')
        require(checkpoint_sha256(checkpoint) == proof['checkpoint_sha256'], 'Final checkpoint changed')
        report = read_json(report_path)
        require(report['passed'] is True and report['smoke'] is False and report['stage_id'] == name,
                'Final full gate did not pass')
        for key in ('checkpoint', 'checkpoint_sha256', 'stage_config_sha256'):
            require(report[key] == proof[key], 'Final report/proof mismatch')
        require(report['stage_config_sha256'] == file_sha256(stage_file), 'Stage hash mismatch')
        require(type(report['trials']) is int and report['trials'] == 100
                and type(report['horizon_steps']) is int
                and report['horizon_steps'] >= max(1000, stage.get('eval_horizon_steps', 1000)),
                'Final report needs 100 trials and >=1000 steps')
        require(report['dt_seconds'] > 0 and report['horizon_steps'] * report['dt_seconds'] >= 20 - 1e-9
                and report['command_frame'] == 'world_xy' and report['gate_errors'] == [],
                'Final report gate metadata is invalid')
        metadata = report['checkpoint_metadata']
        require(metadata.get('smoke') is False and metadata.get('actor_observation_dim') == 103
                and metadata.get('action_dim') == 29, 'Checkpoint is not proven non-smoke 103/29')
        expected = [case['id'] for case in stage['eval_cases']]
        actual = [case['id'] for case in report['cases']]
        require(len(actual) == len(expected) == len(set(expected)) and set(actual) == set(expected),
                'Final report lacks exact case coverage')
        for case in report['cases']:
            records = case['per_trial']
            require(case['passed'] is True and type(case['trials']) is int and case['trials'] == 100
                    and len(records) == 100 and all(r.get('finite') is True for r in records),
                    'Missing passing, finite full-trial evidence')
            successes = sum(r.get('success') is True and r.get('survived_steps') == report['horizon_steps']
                            and r.get('first_termination_step') is None and bool(r.get('segments'))
                            and all(s.get('passed') is True for s in r['segments']) for r in records)
            require(type(case['successes']) is int and case['successes'] == successes >= 90,
                    'Case success count does not match evidence')
        return config, dict(proof, upstream_state_sha256=file_sha256(self.upstream / 'state.json'))

    def dispatch(self, upstream):
        config, proof = self.verify_upstream(upstream)
        child_config = dict(version=1, seed=config['seed'], repo=self.plan['repo'], python=self.plan['python'],
            output_dir=str(self.child), deadline_hours=168, stop_at=self.plan['deadline_at'],
            min_free_gb=self.plan['min_free_gb'], stop_file=str(self.output / 'STOP'),
            pilot_steps=0, skip_pilot=True, repeat_until_pass=True, promotion_checkpoints=1,
            maximum_new_training_steps=None, stages=self.plan['stages'],
            initial_checkpoint=dict(path=proof['checkpoint'], sha256=proof['checkpoint_sha256'],
                inherited_steps=upstream['inherited_steps'] + upstream['global_new_steps']))
        if 'runtime_environment' in config:
            child_config['runtime_environment'] = config['runtime_environment']
        validate_config(child_config)
        self.guard()
        self.child.mkdir()
        child_path = self.child / 'campaign.json'
        atomic_json(child_path, child_config)
        self.state.update(phase='running', active_campaign=str(self.child),
                          dispatch_proof=dict(proof, child_config_sha256=file_sha256(child_path)))
        self.save()
        self.guard()
        runner = (self.runner_factory or CampaignRunner)(child_path)
        self.guard()
        result = runner.run()
        persisted = read_json(self.child / 'state.json')
        require(result == persisted and persisted.get('terminal') is True
                and persisted.get('phase') in ('complete', 'quality_failed', 'stopped', 'error'),
                'Child did not persist a matching terminal result')
        self.state.update({key: persisted[key] for key in ('phase', 'terminal', 'needs_recovery',
                           'error', 'stop_reason') if key in persisted})

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / '.handoff.lock').open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CampaignLocked('Followup controller already locked') from exc
            self.state = dict(phase='waiting_upstream', terminal=False, cli_pid=os.getpid(),
                              upstream_campaign=str(self.upstream), downstream_campaign=str(self.child),
                              config_sha256=file_sha256(self.config_path))
            handlers = {}
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGTERM, signal.SIGINT):
                    handlers[sig] = signal.signal(sig, self.request_stop)
            try:
                state_path = self.output / 'state.json'
                if state_path.exists():
                    previous = read_json(state_path)
                    require(previous['config_sha256'] == self.state['config_sha256'],
                            'Followup plan changed; refusing dispatch')
                    self.state = previous
                    if previous.get('terminal') is True:
                        return previous
                    if previous.get('phase') != 'waiting_upstream' or self.child.exists():
                        self.state['needs_recovery'] = True
                        raise ValueError('Ambiguous prior dispatch; needs_recovery; no automatic resubmission')
                    self.state['cli_pid'] = os.getpid()
                elif self.child.exists():
                    self.state['needs_recovery'] = True
                    raise ValueError('Existing child campaign without controller state; needs_recovery')
                self.save()
                while True:
                    self.guard()
                    state_path = self.upstream / 'state.json'
                    state = read_json(state_path) if state_path.exists() else {}
                    if 'started_at' in state:
                        require(abs(self.deadline - (state['started_at'] + 168 * 3600)) < 1e-6,
                                'Deadline must equal upstream started_at + 168 hours')
                    if self.clock() - self.state.get('heartbeat_at', float('-inf')) >= 60:
                        self.state.update(heartbeat_at=self.clock(), upstream_phase=state.get('phase'),
                            upstream_terminal=state.get('terminal'), upstream_updated_at=state.get('updated_at'))
                        self.save()
                    if state.get('terminal') is True:
                        if state.get('phase') in ('quality_failed', 'stopped', 'error'):
                            self.state.update(phase='blocked_upstream', terminal=True,
                                stop_reason='Upstream terminal: ' + state['phase'])
                        else:
                            self.dispatch(state)
                        break
                    self.sleep(min(self.plan['poll_seconds'], max(0, self.deadline - self.clock())))
            except CampaignStopped as exc:
                self.state.update(phase='stopped', terminal=True, stop_reason=str(exc))
            except Exception as exc:
                self.state.update(phase='error', terminal=True, error=f'{type(exc).__name__}: {exc}',
                                  needs_recovery=self.state.get('needs_recovery', False) or self.child.exists())
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
            self.save()
            return self.state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = FollowupController(args.config).run()
        print(json.dumps(result, allow_nan=False), flush=True)
        return {'complete': 0, 'quality_failed': 3, 'stopped': 4}.get(result['phase'], 2)
    except CampaignLocked as exc:
        print(str(exc), file=sys.stderr)
        return 75
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Followup error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
