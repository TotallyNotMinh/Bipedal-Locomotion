#!/usr/bin/env python3
"""Durable, sequential campaign orchestration (stdlib only; no ML imports)."""
import hashlib
import fcntl
import argparse
import codecs
import json
from datetime import datetime
import os
from pathlib import Path
import math
import re
import shutil
import selectors
import signal
import subprocess
import sys
import threading
import time


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checkpoint_sha256(path):
    """Same directory digest convention as train_kaggle.checkpoint_sha256."""
    digest = hashlib.sha256()
    files = sorted(p for p in Path(path).rglob('*') if p.is_file())
    if not files:
        raise ValueError(f'Empty checkpoint: {path}')
    for file in files:
        digest.update(file.relative_to(path).as_posix().encode() + b'\0')
        with file.open('rb') as stream:
            digest.update(hashlib.file_digest(stream, 'sha256').digest())
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class CampaignLocked(RuntimeError):
    """Another supervisor holds this campaign's lifetime lock."""


class CampaignStopped(RuntimeError):
    """Stop requested or a hard resource limit was reached."""


def validate_config(config):
    def require(condition, message):
        if not condition:
            raise ValueError(message)
    def integer(value, minimum=1):
        return type(value) is int and value >= minimum
    require(config.get('version') == 1, 'Unsupported config version')
    require(integer(config.get('seed'), 0), 'seed must be a nonnegative integer')
    for key in ('repo', 'python', 'output_dir'):
        require(isinstance(config.get(key), str) and Path(config[key]).is_absolute(),
                f'{key} must be an absolute path')
    require(Path(config['repo']).is_dir(), 'Frozen repo does not exist')
    require(Path(config['python']).is_file() and os.access(config['python'], os.X_OK),
            'Python must be an executable file')
    for script in ('train_kaggle.py', 'evaluate_campaign.py'):
        require((Path(config['repo']) / 'scripts' / script).is_file(), f'Missing {script}')
    for key in ('deadline_hours', 'min_free_gb'):
        value = config.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                f'{key} must be finite and positive')
    origin = config.get('initial_checkpoint')
    skip_pilot = config.get('skip_pilot', False)
    require(type(skip_pilot) is bool, 'skip_pilot must be boolean')
    require(type(config.get('repeat_until_pass', False)) is bool, 'repeat_until_pass must be boolean')
    if skip_pilot:
        require(origin is not None, 'skip_pilot requires a verified initial checkpoint')
        require(config.get('pilot_steps') == 0, 'skip_pilot requires pilot_steps=0')
    else:
        require(integer(config.get('pilot_steps')), 'pilot_steps must be positive')
    if origin is not None:
        require(isinstance(origin, dict), 'initial_checkpoint must be an object')
        require(isinstance(origin.get('path'), str) and Path(origin['path']).is_absolute()
                and Path(origin['path']).is_dir(), 'Invalid initial checkpoint path')
        require(isinstance(origin.get('sha256'), str) and re.fullmatch(r'[a-f0-9]{64}', origin['sha256']),
                'Invalid initial checkpoint digest')
        require(integer(origin.get('inherited_steps'), 0), 'Invalid inherited checkpoint steps')
        require(checkpoint_sha256(origin['path']) == origin['sha256'], 'Initial checkpoint digest changed')
    if config.get('stop_at') is not None:
        cutoff = datetime.fromisoformat(config['stop_at'])
        require(cutoff.tzinfo is not None, 'stop_at must include a timezone')
    if config.get('stop_file') is not None:
        require(isinstance(config['stop_file'], str) and Path(config['stop_file']).is_absolute(),
                'stop_file must be an absolute path')
    promotion = config.get('promotion_checkpoints', 1)
    require(integer(promotion), 'promotion_checkpoints must be positive')
    stages = config.get('stages')
    require(isinstance(stages, list) and bool(stages), 'stages must be nonempty')
    seen = set()
    for stage in stages:
        name = stage.get('id')
        require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name),
                'Unsafe stage id')
        require(name not in seen, 'Duplicate stage id')
        seen.add(name)
        require(stage.get('terrain') in ('flat', 'mixed'), 'Invalid terrain')
        if origin is None:
            require(stage.get('num_envs') == (256 if stage['terrain'] == 'flat' else 64),
                    'num_envs must be 256 flat / 64 mixed')
        else:
            require(integer(stage.get('num_envs')) and stage['num_envs'] % 8 == 0,
                    'Continuation num_envs must be positive and divisible by 8')
        for field in ('difficulty', 'categories', 'category_weights', 'category_difficulties', 'command'):
            require(field in stage, f'Missing stage field {field}')
        require(isinstance(stage['command'], dict), 'command must be an object')
        require(integer(stage.get('checkpoints')), 'checkpoints must be positive')
        require(promotion <= stage['checkpoints'], 'promotion_checkpoints exceeds saves')
        if stage.get('max_blocks') is None:
            require(config.get('repeat_until_pass') is True,
                    'max_blocks=None requires explicit repeat_until_pass and finite deadline_hours')
        else:
            require(integer(stage.get('max_blocks')) and stage['max_blocks'] in ((1, 2, 4, 8) if origin else (2, 4, 8)),
                    'max_blocks must be 2, 4, or 8 (or 1 for an authorized continuation)')
        quantum = stage['num_envs'] * 20 * stage['checkpoints']
        require(integer(stage.get('block_steps')) and stage['block_steps'] % quantum == 0,
                'block_steps not aligned to trainer save quantum')
        trials, horizon = stage.get('eval_trials', 100), stage.get('eval_horizon_steps', 1000)
        require(integer(trials, 100), 'eval_trials must be >=100')
        require(integer(horizon, 1000), 'eval_horizon_steps must be >=1000')
        cases = stage.get('eval_cases')
        require(isinstance(cases, list) and bool(cases), 'eval_cases must be nonempty')
        ids = [case.get('id') for case in cases]
        require(all(isinstance(name, str) and bool(name) for name in ids), 'Invalid case id')
        require(len(ids) == len(set(ids)), 'Duplicate case id')
        if 'terrain_config_path' in stage:
            terrain = Path(stage['terrain_config_path'])
            require(terrain.is_absolute() and terrain.is_file(), 'Invalid terrain_config_path')
    first = stages[0]
    require(config['pilot_steps'] % (first['num_envs'] * 20 * first['checkpoints']) == 0,
            'pilot_steps not aligned to trainer save quantum')


def training_budget(config):
    """None denotes steps bounded by the wall-clock guard, not an infinite job."""
    if any(stage['max_blocks'] is None for stage in config['stages']):
        return None
    return config['pilot_steps'] + sum(stage['block_steps'] * stage['max_blocks'] for stage in config['stages'])


class ProcessCommands:
    """One child process group; merged streaming tee and periodic guard callbacks."""

    def __init__(self, poll_seconds=1.0):
        self.poll_seconds = poll_seconds
        self.process = None

    def signal_group(self, sig=signal.SIGTERM):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                pass

    def __call__(self, argv, *, cwd, log_path, on_tick, on_pid):
        if self.process is not None:
            raise RuntimeError('A child is already active')
        environment = dict(os.environ, PYTHONUNBUFFERED='1')
        with Path(log_path).open('xb') as log, selectors.DefaultSelector() as selector:
            process = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       start_new_session=True, close_fds=True, env=environment)
            self.process = process
            decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
            try:
                on_pid(process.pid)
                os.set_blocking(process.stdout.fileno(), False)
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map() or process.poll() is None:
                    on_tick()
                    for key, _ in selector.select(self.poll_seconds):
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if chunk:
                            log.write(chunk)
                            log.flush()
                            sys.stdout.write(decoder.decode(chunk))
                            sys.stdout.flush()
                        else:
                            selector.unregister(key.fileobj)
                    if not selector.get_map() and process.poll() is None:
                        time.sleep(self.poll_seconds)
                sys.stdout.write(decoder.decode(b'', final=True))
                sys.stdout.flush()
                return process.wait()
            finally:
                self.signal_group()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.signal_group(signal.SIGKILL)
                    process.wait()
                finally:
                    self.signal_group(signal.SIGKILL)
                    process.stdout.close()
                    self.process = None


class CampaignRunner:
    def __init__(self, config_path, *, command_runner=None, clock=time.time, free_gb=None):
        self.config_path = Path(config_path).resolve()
        self.config = json.loads(self.config_path.read_text())
        validate_config(self.config)
        self.output = Path(self.config['output_dir'])
        self.command_runner = command_runner if command_runner is not None else ProcessCommands()
        self.clock = clock
        self.free_gb = free_gb or (lambda path: shutil.disk_usage(path).free / (1024 ** 3))
        self.stop_requested = False
        self.last_heartbeat = float('-inf')
        self.state = None

    def save(self):
        self.state['cumulative_lineage_steps'] = self.state.get('inherited_steps', 0) + self.state.get('global_new_steps', 0)
        self.state['updated_at'] = self.clock()
        if self.state.get('terminal') and 'ended_at' not in self.state:
            self.state['ended_at'] = self.clock()
        atomic_json(self.output / 'state.json', self.state)

    def request_stop(self, *_):
        self.stop_requested = True
        if isinstance(self.command_runner, ProcessCommands):
            self.command_runner.signal_group()

    def guard(self):
        if self.stop_requested:
            raise CampaignStopped('signal: supervisor termination requested')
        if Path(self.config.get('stop_file', self.output / 'STOP')).exists():
            raise CampaignStopped('STOP: user stop sentinel exists')
        if self.config.get('stop_at') and self.clock() >= datetime.fromisoformat(self.config['stop_at']).timestamp():
            raise CampaignStopped('cutoff: absolute user stop time reached')
        if self.clock() >= self.state['started_at'] + self.config['deadline_hours'] * 3600:
            raise CampaignStopped('deadline: campaign time limit reached')
        if self.free_gb(self.output) < self.config['min_free_gb']:
            raise CampaignStopped('disk: free space below configured minimum')

    def tick(self):
        self.guard()
        if self.clock() - self.last_heartbeat >= 60:
            try:
                from .campaign_status import build_status, format_status
            except ImportError:
                from campaign_status import build_status, format_status
            self.state['heartbeat_at'] = self.clock()
            self.save()
            print(format_status(build_status(self.output, now=self.clock())), flush=True)
            self.last_heartbeat = self.clock()

    def dispatch(self, phase, argv, output):
        self.guard()
        output.mkdir(parents=True)
        self.state['current_output_dir'] = str(output)
        if phase == 'training':
            steps = int(argv[argv.index('--steps') + 1])
            if self.state['max_new_steps'] is not None and self.state['dispatched_new_steps'] + steps > self.state['max_new_steps']:
                raise ValueError('Global new-step budget exceeded')
            self.state['dispatched_new_steps'] += steps
            self.state.update(metrics_path=str(output / 'metrics.jsonl'), current_run=output.name,
                              current_target_steps=steps)
        self.state.update(phase=phase, active={'status': 'dispatching', 'argv': argv}, pid=None,
                          dispatch_started_at=self.clock())
        self.save()
        def on_pid(pid):
            self.state['pid'] = pid
            self.state['active']['pid'] = pid
            self.state['active']['status'] = 'running'
            self.save()
        code = self.command_runner(argv, cwd=self.config['repo'],
                                   log_path=output.parent / (output.name + '.log'),
                                   on_tick=self.tick, on_pid=on_pid)
        self.guard()
        if code != 0:
            raise RuntimeError(f'Child exited {code}')
        self.state['active']['status'] = 'exited'
        self.state['active']['returncode'] = code
        self.save()

    def train(self, stage, stage_file, name, steps):
        output = self.output / 'runs' / name
        argv = [self.config['python'], str(Path(self.config['repo']) / 'scripts/train_kaggle.py'),
                '--stage-config', str(stage_file), '--reward-profile', 'humanlike',
                '--steps', str(steps), '--num-envs', str(stage['num_envs']),
                '--checkpoints', str(stage['checkpoints']), '--seed', str(self.config['seed']),
                '--require-gpu', '--output-dir', str(output)]
        parent = self.state['checkpoint']
        parent_digest = self.state['checkpoint_sha256']
        if parent:
            if checkpoint_sha256(parent) != parent_digest:
                raise ValueError('Parent checkpoint changed')
            argv += ['--restore', parent]
        stage_digest = file_sha256(stage_file)
        self.dispatch('training', argv, output)
        if file_sha256(stage_file) != stage_digest:
            raise ValueError('Stage config changed during training')
        checkpoint = output / 'checkpoints' / f'{steps:012d}'
        digest = checkpoint_sha256(checkpoint)
        if name != 'pilot':
            count = self.config.get('promotion_checkpoints', 1)
            saves = stage['checkpoints']
            candidates = [output / 'checkpoints' / f'{steps * i // saves:012d}'
                          for i in range(saves - count + 1, saves + 1)]
            self.state['evaluation_checkpoints'] = [dict(checkpoint=str(p),
                checkpoint_sha256=checkpoint_sha256(p)) for p in candidates]
            self.state['block_evaluations'] = []
            self.state['stage_config_sha256'] = stage_digest
        self.state.update(checkpoint=str(checkpoint), checkpoint_sha256=digest)
        self.state['lineage'].append(dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                                          parent_checkpoint=parent, parent_checkpoint_sha256=parent_digest,
                                          new_steps=steps, stage_id=stage['id'], run=name))
        counter = 'pilot_new_steps' if name == 'pilot' else 'block_new_steps'
        self.state[counter] += steps
        self.state['global_new_steps'] += steps
        self.state.update(active=None, pid=None, next_action='train' if name == 'pilot' else 'evaluate')
        self.save()

    def evaluate(self, stage, stage_file, name):
        candidates = self.state['evaluation_checkpoints']
        candidate = candidates[len(self.state['block_evaluations'])]
        if len(candidates) > 1:
            name += '-' + Path(candidate['checkpoint']).name
        if file_sha256(stage_file) != self.state['stage_config_sha256']:
            raise ValueError('Stage config changed before evaluation')
        if checkpoint_sha256(candidate['checkpoint']) != candidate['checkpoint_sha256']:
            raise ValueError('Evaluation checkpoint changed')
        trials = stage.get('eval_trials', 100)
        horizon = stage.get('eval_horizon_steps', 1000)
        output = self.output / 'evaluations' / name
        argv = [self.config['python'], str(Path(self.config['repo']) / 'scripts/evaluate_campaign.py'),
                '--stage-config', str(stage_file), '--restore', candidate['checkpoint'],
                '--output-dir', str(output), '--trials', str(trials), '--horizon', str(horizon)]
        self.dispatch('evaluating', argv, output)
        report_path = output / 'report.json'
        if report_path.stat().st_mtime_ns < int(self.state['dispatch_started_at'] * 1e9):
            raise ValueError('Stale evaluation report')
        report = json.loads(report_path.read_text())
        if report.get('gate_errors') != []:
            raise ValueError(f"Invalid evaluation gate evidence: {report.get('gate_errors')!r}")
        expected = [case['id'] for case in stage['eval_cases']]
        cases = report.get('cases', [])
        ids = [case['id'] for case in cases]
        valid = (
            type(report.get('passed')) is bool and report.get('smoke') is False
            and report.get('stage_id') == stage['id']
            and report.get('checkpoint') == candidate['checkpoint']
            and report.get('checkpoint_sha256') == candidate['checkpoint_sha256']
            and checkpoint_sha256(candidate['checkpoint']) == candidate['checkpoint_sha256']
            and report.get('stage_config_sha256') == self.state['stage_config_sha256'] == file_sha256(stage_file)
            and type(report.get('trials')) is int and report['trials'] >= max(100, trials)
            and type(report.get('horizon_steps')) is int and report['horizon_steps'] >= max(1000, horizon)
            and len(ids) == len(expected) and set(ids) == set(expected)
            and all(type(case.get('passed')) is bool for case in cases)
            and (not report['passed'] or all(case['passed'] is True for case in cases)))
        if not valid:
            raise ValueError('Evaluation report does not match full checkpoint/stage/case gate')
        self.state['last_evaluation'] = dict(report=str(report_path), passed=report['passed'],
            report_sha256=file_sha256(report_path), stage_config_sha256=self.state['stage_config_sha256'],
            checkpoint=candidate['checkpoint'], checkpoint_sha256=candidate['checkpoint_sha256'],
            stage_id=stage['id'], block=self.state['block'])
        self.state['block_evaluations'].append(self.state['last_evaluation'])
        self.state.update(active=None, pid=None)
        if len(self.state['block_evaluations']) == len(candidates):
            passed = all(item['passed'] is True for item in self.state['block_evaluations'])
            self.state['last_block_evaluations'] = self.state['block_evaluations'][:]
            self.state['next_action'] = 'advance' if passed else 'train'
            if not passed and stage['max_blocks'] is not None and self.state['block'] >= stage['max_blocks']:
                self.state.update(phase='quality_failed', terminal=True)
        self.save()
        return report['passed']

    def run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / '.lock').open('a+') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CampaignLocked(f'Campaign already locked: {self.output}') from exc
            handlers = {}
            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGTERM, signal.SIGINT):
                    handlers[sig] = signal.signal(sig, self.request_stop)
            try:
                return self._run()
            except CampaignStopped as exc:
                self.state.update(phase='stopped', terminal=True, stop_reason=str(exc), pid=None,
                                  needs_recovery=bool(self.state.get('active')))
                self.save()
                return self.state
            except Exception as exc:
                if self.state is None:
                    raise
                self.state.update(phase='error', terminal=True, error=f'{type(exc).__name__}: {exc}', pid=None,
                                  needs_recovery=bool(self.state.get('active')))
                self.save()
                return self.state
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)

    def _run(self):
        self.output.mkdir(parents=True, exist_ok=True)
        state_file = self.output / 'state.json'
        if state_file.exists():
            self.state = json.loads(state_file.read_text())
            if self.state['config_sha256'] != file_sha256(self.config_path):
                raise ValueError('Campaign config changed; refusing dispatch')
            if self.state['terminal']:
                return self.state
            if self.state.get('active'):
                self.state.update(phase='error', terminal=True, needs_recovery=True,
                                  error='Ambiguous prior dispatch; needs_recovery (no automatic resubmission)')
                self.save()
                return self.state
        else:
            origin = self.config.get('initial_checkpoint') or {}
            self.state = dict(version=1, phase='startup', terminal=False, started_at=self.clock(),
                              supervisor_pid=os.getpid(),
                              config_sha256=file_sha256(self.config_path),
                              next_action='train' if self.config.get('skip_pilot') else 'pilot',
                              needs_recovery=False,
                              stage_index=0, stage_id=None, block=0, pid=None, active=None,
                              checkpoint=origin.get('path'), checkpoint_sha256=origin.get('sha256'), lineage=[],
                              inherited_steps=origin.get('inherited_steps', 0),
                              max_new_steps=training_budget(self.config),
                              dispatched_new_steps=0,
                              pilot_new_steps=0, block_new_steps=0, global_new_steps=0)
            self.save()
        while self.state['stage_index'] < len(self.config['stages']):
            self.guard()
            stage = self.config['stages'][self.state['stage_index']]
            self.state['stage_id'] = stage['id']
            stage_file = self.output / 'stages' / (stage['id'] + '.json')
            stage_file.parent.mkdir(parents=True, exist_ok=True)
            if stage_file.exists():
                if json.loads(stage_file.read_text()) != stage:
                    raise ValueError('Persisted stage config changed')
            else:
                atomic_json(stage_file, stage)
            action = self.state['next_action']
            if action == 'pilot':
                self.train(stage, stage_file, 'pilot', self.config['pilot_steps'])
            elif action == 'train':
                self.state['block'] += 1
                name = f'{stage["id"]}-block-{self.state["block"]:02d}'
                self.train(stage, stage_file, name, stage['block_steps'])
            elif action == 'evaluate':
                name = f'{stage["id"]}-block-{self.state["block"]:02d}'
                self.evaluate(stage, stage_file, name)
                if self.state['terminal']:
                    return self.state
            elif action == 'advance':
                proofs = self.state['last_block_evaluations']
                if len(proofs) != self.config.get('promotion_checkpoints', 1):
                    raise ValueError('Incomplete promotion proof set')
                for proof in proofs:
                    if not (proof['passed'] is True and proof['stage_id'] == stage['id']
                            and proof['block'] == self.state['block']
                            and file_sha256(proof['report']) == proof['report_sha256']
                            and checkpoint_sha256(proof['checkpoint']) == proof['checkpoint_sha256']
                            and file_sha256(stage_file) == proof['stage_config_sha256']):
                        raise ValueError('Saved promotion proof changed')
                next_index = self.state['stage_index'] + 1
                self.state.update(stage_index=next_index, next_action='train')
                if next_index < len(self.config['stages']):
                    self.state['block'] = 0
                self.save()
            else:
                raise ValueError(f'Unknown next action: {action}')
        self.state.update(phase='complete', terminal=True)
        self.save()
        return self.state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Absolute-path campaign JSON contract v1')
    parser.add_argument('--smoke', action='store_true',
                        help='Validate real paths/config only; never dispatch or create artifacts')
    args = parser.parse_args(argv)
    try:
        runner = CampaignRunner(args.config)
        if args.smoke:
            print(json.dumps(dict(smoke=True, validated=True, dispatch=False,
                promotion_checkpoints=runner.config.get('promotion_checkpoints', 1),
                max_new_steps=training_budget(runner.config))))
            return 0
        state = runner.run()
        print(json.dumps(dict(phase=state['phase'], terminal=state['terminal'],
                             needs_recovery=state.get('needs_recovery', False))))
        return {'complete': 0, 'quality_failed': 3, 'stopped': 4}.get(state['phase'], 2)
    except CampaignLocked as exc:
        print(str(exc), file=sys.stderr)
        return 75
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Campaign error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
