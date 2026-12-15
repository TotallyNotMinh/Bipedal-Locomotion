"""Combined monitor must not terminate on the upstream F1 job alone."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


def adapter(tmp_path, monkeypatch):
    path = Path.home() / '.hermes/scripts/g1-flat-followup-check.py'
    spec = importlib.util.spec_from_file_location('flat_followup_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    upstream = tmp_path / 'upstream'
    followup = tmp_path / 'followup'
    upstream.mkdir(); followup.mkdir()
    monkeypatch.setattr(module, 'UPSTREAM', upstream)
    monkeypatch.setattr(module, 'FOLLOWUP', followup)
    return module, upstream, followup


def test_upstream_completion_does_not_pause_waiting_followup(tmp_path, monkeypatch, capsys):
    module, upstream, followup = adapter(tmp_path, monkeypatch)
    (upstream / 'state.json').write_text(json.dumps({'phase': 'complete', 'terminal': True}))
    (followup / 'state.json').write_text(json.dumps({'phase': 'waiting_upstream', 'terminal': False}))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='F1 complete | TERMINAL=1', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.main() == 0
    assert len(calls) == 1 and str(upstream) in calls[0]
    assert 'waiting_upstream' in capsys.readouterr().out


def test_running_downstream_is_the_status_target(tmp_path, monkeypatch):
    module, upstream, followup = adapter(tmp_path, monkeypatch)
    child = followup / 'campaign'
    child.mkdir()
    (child / 'state.json').write_text(json.dumps({'phase': 'training', 'stage_id': 'F2'}))
    (followup / 'state.json').write_text(json.dumps({'phase': 'running', 'terminal': False}))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='F2 training', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.main() == 0
    assert len(calls) == 1 and str(child) in calls[0]


def test_only_terminal_outer_handoff_pauses_verified_monitor(tmp_path, monkeypatch, capsys):
    module, upstream, followup = adapter(tmp_path, monkeypatch)
    (followup / 'state.json').write_text(json.dumps({'phase': 'blocked_upstream_quality', 'terminal': True}))
    (followup / 'cron_job_id.txt').write_text('abcdef123456\n')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='  abcdef123456 [paused]\n', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.main() == 0
    assert any(command[-3:] == ['cron', 'pause', 'abcdef123456'] for command in calls)
    assert 'Đã xác nhận' in capsys.readouterr().out
