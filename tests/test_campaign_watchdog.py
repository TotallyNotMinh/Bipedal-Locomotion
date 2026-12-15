"""Cron adapter tests: fake external calls never stand in for a real scheduler probe."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


def load_adapter():
    path = Path.home() / '.hermes/scripts/g1-humanlike-curriculum-check.py'
    spec = importlib.util.spec_from_file_location('g1_watchdog_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_running_heartbeat_does_not_modify_schedule(tmp_path, monkeypatch, capsys):
    module = load_adapter()
    (tmp_path / 'state.json').write_text(json.dumps({'phase': 'training'}))
    monkeypatch.setattr(module, 'CAMPAIGN', tmp_path)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout='F1: 102400 / 1024000 steps\n', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.main() == 0
    assert len(calls) == 1
    assert '102400 / 1024000' in capsys.readouterr().out


def test_terminal_campaign_pauses_only_recorded_job_and_verifies_it(tmp_path, monkeypatch, capsys):
    module = load_adapter()
    (tmp_path / 'state.json').write_text(json.dumps({'phase': 'quality_failed'}))
    (tmp_path / 'cron_job_id.txt').write_text('abcdef123456\n')
    monkeypatch.setattr(module, 'CAMPAIGN', tmp_path)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if 'list' in command:
            return SimpleNamespace(returncode=0, stdout='  abcdef123456 [paused]\n', stderr='')
        return SimpleNamespace(returncode=0, stdout='quality_failed\n', stderr='')
    monkeypatch.setattr(module.subprocess, 'run', run)
    assert module.main() == 0
    assert any(command[-3:] == ['cron', 'pause', 'abcdef123456'] for command in calls)
    assert 'Đã xác nhận dừng lịch' in capsys.readouterr().out


def test_terminal_adapter_does_not_trust_pause_return_code_alone(tmp_path, monkeypatch, capsys):
    module = load_adapter()
    (tmp_path / 'state.json').write_text(json.dumps({'phase': 'complete'}))
    (tmp_path / 'cron_job_id.txt').write_text('abcdef123456\n')
    monkeypatch.setattr(module, 'CAMPAIGN', tmp_path)
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout='  abcdef123456 [active]\n', stderr=''))
    assert module.main() != 0
    assert 'Chưa xác nhận' in capsys.readouterr().out
