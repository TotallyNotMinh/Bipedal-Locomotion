"""Safety checks for the one-off stop/suspend adapter. No real suspend in tests."""

import importlib.util
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest


def adapter():
    path = Path.home() / '.hermes/scripts/g1-stop-and-suspend.py'
    spec = importlib.util.spec_from_file_location('g1_stop_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_process_scope_matches_only_campaign_jobs(tmp_path):
    mod = adapter()
    root = tmp_path / 'campaign'
    assert mod.matches_campaign(['python', str(root / 'source/scripts/run_campaign.py'),
                                 '--config', str(root / 'campaign.json')], root)
    assert mod.matches_campaign(['python', '/repo/scripts/train_kaggle.py', '--output-dir',
                                 str(root / 'F1/block1')], root)
    assert not mod.matches_campaign(['python', '/repo/scripts/train_kaggle.py', '--output-dir',
                                     str(tmp_path / 'different')], root)
    assert not mod.matches_campaign(['python', '/repo/scripts/unrelated.py', str(root)], root)
    assert not mod.matches_campaign(['bash', '-c', 'train_kaggle.py ' + str(root)], root)


def test_cutoff_refuses_early_execution_and_avoids_resuspend_after_late_wakeup():
    mod = adapter()
    target = datetime.fromisoformat('2026-11-28T16:50:00+07:00')
    assert mod.cutoff_action(target, datetime.fromisoformat('2026-11-28T16:49:59+07:00')) == 'too_early'
    assert mod.cutoff_action(target, target) == 'execute'
    assert mod.cutoff_action(target, datetime.fromisoformat('2026-11-28T18:00:00+07:00')) == 'missed'
    with pytest.raises(ValueError):
        mod.cutoff_action(datetime(2026, 11, 28, 16, 50), datetime.now(timezone.utc))


def test_dry_run_is_read_only_and_shows_exact_suspend_command(tmp_path, monkeypatch, capsys):
    mod = adapter()
    def forbidden(*args, **kwargs):
        raise AssertionError('dry run must not signal, change cron, or suspend')
    monkeypatch.setattr(mod.os, 'kill', forbidden)
    monkeypatch.setattr(mod.subprocess, 'run', forbidden)
    assert mod.main(['--campaign', str(tmp_path), '--at', '2026-11-28T16:50:00+07:00', '--dry-run']) == 0
    assert not (tmp_path / 'STOP').exists()
    assert '2026-11-28T16:50:00+07:00' in capsys.readouterr().out


def test_stopper_terminates_only_a_real_scoped_child_and_preserves_files(tmp_path):
    mod = adapter()
    script = tmp_path / 'source/scripts/train_kaggle.py'
    script.parent.mkdir(parents=True)
    script.write_text('import time; time.sleep(60)\n')
    checkpoint = tmp_path / 'F1/checkpoints/000000102400'
    checkpoint.mkdir(parents=True)
    (checkpoint / 'test_fixture').write_text('preserve this checkpoint fixture')
    child = subprocess.Popen([sys.executable, str(script), '--output-dir', str(tmp_path / 'F1')])
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    try:
        result = mod.stop_campaign(tmp_path, 1.)
        assert child.pid in result['sigterm_pids']
        assert child.wait(timeout=5) != 0
        assert unrelated.poll() is None
        assert result['remaining_pids'] == []
        assert (tmp_path / 'STOP').is_file()
        assert (checkpoint / 'test_fixture').read_text() == 'preserve this checkpoint fixture'
        mod.save_json(tmp_path / 'result.json', result)
        assert json.loads((tmp_path / 'result.json').read_text())['remaining_pids'] == []
    finally:
        for process in [child, unrelated]:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)


def test_monitor_pause_requires_exact_readback(tmp_path, monkeypatch):
    mod = adapter()
    (tmp_path / 'cron_job_id.txt').write_text('abcdef123456\n')
    def run(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout='  abcdef123456 [paused]\n', stderr='')
    monkeypatch.setattr(mod.subprocess, 'run', run)
    assert mod.pause_monitor(tmp_path)['pause_verified']
    monkeypatch.setattr(mod.subprocess, 'run', lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout='  abcdef123456 [active]\n', stderr=''))
    assert not mod.pause_monitor(tmp_path)['pause_verified']
