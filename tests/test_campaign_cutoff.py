"""Absolute user cutoff must override the longer campaign budget."""

from datetime import datetime
from pathlib import Path

import pytest

from scripts.run_campaign import CampaignRunner, CampaignStopped


def guard_fixture(tmp_path, now):
    runner = object.__new__(CampaignRunner)
    runner.stop_requested = False
    runner.output = tmp_path
    runner.clock = lambda: datetime.fromisoformat(now).timestamp()
    runner.free_gb = lambda path: 100.
    runner.state = {'started_at': datetime.fromisoformat('2026-11-28T11:00:00+07:00').timestamp()}
    runner.config = dict(deadline_hours=168, min_free_gb=15,
                         stop_at='2026-11-28T16:50:00+07:00', stop_file=str(tmp_path / 'STOP'))
    return runner


def test_absolute_cutoff_stops_even_when_relative_deadline_has_not_expired(tmp_path):
    runner = guard_fixture(tmp_path, '2026-11-28T16:50:00+07:00')
    with pytest.raises(CampaignStopped, match='cutoff'):
        runner.guard()


def test_stop_file_blocks_dispatch_before_cutoff(tmp_path):
    runner = guard_fixture(tmp_path, '2026-11-28T12:00:00+07:00')
    (tmp_path / 'STOP').write_text('user requested stop')
    with pytest.raises(CampaignStopped, match='STOP'):
        runner.guard()


def test_guard_allows_pre_cutoff_run_without_stop_sentinel(tmp_path):
    guard_fixture(tmp_path, '2026-11-28T12:00:00+07:00').guard()
