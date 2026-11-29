from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_m3_study as study


def test_retry_matches_budgets_before_continuing(monkeypatch):
    calls = []

    def train(model, seed, budget):
        calls.append((model, seed, budget))
        return Path(f"{model}-{seed}-{budget}")

    monkeypatch.setattr(study.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout='["Tesla T4", "Tesla T4"]'))
    monkeypatch.setattr(study, "train_run", train)
    monkeypatch.setattr(study, "improving", lambda run: True)
    # Stop after observing seed 42's training schedule.
    class Finished(Exception):
        pass

    def passes(run):
        if len(calls) > 4:
            raise Finished
        return run.name != f"M3-42-{study.PILOT}"

    monkeypatch.setattr(study, "passes", passes)
    with pytest.raises(Finished):
        study.run_study()
    assert calls[:4] == [(model, 42, budget) for budget in (study.PILOT, 4 * study.PILOT)
                         for model in ("M1", "M3")]
