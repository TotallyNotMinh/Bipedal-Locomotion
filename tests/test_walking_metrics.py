import numpy as np
import pytest

from src.training.walking_metrics import score_episode


def test_walking_requires_survival_and_tracking():
    assert score_episode([0.14] * 1000, False, .02, 1000)["walking_pass"]
    assert not score_episode([0.] * 50, True, .02, 1000)["walking_pass"]
    assert not score_episode([0.16] * 1000, False, .02, 1000)["walking_pass"]


def test_recovery_clock_starts_at_event_and_requires_contiguous_second():
    errors = [0.] * 250 + [0.] * 49 + [.5] + [0.] * 50
    score = score_episode(errors, False, .02, 350, 250)
    assert score["recovery_confirmation_s"] == 2.
    assert score["two_second_error_integral_m"] == pytest.approx(.01)
    assert not score_episode([.2] * 350, False, .02, 350, 250)["recovered"]


def test_falls_are_counted_even_when_recovery_window_is_incomplete():
    for steps in (249, 250, 251, 300):
        score = score_episode(np.zeros(steps), True, .02, 1000, 250)
        assert score["fall_before_event"] == (steps <= 250)
        assert score["fall_in_window"] == (steps > 250)
        assert score["two_second_error_integral_m"] is None
        assert score["recovery_confirmation_s"] is None
