"""Flat walking and event recovery criteria for deterministic evaluation."""

import numpy as np


TRACKING_TOLERANCE = 0.15


def walking_pass(survived, mean_error):
    return bool(survived and mean_error <= TRACKING_TOLERANCE)


def summarize(episodes):
    """Aggregate by scenario with explicit denominators for censored metrics."""
    summary = []
    groups = sorted(set((e["controller"], e["scenario"]) for e in episodes))
    for controller, scenario in groups:
        group = [e for e in episodes if (e["controller"], e["scenario"]) == (controller, scenario)]
        row = dict(controller=controller, scenario=scenario, trials=len(group))
        for metric in ("survived", "duration_s", "walking_pass", "tracking_error_mps", "recovered",
                       "recovery_confirmation_s", "two_second_error_integral_m", "fall_before_event",
                       "fall_in_window", "event_reached"):
            if metric in group[0]:
                values = [e[metric] for e in group if e[metric] is not None]
                row[metric] = dict(mean=float(np.mean(values)) if values else None, count=len(values))
        summary.append(row)
    return summary


def score_episode(errors, fell, dt, horizon, event_step=None):
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not 0 < len(errors) <= horizon or not np.isfinite(errors).all():
        raise ValueError("Expected a finite tracking error for every completed step")
    survived = len(errors) == horizon and not fell
    score = dict(survived=survived, walking_pass=walking_pass(survived, errors.mean()),
                 duration_s=len(errors) * dt, tracking_error_mps=float(errors.mean()))
    if event_step is None:
        return score
    post = errors[event_step:]
    held = round(1 / dt)
    window = round(2 / dt)
    streak = 0
    recovery = None
    for i, error in enumerate(post, 1):
        streak = streak + 1 if error <= TRACKING_TOLERANCE else 0
        if streak == held and not (fell and i == len(post)):
            recovery = i * dt
            break
    score.update(event_reached=bool(len(post)), recovered=recovery is not None,
                 recovery_confirmation_s=recovery,
                 fall_before_event=bool(fell and not len(post)),
                 fall_in_window=bool(fell and 0 < len(post) <= window),
                 two_second_error_integral_m=float(post[:window].sum() * dt)
                 if len(post) >= window else None)
    return score
