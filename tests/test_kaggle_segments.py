"""Segment accounting and compatibility without a GPU training session."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import kaggle_segments as runner
from src.training.segments import (COMPATIBLE_PPO, COMPATIBLE_SETTINGS,
                                   apply_ppo_profile, check_compatible,
                                   segment_steps, stalled)


def test_controlled_ppo_and_exact_rollout_count():
    ppo = apply_ppo_profile({"unroll_length": 20}, "controlled", 256)
    assert (ppo["learning_rate"], ppo["batch_size"], ppo["num_minibatches"],
            ppo["num_updates_per_batch"]) == (3e-4, 64, 4, 4)
    assert segment_steps(10_000_000, 256, 20) % 5120 == 0
    assert segment_steps(10_000_000, 256, 20) >= 10_000_000
    with pytest.raises(ValueError, match="multiple of 64"):
        apply_ppo_profile({}, "controlled", 130)


def test_checkpoint_compatibility_rejects_observation_and_ppo_changes():
    previous = {key: None for key in COMPATIBLE_SETTINGS}
    previous["ppo"] = {key: None for key in COMPATIBLE_PPO}
    current = json.loads(json.dumps(previous))
    check_compatible(previous, current)
    current["actor_width"] = 104
    current["ppo"]["learning_rate"] = 0.01
    with pytest.raises(ValueError, match="actor_width.*ppo.learning_rate"):
        check_compatible(previous, current)


def test_checkpoint_compatibility_accepts_json_roundtrip_of_shapes_and_network():
    previous = {key: None for key in COMPATIBLE_SETTINGS}
    previous["network"] = {"policy_hidden_layer_sizes": [512, 256]}
    previous["observation_shapes"] = {"state": [128]}
    previous["ppo"] = {key: None for key in COMPATIBLE_PPO}
    current = json.loads(json.dumps(previous))
    current["network"]["policy_hidden_layer_sizes"] = (512, 256)
    current["observation_shapes"]["state"] = (128,)
    check_compatible(previous, current)
    current["observation_shapes"]["state"] = (129,)
    with pytest.raises(ValueError, match="observation_shapes"):
        check_compatible(previous, current)


def test_two_segments_without_survival_gain_stop():
    def summary(duration):
        return {key: {"mean_duration_s": duration} for key in ("0.0", "0.5")}
    assert not stalled([summary(1), summary(1.1)])
    assert stalled([summary(1), summary(1.2), summary(1)])
    assert not stalled([summary(1), summary(1.2), summary(1.3)])


def test_second_saved_segment_advances_cumulative_steps(tmp_path, monkeypatch):
    benchmark = tmp_path / "benchmark.json"
    runner.write(benchmark, {"selected_num_envs": 128, "selected_profile": "controlled",
                             "trials": [dict(profile="controlled", num_envs=128, completed=True,
                                             checkpoint_verified=True, steps_per_second=100.)]})
    audit = tmp_path / "flat_task_audit.json"
    runner.write(audit, {"passed": True, "task": "G1JoystickFlatTerrain"})
    monkeypatch.setattr(runner, "require_dual_t4", lambda: None)
    calls = []

    def evaluation(steps):
        return {"scenarios": [dict(forward_command_mps=speed,
                                   episodes=[dict(steps=steps, tracking_error_mps=0.5,
                                                  walking_pass=False, termination=["torso inversion"])
                                             for _ in range(10)]) for speed in (0.0, 0.5)]}

    def fake_train(command, check):
        calls.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir()
        steps = int(command[command.index("--num-timesteps") + 1])
        (output / "checkpoints" / str(steps).zfill(12)).mkdir(parents=True)
        runner.write(output / "settings.json", {"model": "M1", "control_dt": 0.02,
                                                "ppo": {"num_envs": 128}})
        runner.write(output / "training.json", {"environment_steps": steps})
        runner.write(output / "reload.json", {"action_verified": True})
        runner.write(output / "initial_fixed_command_evaluation.json", evaluation(50))
        runner.write(output / "fixed_command_evaluation.json", evaluation(55 + len(calls)))
        (output / "ppo_diagnostic.jsonl").write_text(json.dumps({"ppo_kl_mean": 0.01,
                                                                    "action_near_limit_fraction": 0.2}) + "\n")

    monkeypatch.setattr(runner.subprocess, "run", fake_train)
    first = tmp_path / "m1_v1"
    second = tmp_path / "m1_v2"
    runner.segment(SimpleNamespace(model="M1", version=1, seed=42, benchmark_manifest=benchmark,
                                   audit_report=audit,
                                   previous_run=None, m1_gate=None, output_dir=first))
    runner.segment(SimpleNamespace(model="M1", version=2, seed=42, benchmark_manifest=None,
                                   audit_report=None,
                                   previous_run=first, m1_gate=None, output_dir=second))
    first_manifest = runner.read(first / "manifest.json")
    second_manifest = runner.read(second / "manifest.json")
    assert second_manifest["cumulative_steps"] == 2 * first_manifest["segment_steps"]
    assert second_manifest["version"] == 2
    assert second_manifest["flat_audit"] == str(audit.resolve())
    assert second_manifest["benchmark_manifest"] == str(benchmark.resolve())
    assert "--restore-run" in calls[1]


def test_recovery_comparison_rejects_unmatched_budget_before_evaluation(tmp_path, monkeypatch):
    m1, m3 = tmp_path / "m1", tmp_path / "m3"
    m1.mkdir()
    m3.mkdir()
    shared = dict(status="passed", seed=42, num_envs=128, ppo_profile="controlled", version=2)
    runner.write(m1 / "manifest.json", dict(shared, model="M1", cumulative_steps=20_000_000))
    runner.write(m3 / "manifest.json", dict(shared, model="M3", cumulative_steps=10_000_000))
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: pytest.fail("Unexpected recovery run"))
    with pytest.raises(ValueError, match="different cumulative_steps"):
        runner.compare(m1, m3, tmp_path / "recovery")


def test_recovery_comparison_pairs_identical_seeds(tmp_path, monkeypatch):
    m1, m3 = tmp_path / "m1", tmp_path / "m3"
    for model, run in (("M1", m1), ("M3", m3)):
        run.mkdir()
        runner.write(run / "manifest.json", dict(model=model, status="passed", seed=42,
                                                  num_envs=128, ppo_profile="controlled",
                                                  version=2, cumulative_steps=20_000_000))
        runner.write(run / "fixed_command_evaluation.json", {"scenarios": [
            dict(forward_command_mps=speed, episodes=[{"seed": seed} for seed in range(10000, 10010)])
            for speed in (0.0, 0.5)]})

    def evaluate(command, check):
        output = Path(command[-2])
        output.mkdir()
        model_bonus = output.name == "m3"
        episodes = [dict(seed=seed, scenario=scenario, survived=model_bonus,
                         tracking_error_mps=0.2 - 0.1 * model_bonus)
                    for scenario in ("stand", "forward") for seed in range(20000, 20002)]
        runner.write(output / "scores.json", {"episodes": episodes})

    monkeypatch.setattr(runner.subprocess, "run", evaluate)
    output = tmp_path / "comparison"
    runner.compare(m1, m3, output)
    paired = runner.read(output / "comparison.json")["paired"]
    assert len(paired) == 4
    assert paired[0]["m3_minus_m1"]["survived"] == 1
    assert paired[0]["m3_minus_m1"]["tracking_error_mps"] == pytest.approx(-0.1)
