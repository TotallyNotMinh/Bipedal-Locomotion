"""Benchmark PPO and run one saved Kaggle training segment per notebook version.

Run with the Python selected by the M1 Kaggle notebook. Save the output folder
as a Kaggle version, then attach it as an input to the next version.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from src.training.segments import (BENCHMARK_ENVS, SEGMENT_TARGET,
                                   fixed_command_summary, latest_checkpoint,
                                   segment_steps, stalled)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require_dual_t4():
    import jax
    devices = jax.local_devices()
    if len(devices) != 2 or any("T4" not in device.device_kind for device in devices):
        raise SystemExit(f"Use Kaggle GPU T4 x2; found {[device.device_kind for device in devices]}")


def train_command(model, output, num_envs, steps, profile, *, seed=42, extra=()):
    return [sys.executable, "-u", "scripts/train_kaggle.py", "--model", model,
            "--seed", str(seed), "--num-envs", str(num_envs),
            "--num-timesteps", str(steps), "--actor-upstream", "--diagnose-ppo",
            "--ppo-profile", profile, "--output-dir", str(output), *extra]


def benchmark(output):
    require_dual_t4()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    trials = []
    for profile, num_envs in (("legacy", 128), *(('controlled', n) for n in BENCHMARK_ENVS)):
        run = output / f"{profile}_{num_envs}"
        steps = 2 * num_envs * 20
        command = train_command("M1", run, num_envs, steps, profile,
                                extra=("--benchmark",))
        completed = subprocess.run(command, check=False)
        trial = dict(profile=profile, num_envs=num_envs, environment_steps=steps,
                     completed=completed.returncode == 0, run=str(run))
        if completed.returncode == 0:
            diagnostics = [json.loads(line) for line in (run / "ppo_diagnostic.jsonl").read_text().splitlines()]
            if len(diagnostics) != 2 or not all(math.isfinite(float(value)) for row in diagnostics
                                                   for key, value in row.items() if key not in ("optimizer_update", "environment_steps")):
                raise ValueError(f"Missing or non-finite two-update diagnostics: {run}")
            trial["steps_per_second"] = diagnostics[-1]["steps_per_second"]
            trial["diagnostics"] = diagnostics
            trial["checkpoint_verified"] = read(run / "reload.json")["action_verified"]
            if not trial["checkpoint_verified"]:
                raise ValueError(f"Checkpoint reload failed: {run}")
        trials.append(trial)
        write(output / "benchmark.json", {"trials": trials, "selected_num_envs": None})
    candidates = [row for row in trials if row["profile"] == "controlled" and row["completed"]]
    if not candidates or candidates[0]["num_envs"] != 128:
        raise ValueError("Controlled PPO did not complete at 128 environments")
    selected = candidates[0]
    for row in candidates[1:]:
        if row["steps_per_second"] > selected["steps_per_second"]:
            selected = row
    result = dict(trials=trials, selected_num_envs=selected["num_envs"],
                  selected_profile="controlled", selection_metric="second update environment steps/s")
    write(output / "benchmark.json", result)
    print(json.dumps(result, indent=2))


def validate_previous(previous_run, model, version, seed, num_envs, profile):
    prior = read(previous_run / "manifest.json")
    expected = (model, version - 1, seed, num_envs, profile)
    actual = tuple(prior[key] for key in ("model", "version", "seed", "num_envs", "ppo_profile"))
    if actual != expected:
        raise ValueError(f"Previous segment mismatch: expected {expected}, got {actual}")
    if prior["status"] != "continue" and not (model == "M3" and prior["status"] == "passed"):
        raise ValueError(f"Previous segment status is {prior['status']}; inspect before continuing")
    if not read(previous_run / "reload.json")["action_verified"]:
        raise ValueError("Previous checkpoint reload was not verified")
    checkpoint = latest_checkpoint(previous_run)
    if int(checkpoint.name) != prior["segment_steps"]:
        raise ValueError("Previous checkpoint step does not match manifest")
    return prior


def segment(args):
    require_dual_t4()
    if args.version < 1:
        raise ValueError("Version must be positive")
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise ValueError(f"Use a fresh Kaggle output directory: {output}")
    previous_run = Path(args.previous_run).resolve() if args.previous_run else None
    if (args.version == 1) == bool(previous_run):
        raise ValueError("Version 1 starts fresh; later versions require --previous-run")
    if previous_run:
        prior = read(previous_run / "manifest.json")
        num_envs, profile = prior["num_envs"], prior["ppo_profile"]
        if (num_envs not in BENCHMARK_ENVS or profile != "controlled" or
            not prior.get("flat_audit") or not prior.get("benchmark_manifest") or
            prior.get("settings", {}).get("ppo", {}).get("num_envs") != num_envs):
            raise ValueError("Previous segment lacks a verified flat audit or controlled PPO configuration")
        previous = validate_previous(previous_run, args.model, args.version, args.seed, num_envs, profile)
        audit_source = prior["flat_audit"]
        benchmark_source = prior["benchmark_manifest"]
    else:
        if not args.audit_report or not args.benchmark_manifest:
            raise ValueError("Version 1 requires --audit-report and --benchmark-manifest")
        audit = read(args.audit_report)
        if not audit.get("passed") or audit.get("task") != "G1JoystickFlatTerrain":
            raise ValueError("Flat task audit must pass before training")
        benchmark_result = read(args.benchmark_manifest)
        num_envs = benchmark_result["selected_num_envs"]
        profile = benchmark_result["selected_profile"]
        if num_envs not in BENCHMARK_ENVS or profile != "controlled":
            raise ValueError("Complete the controlled PPO benchmark before training")
        selected = [trial for trial in benchmark_result["trials"]
                    if trial["profile"] == profile and trial["num_envs"] == num_envs]
        if (len(selected) != 1 or not selected[0]["completed"] or
            not selected[0]["checkpoint_verified"] or
            not math.isfinite(selected[0]["steps_per_second"])):
            raise ValueError("Selected PPO benchmark has no verified finite result")
        previous = None
        audit_source = str(Path(args.audit_report).resolve())
        benchmark_source = str(Path(args.benchmark_manifest).resolve())
    m1_gate = None
    if args.model == "M3":
        if not args.m1_gate:
            raise ValueError("M3 requires the passed M1 run via --m1-gate")
        m1_gate = read(Path(args.m1_gate) / "manifest.json")
        if (m1_gate["model"], m1_gate["status"], m1_gate["seed"],
            m1_gate["num_envs"], m1_gate["ppo_profile"]) != ("M1", "passed", args.seed, num_envs, profile):
            raise ValueError("M3 needs a passed M1 run with matching seed and PPO settings")
        if args.version > m1_gate["version"]:
            raise ValueError("M3 has reached the M1 total segment budget")
    steps = segment_steps(SEGMENT_TARGET, num_envs, 20)
    if previous and previous["segment_steps"] != steps:
        raise ValueError("Previous segment has a different step count")
    command = train_command(args.model, output, num_envs, steps, profile, seed=args.seed,
                            extra=("--fixed-command-eval",) + (("--restore-run", str(previous_run)) if previous_run else ()))
    subprocess.run(command, check=True)
    training = read(output / "training.json")
    if training["environment_steps"] != steps or not read(output / "reload.json")["action_verified"]:
        raise ValueError("Training steps or checkpoint verification failed")
    control_dt = read(output / "settings.json")["control_dt"]
    summary = fixed_command_summary(read(output / "fixed_command_evaluation.json"), control_dt)
    history = previous["history"] if previous else [fixed_command_summary(
        read(output / "initial_fixed_command_evaluation.json"), control_dt)]
    history = [*history, summary]
    passed = all(summary[key]["walking_passes"] >= 8 for key in ("0.0", "0.5"))
    needs_inspection = not passed and stalled(history)
    if needs_inspection:
        subprocess.run([sys.executable, "-m", "scripts.evaluate_walking", str(output),
                        str(output / "contact_reward_trace")], check=True)
    diagnostic = [json.loads(line) for line in (output / "ppo_diagnostic.jsonl").read_text().splitlines()]
    if not diagnostic or not all(math.isfinite(row["ppo_kl_mean"]) and
                                 math.isfinite(row["action_near_limit_fraction"]) for row in diagnostic):
        raise ValueError("PPO diagnostics missing or non-finite")
    matched_budget = args.model == "M1" or args.version == m1_gate["version"]
    status = "passed" if passed and matched_budget else "inspect" if needs_inspection else "continue"
    manifest = dict(model=args.model, version=args.version, seed=args.seed, status=status,
                    ppo_profile=profile, num_envs=num_envs, segment_target_steps=SEGMENT_TARGET,
                    segment_steps=steps, cumulative_steps=(previous["cumulative_steps"] if previous else 0) + steps,
                    previous_run=str(previous_run) if previous_run else None,
                    previous_checkpoint=str(latest_checkpoint(previous_run)) if previous_run else None,
                    m1_gate=str(args.m1_gate) if args.m1_gate else None,
                    flat_audit=audit_source,
                    benchmark_manifest=benchmark_source,
                    settings=read(output / "settings.json"), history=history,
                    walking_gate_met=passed,
                    latest_ppo_diagnostic=diagnostic[-1],
                    fall_causes={str(s["forward_command_mps"]): [e["termination"] for e in s["episodes"]]
                                 for s in read(output / "fixed_command_evaluation.json")["scenarios"]},
                    optimizer_and_environment_state="reinitialized at each segment boundary")
    write(output / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("model", "version", "status", "cumulative_steps")}, indent=2))


def compare(m1_run, m3_run, output):
    m1_run, m3_run, output = map(lambda path: Path(path).resolve(), (m1_run, m3_run, output))
    left, right = (read(run / "manifest.json") for run in (m1_run, m3_run))
    if (left["model"], right["model"], left["status"], right["status"]) != (
        "M1", "M3", "passed", "passed"
    ):
        raise ValueError("Recovery comparison requires passed M1 and M3 runs")
    for key in ("seed", "num_envs", "ppo_profile", "version", "cumulative_steps"):
        if left[key] != right[key]:
            raise ValueError(f"Recovery comparison has different {key}")
    evaluations = [read(run / "fixed_command_evaluation.json")["scenarios"]
                   for run in (m1_run, m3_run)]
    for command_index, speed in enumerate((0.0, 0.5)):
        scenarios = [evaluation[command_index] for evaluation in evaluations]
        seeds = [[episode["seed"] for episode in scenario["episodes"]] for scenario in scenarios]
        if any(float(scenario["forward_command_mps"]) != speed for scenario in scenarios) or seeds[0] != seeds[1]:
            raise ValueError("M1 and M3 fixed-command scenarios or seeds differ")
    output.mkdir(parents=True, exist_ok=False)
    for model, run in (("m1", m1_run), ("m3", m3_run)):
        subprocess.run([sys.executable, "-m", "scripts.evaluate_walking", str(run),
                        str(output / model), "--final"], check=True)
    m1_scores = read(output / "m1/scores.json")
    m3_scores = read(output / "m3/scores.json")
    paired = []
    for m1_episode, m3_episode in zip(m1_scores["episodes"], m3_scores["episodes"], strict=True):
        if (m1_episode["seed"], m1_episode["scenario"]) != (m3_episode["seed"], m3_episode["scenario"]):
            raise ValueError("Recovery evaluation seeds or scenarios differ")
        differences = {}
        for key in ("survived", "tracking_error_mps", "recovered", "recovery_confirmation_s",
                    "two_second_error_integral_m", "fall_before_event", "fall_in_window"):
            if key in m1_episode:
                left_value, right_value = m1_episode[key], m3_episode[key]
                differences[key] = None if left_value is None or right_value is None else right_value - left_value
        paired.append(dict(seed=m1_episode["seed"], scenario=m1_episode["scenario"],
                           m1=m1_episode, m3=m3_episode, m3_minus_m1=differences))
    write(output / "comparison.json", dict(seed=left["seed"],
                                             cumulative_steps=left["cumulative_steps"], paired=paired))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark_parser = commands.add_parser("benchmark")
    benchmark_parser.add_argument("--output-dir", default="/kaggle/working/g1_benchmark")
    segment_parser = commands.add_parser("segment")
    segment_parser.add_argument("--model", choices=("M1", "M3"), required=True)
    segment_parser.add_argument("--version", type=int, required=True)
    segment_parser.add_argument("--seed", type=int, default=42)
    segment_parser.add_argument("--benchmark-manifest", help="Required for version 1")
    segment_parser.add_argument("--audit-report", help="Required for version 1")
    segment_parser.add_argument("--previous-run")
    segment_parser.add_argument("--m1-gate")
    segment_parser.add_argument("--output-dir", required=True)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--m1-run", required=True)
    compare_parser.add_argument("--m3-run", required=True)
    compare_parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.command == "benchmark":
        benchmark(args.output_dir)
    elif args.command == "segment":
        segment(args)
    else:
        compare(args.m1_run, args.m3_run, args.output_dir)


if __name__ == "__main__":
    main()
