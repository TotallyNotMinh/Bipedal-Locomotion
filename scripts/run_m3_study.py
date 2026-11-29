"""Run the gated M3 study with the configured Kaggle Python from the repository root."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from src.training.walking_metrics import summarize

ROOT = Path("results/m3_walking_study")
PILOT = 1_280_000


def read(path):
    return json.loads(path.read_text())


def train_run(model, seed, budget):
    run = ROOT / f"{model.lower()}_{seed}_{budget}"
    if not run.exists():
        subprocess.run([sys.executable, "scripts/train_kaggle.py", "--model", model, "--seed", str(seed),
                        "--num-envs", "64", "--num-timesteps", str(budget), "--actor-upstream",
                        "--diagnose-ppo", "--fixed-command-eval", "--output-dir", str(run)], check=True)
    settings = read(run / "settings.json")
    if (settings["model"], settings["seed"], settings["actor_width"], settings["ppo"]["num_envs"],
        settings["ppo"]["num_timesteps"]) != (model, seed, 103 if model == "M1" else 763, 64, budget):
        raise ValueError(f"Unexpected saved configuration in {run}")
    training = read(run / "training.json")
    print(f"{run}: {budget / training['elapsed_seconds']:.1f} environment steps/s including evaluations", flush=True)
    if not read(run / "reload.json")["action_verified"]:
        raise ValueError(f"Unverified checkpoint in {run}")
    return run


def passes(run):
    passed = read(run / "fixed_command_evaluation.json")["passed"]
    if not passed:
        out = run / "walking_replay"
        if not out.exists():
            subprocess.run([sys.executable, "-m", "scripts.evaluate_walking", str(run), str(out)], check=True)
        if not (out / "scores.json").is_file():
            raise ValueError(f"Incomplete diagnostic replay in {out}")
    return passed


def improving(run):
    def means(filename):
        return [(np.mean([e["steps"] for e in s["episodes"]]), s["means"]["tracking_error_mps"])
                for s in read(run / filename)["scenarios"]]
    before = means("initial_fixed_command_evaluation.json")
    after = means("fixed_command_evaluation.json")
    return all(b[0] > a[0] and b[1] < a[1] for a, b in zip(before, after))


def run_study():
    # Check hardware in a short-lived process to release JAX allocations before PPO.
    probe = subprocess.run([sys.executable, "-c",
                            "import json, jax; print(json.dumps([d.device_kind for d in jax.local_devices()]))"],
                           capture_output=True, text=True, check=True)
    devices = json.loads(probe.stdout.strip().splitlines()[-1])
    if len(devices) != 2 or any("T4" not in name for name in devices):
        raise SystemExit(f"The walking study requires the configured dual-T4 runtime. Found {devices}.")
    budget = PILOT
    while True:
        for model in ("M1", "M3"):
            run = train_run(model, 42, budget)
            if not passes(run):
                if budget == PILOT and improving(run):
                    budget = 4 * PILOT
                    break
                raise SystemExit(f"{run} failed walking validation. Inspect its fixed-command trials and PPO trace.")
        else:
            break
    report = []
    for seed in (42, 43, 44):
        pair = [train_run(model, seed, budget) for model in ("M1", "M3")]
        if not all(passes(run) for run in pair):
            raise SystemExit(f"Walking validation failed for training seed {seed}.")
        summaries = []
        for run in pair:
            out = run / "held_out"
            if not out.exists():
                subprocess.run([sys.executable, "-m", "scripts.evaluate_walking", str(run), str(out),
                                "--final"], check=True)
            results = read(out / "scores.json")
            seconds = read(run / "training.json")["elapsed_seconds"]
            summaries.append(dict(actor_parameters=results["actor_parameters"], steps=budget,
                                  elapsed_seconds=seconds, steps_per_second=budget/seconds,
                                  allocated_gpu_hours=2 * seconds / 3600, scenarios=summarize(results["episodes"])))
        left, right = [read(run / "held_out/scores.json")["episodes"] for run in pair]
        paired = []
        for a, b in zip(left, right, strict=True):
            if (a["seed"], a["scenario"]) != (b["seed"], b["scenario"]):
                raise ValueError("Evaluation trials differ")
            differences = {}
            for metric in ("survived", "tracking_error_mps", "recovered", "recovery_confirmation_s",
                           "two_second_error_integral_m", "fall_before_event", "fall_in_window"):
                if metric in a:
                    differences[metric] = None if a[metric] is None or b[metric] is None else b[metric]-a[metric]
            paired.append(dict(eval_seed=a["seed"], scenario=a["scenario"], m3_minus_m1=differences))
        report.append(dict(training_seed=seed, m1=summaries[0], m3=summaries[1], paired=paired))
        (ROOT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run_study()
