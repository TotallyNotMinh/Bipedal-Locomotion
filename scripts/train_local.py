"""Run the existing M1 or M3 trainer on a local GPU.

Run from the repository root with the configured training Python.
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("M1", "M3"), default="M3")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--num-timesteps", type=int,
                        help="Train for this many environment steps; omit for a two-update smoke run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        help="Fresh output directory; defaults to a unique directory under results/")
    parser.add_argument("--fixed-command-eval", action="store_true",
                        help="Evaluate standing and 0.5 m/s walking before and after training")
    parser.add_argument("--diagnose-ppo", action="store_true",
                        help="Record PPO diagnostics at each update")
    args = parser.parse_args()

    if args.num_envs < 1 or (args.num_timesteps is not None and args.num_timesteps < 1):
        parser.error("Environment count and step budget must be positive")

    label = "smoke" if args.num_timesteps is None else f"{args.num_timesteps}_steps"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir or ROOT / "results" / f"{args.model.lower()}_local_{label}_{stamp}_{uuid4().hex[:8]}"
    output = output.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")

    command = [sys.executable, "-u", str(ROOT / "scripts/train_kaggle.py"),
               "--model", args.model, "--num-envs", str(args.num_envs),
               "--seed", str(args.seed), "--actor-upstream", "--output-dir", str(output)]
    if args.num_timesteps is None:
        command.append("--smoke")
    else:
        command.extend(("--num-timesteps", str(args.num_timesteps)))
    if args.fixed_command_eval:
        command.append("--fixed-command-eval")
    if args.diagnose_ppo:
        command.append("--diagnose-ppo")

    environment = os.environ.copy()
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    print(f"Training {args.model} on {args.num_envs} local environment(s). Output: {output}", flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)
    print(f"Checkpoint verified in {output}", flush=True)


if __name__ == "__main__":
    main()
