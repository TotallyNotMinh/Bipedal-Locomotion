# Saved M1 and M3 walking runs

The [Kaggle notebook](kaggle/m1-baseline.ipynb) runs this workflow. Leave
`stage = "prepare"` for its first version, then set `stage = "m1"` and
`version = 1` after attaching the preparation output. Increment `version`
and attach the preceding segment in each later session. Set `stage = "m3"`
after M1 passes, then `stage = "compare"` after M3 passes. The notebook bundles
the trainer files so a Git push is unnecessary.

The shell commands below assume an already configured Playground/Brax Python
on **Kaggle GPU T4 x2**. Keep
`configs/terrain.yaml`, the G1 mesh assets, and the package versions the same
across versions. Save each notebook version's `/kaggle/working` output and
attach it as an input to the next version. Commands below run from the
repository root with that Python.

## 1. Check the flat task

```bash
python -m scripts.audit_flat_task --output-dir /kaggle/working/g1_flat_audit
```

The audit uses the same seed and zero motor action in the generated flat scene
and Playground's standard `G1JoystickFlatTerrain`. It writes reset pose,
contact, actor and critic observation, reward, and termination differences to
`flat_task_audit.json`. The pass check compares reset and the first step within
`1e-3`, the first five contact readings, and terminal time within five control
steps; later contact paths can diverge from small floating-point differences.
Resolve a discrepancy before training. The existing
20-second fixed-command evaluation remains the walking acceptance test.

## 2. Benchmark PPO on both T4s

```bash
python -m scripts.kaggle_segments benchmark --output-dir /kaggle/working/g1_benchmark
```

The benchmark runs two updates at 128 environments with the previous
`1e-4`/one-pass configuration, then 128, 256, and 512 environments with the
controlled configuration: 64 samples per minibatch, `num_envs / 64`
minibatches, four PPO passes, and learning rate `3e-4`. Each run uses a separate
process, verifies its checkpoint action, and records finite PPO diagnostics.
`benchmark.json` selects the largest configuration that sets a new
environment-steps-per-second high using the second update. Keep this file for
all later versions.

## 3. Train one saved segment per version

Start M1 from fresh weights:

```bash
python -m scripts.kaggle_segments segment --model M1 --version 1 \
  --audit-report /kaggle/working/g1_flat_audit/flat_task_audit.json \
  --benchmark-manifest /kaggle/working/g1_benchmark/benchmark.json \
  --output-dir /kaggle/working/m1_v1
```

Attach `m1_v1`, the audit, and the benchmark output to a new Kaggle version.
Then run:

```bash
python -m scripts.kaggle_segments segment --model M1 --version 2 \
  --audit-report /kaggle/input/FLAT_AUDIT/g1_flat_audit/flat_task_audit.json \
  --benchmark-manifest /kaggle/input/BENCHMARK/g1_benchmark/benchmark.json \
  --previous-run /kaggle/input/M1_V1/m1_v1 \
  --output-dir /kaggle/working/m1_v2
```

Replace the input paths with the actual Kaggle mounts. Repeat with the prior
version only while its `manifest.json` status is `continue`. Each version
requests 10 million steps and rounds up to a complete rollout batch. The
manifest records the exact segment and cumulative counts. Brax restores the
policy, value network, and observation statistics. Its optimizer and live
environment state restart at every boundary. Checkpoint compatibility and
saved policy action are checked before the next segment trains.

Every segment evaluates ten held-out seeds at **0 and 0.5 m/s** for 20 seconds.
`manifest.json` records duration, tracking error, fall causes, action
saturation, PPO KL, and gate status. `passed` requires at least 8/10 trials
per command to reach 20 seconds with mean planar tracking error at most
0.15 m/s. If neither command gains survival duration over two segments, status
becomes `inspect`; `contact_reward_trace/` contains per-step contact, reward,
speed, gravity, and termination traces. Inspect these before another segment.

## 4. Train M3 after M1 passes

Once M1's manifest says `passed`, start M3 with fresh weights and the same
benchmark. Point `--m1-gate` at that passed M1 run:

```bash
python -m scripts.kaggle_segments segment --model M3 --version 1 \
  --audit-report /kaggle/input/FLAT_AUDIT/g1_flat_audit/flat_task_audit.json \
  --benchmark-manifest /kaggle/input/BENCHMARK/g1_benchmark/benchmark.json \
  --m1-gate /kaggle/input/PASSED_M1/m1_vN \
  --output-dir /kaggle/working/m3_v1
```

Attach each M3 output and pass it as `--previous-run` to the next version.
M3 uses the same number of segments and exact cumulative step budget as M1.
The fixed-command seeds are identical for both. After M3 also passes the
fixed-command gate, run the paired recovery comparison:

```bash
python -m scripts.kaggle_segments compare \
  --m1-run /kaggle/input/PASSED_M1/m1_vN \
  --m3-run /kaggle/input/PASSED_M3/m3_vN \
  --output-dir /kaggle/working/recovery_comparison
```

This verifies both gates and equal budgets before running `--final` on the
same held-out seeds, then writes paired episodes to `comparison.json`.

The first 10 million steps are a progress check, not a promised walking
solution. Save the full run directory, including `checkpoints`,
`ppo_diagnostic.jsonl`, `fixed_command_evaluation.json`, `training.json`,
`reload.json`, and `manifest.json`.
