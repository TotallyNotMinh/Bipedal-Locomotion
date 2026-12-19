# Temporal-context study (M1 / M2 / M3)

Answers research question RQ2 of [`PLAN-1.md`](PLAN-1.md): **does a short history of
observations help the G1 policy cope with dynamics it cannot see, such as a sudden change of
floor friction or a push?**

## Design

| Model | Actor input | Purpose |
|---|---|---|
| **M1** | 106 (current input) | baseline |
| **M2** | 106 + 465 values of fresh N(0, 1) noise | **capacity control**: same network size as M3, but the extra inputs carry no information |
| **M3** | 106 + 5 × 93 history | frames t-1 … t-5 of gyro, gravity direction, joint angles, joint velocities and last action (`obs[3:9]`, `obs[12:99]`) |

Comparing M3 with M2, not only with M1, separates "the history helps" from "a bigger first
layer helps".

**Fair start.** All three models fine-tune from the **same base checkpoint** (the S3
checkpoint of the curriculum). M2 and M3 are made from it with
`scripts/expand_obs_checkpoint.py`, which adds the new inputs with **zero weights**. So at the
start all three produce exactly the same actions; the study script checks this before training.
For M3 the new inputs get the normaliser statistics of the entries they copy, and for M2
mean 0 / std 1, which matches N(0, 1). They then train with the same seeds, steps, stage and
PPO settings, so the only difference is the input.

**Training conditions** (`configs/stages/periodic_v3_T_robust.json`): S3 command mix and reward,
plus random pushes (0.1–1.0 m/s every 5–10 s) and foot friction drawn from U(0.3, 1.2) per
episode. In half of the episodes the friction switches once, to a new value, at a random time.
The actor never sees the friction value; it can only infer it from how the robot moves.

**Evaluation** (100 episodes × 20 s per cell, `EVAL_SCENARIOS` in `src/envs/g1_v3.py`):

| Scenario | What happens |
|---|---|
| `nominal` | friction 1.0; also the S1–S3 gate tests (retention: no forgotten skills) |
| `low_friction` | friction 0.25 for the whole episode, **lower than anything seen in training** |
| `friction_switch` | friction 1.0 → 0.3 at 5 s |
| `push` | 1 m/s sideways push at 5 s |

Commands: walk 0.5 m/s, walk 1.0 m/s, run 2.0 m/s. Metrics: survival, error of the 1 s-averaged
velocity, share of episodes that recover, and time to recover. "Recovered" means the 1 s-averaged
velocity error is back under the gate limit, max(0.08, 0.2·|v|), and stays there.

Three seeds per model; tables report mean ± std over seeds with each seed's value shown.

## Running it

```bash
# 1. Base checkpoint: run the curriculum until S3 passes
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/curriculum --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8 --stop-after S3
#    it halts once S3 passes; the S3 checkpoint is "passed_checkpoint" in runs/curriculum/state.json

# 2. The study: 3 models x 3 seeds x 2 blocks, then the evaluation matrix
$PYTHON -u scripts/run_temporal_study.py --run-dir runs/study \
  --base-checkpoint runs/curriculum/S3_blockNN/train/checkpoints/000049152000

# 3. Tables and plots -> runs/study/analysis/
$PYTHON scripts/analyze_temporal_study.py --run-dir runs/study

# 4. Side-by-side video, same push for both
$PYTHON scripts/render_compare_video.py --scenario push --command 1.0 0 0 \
  --checkpoint runs/study/M1_s0/block02/train/checkpoints/000049152000 --label "M1 no history" \
  --checkpoint runs/study/M3_s0/block02/train/checkpoints/000049152000 --label "M3 5-step history" \
  --out runs/study/videos/push_walk1p0.mp4
```

`run_temporal_study.py` keeps its progress in `runs/study/state.json`. Create `runs/study/STOP`
to pause it after the current block or evaluation, then run the same command again to resume.
For a quick check of the whole pipeline, use a small run:
`--seeds 1 --blocks 1 --block-steps 2560000 --num-envs 1024 --num-minibatches 8 --scenarios nominal push --cases walk0p5 --skip-retention`.

A single evaluation by hand:

```bash
$PYTHON scripts/train_kaggle.py --eval-only --restore <checkpoint> \
  --v3-stage configs/stages/periodic_v3_T_robust.json --eval-command 1.0 0 0 \
  --eval-scenario push --output-dir /tmp/eval_push
```

The history setting is read from the checkpoint's `m1_config.json`. The script refuses a
`--history-steps` that does not match the checkpoint's input size.

## Optional: gait-style fine-tune (S3_style), after the study

A gait probe of the S2 policy found three differences from human walking:

- the stance knees bend 41–48°;
- at 1 m/s the robot takes 157 steps/min;
- at 0.5 m/s the arms barely swing.

The reward causes this. The pelvis-height target comes from the `knees_bent` keyframe (0.755 m, with
the knees at 38°). The knee penalty only starts at 1.0 rad (57°), so it never applies.
`configs/stages/periodic_v3_S3_style.json` makes these changes:

| Setting | S3 | S3_style |
|---|---|---|
| Pelvis-height target | 0.755 m (keyframe) | 0.78 m (knees at about 23°) |
| `knee_stance_max` | 1.0 rad | 0.5 rad |
| Gait clock (`walk_freq_base` + `walk_freq_gain` × speed) | 1.0 + 0.3 × v Hz | 0.85 + 0.2 × v Hz |
| `arm_gain_walk` | 0.5 | 0.8 |
| `lambda_style` | 0.8 | 1.0 |

Observations and actions are the same as in S3, so the S3 checkpoint warm-starts directly. The S1–S3 gates
still apply. `--min-blocks 2` forces at least two blocks of training, even if the gates already pass after
the first.

```bash
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/style --start-stage S3 \
  --init-checkpoint <S3 passed_checkpoint> --stage-file S3=configs/stages/periodic_v3_S3_style.json \
  --gamma 0.97 --seed 7 --min-blocks 2 --max-blocks 4 --patience 3 --stop-after S3
# compare the gait before and after
$PYTHON scripts/probe_v3_policy.py --checkpoint <style checkpoint> \
  --stage configs/stages/periodic_v3_S3_style.json --cases fwd0p5 fwd1p0 back0p4 left0p3 turn --out runs/style/probe.json
```

Use the style policy only for the demo and gait figures, and label it in every video. The M1/M2/M3
results all come from the unchanged S3 base policy.

## Results

Fill in from `runs/study/analysis/table.md` and `retention.md` after the run.

## Scope: what was not done, and why

| Not done | Reason |
|---|---|
| M4 (learned history encoder) | RQ4 compares encoders with stacking; it only matters once stacking has been shown to help. Brax PPO has no ready-made encoder network, so it would need a custom one. |
| LSTM / Transformer policy | Needs a recurrent PPO pipeline. History stacking is the simplest test of whether memory helps at all. |
| Other history lengths (RQ3) | One length (K = 5, 0.1 s) within the compute budget. The code supports any K (`--history-steps`). |
| Real robot | No hardware. The actor uses only on-board signals, so the policy is deployable in principle. |
| Terrain and stairs | Terrain generator exists (`src/envs/terrain.py`), but it is not connected to this policy. S4's higher steps prepare for stairs. |
