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

Five seeds per model (the plan had three; two were added on 2026-12-20 because the first
seeds showed no clear difference). Tables report mean ± std over seeds with each seed's value shown.

**Evaluation scenarios fix the perturbation.** When `--eval-scenario` is given, the stage's random
training pushes are switched off, so `nominal` is clean and `push` has exactly one scripted push
(fix `e0b70cc`; before it, T_robust's random pushes also ran during every evaluation).

## Running it

```bash
# 1. Base checkpoint: run the curriculum until S3 passes
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/curriculum --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8 --stop-after S3
#    it halts once S3 passes; the S3 checkpoint is "passed_checkpoint" in runs/curriculum/state.json

# 2. The study: 3 models x 3 seeds x 2 blocks, then the evaluation matrix
#    (more seeds later: run the same command with --seeds 5; finished jobs are skipped)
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

### S3_style result (2026-12-21)

Run log:
- passed at block 2: all 8 S1–S3 gates pass, and run2p0 has 17 % flight;
- checkpoint `runs/style/S3_block02/train/checkpoints/000049152000`;
- probes: `study_results/probe_base.json` and `probe_style.json`.

| Walk 0.5 / 1.0 m/s | Before (S3 base) | S3_style | Human reference |
|---|---|---|---|
| Mean knee flexion | 46° / 46° | **34° / 35°** | about 15–25° |
| Cadence (steps/min) | 138 / 159 | **114 / 144** | about 100–120 |
| Double support | 26 % / 24 % | 21 % / 16 % | about 20 % |
| Arm–leg coupling (contralateral corr.) | −0.07 / +0.12 | **+0.77 / +0.81** | strongly positive |
| Pelvis height | 0.75 m | 0.77 m | — |

The gait is clearly less crouched, slower-stepping and has real arm swing, though the knees are
still more bent than a human's. The running gait is unchanged (flight 15 → 18 %). Demo only:
not part of the M1/M2/M3 comparison.

Videos are in `runs/videos/` on the server, and `runs/aws/videos/` locally:

| File | Content |
|---|---|
| `gait_walk0p5.mp4`, `gait_walk1p0.mp4` | Base vs S3_style |
| `slippery_base_vs_M1.mp4` | μ 0.25, before vs after robust fine-tune |
| `push_M1_vs_M3.mp4` | M1 vs M3 under the same push |
| `run2p0.mp4` | Running at 2.0 m/s |

## Results

**Finished 2026-12-21 12:10 UTC (5 seeds × 3 models, base re-evaluated without random pushes).**
Full tables and plots: [`study_results/`](study_results/) (`table.md`, `retention.md`,
`results.csv`, `survival.png`, `error.png`, `mean_recovery_s.png`, `recovered_fraction.png`, `summary.json`).

### Final results: survival, mean ± std over 5 seeds

| Scenario | Command | Base (before) | M1 | M2 (noise) | M3 (history) |
|---|---|---|---|---|---|
| nominal | walk 0.5 / 1.0 / run 2.0 | 100 / 100 / 99 % | 100 % | 100 % | 100 % |
| low_friction μ 0.25 (unseen) | walk 1.0 | 61 % | 98 ± 2 % | 96 ± 2 % | 98 ± 1 % |
| low_friction | run 2.0 | 7 % | **41 ± 12 %** | 32 ± 6 % | 38 ± 4 % |
| friction_switch 1.0 → 0.3 | all | 96–99 % | ≈ 100 % | ≈ 100 % | ≈ 100 % |
| push 1 m/s sideways | walk 0.5 | 54 % | 77 ± 3 % | 70 ± 5 % | 77 ± 9 % |
| push | walk 1.0 | 67 % | 81 ± 2 % | 80 ± 3 % | 78 ± 5 % |
| push | run 2.0 | 79 % | 93 ± 2 % | 90 ± 3 % | 93 ± 3 % |

Retention (S1–S3 gates at nominal friction): M1 50/50, M3 50/50, M2 48/50 (left0p3 failed for seeds 1 and 3).

### Conclusions

1. **H1 not supported.** A 5-step observation history (M3) gives no measurable gain over the
   same policy without it (M1). Every M1–M3 difference is within one standard deviation over seeds.
   This holds for survival, tracking error and recovery time, in every scenario.
2. **The capacity control matters.** Adding uninformative inputs (M2) slightly *hurts*:
    - lower survival under pushes and on the slippery floor;
    - slower recovery after the friction switch at walk 0.5 (5.0 s against 2.1 s for M1);
    - the only retention failures.

   So a bigger input layer by itself is not a free win. M3 matching M1 means the history carries
   *some* signal that offsets this cost, but not enough to beat M1.
3. **Robust fine-tuning (domain randomisation) is the big effect.** All three models improve
   strongly over the base. On the unseen slippery floor, walk 1.0 rises from 61 % to 98 % and run
   2.0 from 7 % to about 40 %. Under a push at walk 0.5, survival rises from 54 % to 77 %.
4. **Limits of this conclusion:**
    - K = 5 (0.1 s) only;
    - stacked inputs only (no encoder or recurrence);
    - 2 fine-tuning blocks only (98 M steps);
    - `friction_switch` (to μ 0.3, inside the training range) is too easy to separate the models.

   Longer histories, a history encoder (M4) and longer training are the natural next tests.

### Run log (AWS g5.2xlarge, A10G)

| Date (UTC) | Event |
|---|---|
| 2026-12-18 16:34 | Curriculum S1→S3 started (`scripts/aws/run_curriculum.sh`, seed 42, γ 0.97) |
| 2026-12-18 19:27 | S1 passed at block 3 |
| 2026-12-19 04:32 | S2 passed at block 7 (back0p4 and left0p3 were the last to pass) |
| 2026-12-19 11:23 | **S3 passed at block 5**: run2p0 flight 0.4 % (block 1) → 6.8 % (block 4) → 14.1 % (block 5), double support 0.8 %. Base = `runs/curriculum/S3_block05/train/checkpoints/000049152000` |
| 2026-12-19 12:18 | Study started (`scripts/aws/run_study.sh`); sanity check OK (walk0p5 survival 0.90 / 0.90 / 0.90, error 0.139 / 0.134 / 0.135) |
| 2026-12-19 14:20 | Found that random stage pushes leaked into evaluation; fixed in `e0b70cc`. Only the base evaluation was affected; it is redone after the study (old results kept in `runs/study/base/eval_with_random_pushes`) |
| 2026-12-20 09:30 | Two more seeds queued: `scripts/aws/after_study.sh` waits for the 3-seed run, re-evaluates the base, then runs `scripts/aws/run_study_5seeds.sh` |

One block (49 M steps) takes about 42–45 min on the A10G (about 23 k steps/s); evaluating one job
(19 cells) takes about 95 min, so one (model, seed) job takes about 3 h.

### Preliminary results (seeds 0 and 1, survival)

| Scenario | Command | M1 | M2 (noise) | M3 (history) |
|---|---|---|---|---|
| nominal | all three | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| low_friction (μ 0.25) | walk 1.0 | 0.96 / 0.98 | 0.94 / 0.97 | 0.98 / 0.99 |
| low_friction | run 2.0 | 0.28 / 0.56 | 0.33 / 0.29 | 0.35 / 0.40 |
| friction_switch | all three | ≈ 1.00 | ≈ 1.00 | ≈ 1.00 |
| push | walk 0.5 | 0.78 / 0.79 | 0.61 / 0.73 | 0.91 / 0.68 |
| push | walk 1.0 | 0.84 / 0.80 | 0.78 / 0.84 | 0.85 / 0.72 |
| push | run 2.0 | 0.95 / 0.90 | 0.87 / 0.87 | 0.93 / 0.90 |

Early reading, not a conclusion:

- Fine-tuning under T_robust helps all three models a lot.
- Retention holds: every S1–S3 gate passes except M2_s1 left0p3 (survival 0.91).
- The M1–M3 gap is smaller than the seed-to-seed spread so far.
- M2 tends to be the weakest under pushes.
- `friction_switch` (1.0 → 0.3, inside the training range) is too easy to separate the models; say so in the talk.

## Scope: what was not done, and why

| Not done | Reason |
|---|---|
| M4 (learned history encoder) | RQ4 compares encoders with stacking; it only matters once stacking has been shown to help. Brax PPO has no ready-made encoder network, so it would need a custom one. |
| LSTM / Transformer policy | Needs a recurrent PPO pipeline. History stacking is the simplest test of whether memory helps at all. |
| Other history lengths (RQ3) | One length (K = 5, 0.1 s) within the compute budget. The code supports any K (`--history-steps`). |
| Real robot | No hardware. The actor uses only on-board signals, so the policy is deployable in principle. |
| Terrain and stairs | Terrain generator exists (`src/envs/terrain.py`), but it is not connected to this policy. S4's higher steps prepare for stairs. |
