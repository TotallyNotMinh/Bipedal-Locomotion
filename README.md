# Comparing humanoid locomotion policies across terrain conditions

Unitree G1 humanoid (29 actuators) in MuJoCo Playground / MJX, trained with Brax PPO
(asymmetric actor–critic, MLP 512-256-128). The project compares policies that differ only in
their actor input, on many terrain conditions:

| Model | Actor input |
|---|---|
| M1 | current observation (blind) |
| M2 | + noise inputs (capacity control) |
| M3 | + observation history (0.5 s on terrain) |
| M_oracle | + 35-point height scan around the robot |

Terrain types (legged_gym-style tiles, 10 difficulty levels, tested beyond the training range):
flat, slope up / down, rough, rough slope, stairs up / down. The result is a performance map
(model × terrain type × difficulty). A first study on flat ground with friction changes and pushes
found no difference between M1, M2 and M3.

- **Project direction and what is presented:** [docs/PLAN.md](docs/PLAN.md) (Vietnamese)
- **Where the project is now:** [docs/PROGRESS.md](docs/PROGRESS.md) (Vietnamese)
- **Flat-ground study (friction / push) and follow-ups A, B:** [docs/TEMPORAL_STUDY.md](docs/TEMPORAL_STUDY.md)
- **Reward and curriculum of the base policy:** [docs/REWARD_AND_CURRICULUM.md](docs/REWARD_AND_CURRICULUM.md)
- **Report:** `report/main.tex` · **Slides:** `docs/presentation/`

## Repository layout

```text
.
├── src/envs/
│   ├── g1_v3.py                  # G1 environment: commands, gait clock, observations, history,
│   │                             # friction / push perturbations, terrain heightfield, oracle scan
│   ├── periodic_v3_reward.py     # The reward (all terms, GaitConfig, gait schedule), pure JAX
│   ├── terrain_v3.py             # Terrain tiles (slopes, rough, stairs) and the level curriculum
│   ├── g1_m1.py                  # Base G1 env, training wrapper (auto reset), evaluate_trial
│   └── humanlike_reward.py       # Reward of the base G1M1 'humanlike' profile
├── scripts/
│   ├── run_v3_curriculum.py      # Base policy: trains blocks, runs gate tests, promotes stages
│   ├── train.py           # One training block or one evaluation (--eval-only)
│   ├── run_temporal_study.py     # M1/M2/M3 study: expand checkpoints, fine-tune, evaluate
│   ├── expand_obs_checkpoint.py  # Add zero-weight inputs to a checkpoint
│   ├── analyze_temporal_study.py # Study tables (mean ± std over seeds) and plots
│   ├── compare_temporal_followups.py # Follow-up experiments A / B side by side
│   ├── fpt/run_followups.sh      # Launcher of A + B on the H100
│   ├── probe_v3_policy.py        # Gait audit of a checkpoint
│   ├── render_v3_videos.py, render_compare_video.py, teleop_v3.py, make_presentation_assets.py
│   └── benchmark_gpu.py, setup_m1_assets.py
├── configs/stages/               # Stage configs: S1–S4 curriculum, T_robust fine-tune
├── docs/                         # Plan, progress, study, reward docs, results, slides, terrain preview
├── report/                       # LaTeX report
├── tests/                        # pytest suite
├── requirements-m1.in / .txt     # Pinned dependencies (Python 3.12)
└── setup_env.sh            # Creates the pinned environment and fetches the G1 assets
```

`runs/` (checkpoints, logs, videos) is not in the repository.

## Setup

Python 3.12 and an NVIDIA GPU (CUDA 12):

```bash
M1_VENV=$HOME/.venvs/g1 bash setup_env.sh
export PYTHON=$HOME/.venvs/g1/bin/python MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
       JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax \
       XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
```

## Main commands

```bash
# 1. Base policy: curriculum until S3 (run 2 m/s) passes
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/curriculum --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8 --stop-after S3

# 2. Friction / push study (3 models x 5 seeds), then tables and plots
$PYTHON -u scripts/run_temporal_study.py --run-dir runs/study --seeds 5 \
  --base-checkpoint runs/curriculum/S3_block05/train/checkpoints/000049152000
$PYTHON scripts/analyze_temporal_study.py --run-dir runs/study

# 3. Follow-up experiments A (0.5 s history) and B (8 blocks)
bash scripts/fpt/run_followups.sh

# One evaluation of a checkpoint (100 episodes x 20 s)
$PYTHON scripts/train.py --eval-only --require-gpu --restore <checkpoint> \
  --v3-stage configs/stages/periodic_v3_T_robust.json --eval-command 1.0 0 0 \
  --eval-scenario push --output-dir /tmp/eval_push
```

A training block is 49,152,000 environment steps. Every long-running script keeps its progress in
`<run-dir>/state.json`; create `<run-dir>/STOP` to pause it, and run the same command again to resume.

## Policy inputs and outputs

- **Actor (106):** pelvis velocity, gyro, gravity direction, command, 29 joint angles and
  velocities, last action, gait-clock phase, 3 single-leg inputs. Optional extras appended after
  index 106: K history frames (93 values each) and, for the terrain oracle, a 35-point height scan.
- **Critic (224):** actor input plus privileged state (contacts, foot forces, torques, …). On
  terrain it also gets the height scan.
- **Output (29):** joint position targets.

## Tests

```bash
$PYTHON -m pytest -q tests/
```
