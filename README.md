# Human-like Locomotion for the Unitree G1 — Gait-Clock Curriculum (periodic_v3)

Train a single MLP policy for the **Unitree G1 humanoid (29 actuators)** that stands, walks in all
directions, turns, runs with a real flight phase, and stands and hops on **one leg** — with
human-like timing and posture, without motion capture.

> **Simulation:** MuJoCo Playground / MJX (JAX) · **RL:** Brax PPO, asymmetric actor–critic
> · **Policy:** MLP 512-256-128 · **Hardware used:** one RTX 5060 Ti 16 GB

The robot's gait comes from a **per-foot gait clock** (periodic reward composition): each command
mode (stand / walk / run / single-leg stand / single-leg hop) sets when each foot should be on the
ground and how high it should swing. A gate-driven curriculum (S1 → S4) trains the skills in order,
and every stage must keep passing all earlier stages' tests.

---

## Current status

| Stage | Skill | Status | Highlights |
|---|---|---|---|
| **S1** | Stand, walk forward | ✅ passed | — |
| **S2** | Walk forward / backward / sideways, turn | ✅ passed | 1 s-averaged velocity error 0.03–0.07 m/s |
| **S3** | Run 1.4–2.5 m/s | ✅ passed | 2.0 m/s run with ~28 % flight, ~0.6 % double support |
| **S4** (final) | Single-leg stand and hop (each foot), higher steps for stairs | 🟡 10 / 12 tests | Right foot: stands still, hops **18 cm**. Left foot: hops 10 cm, stands with 2.8 % touch-downs (limit 2 %) |

All S1–S3 tests still pass at S4 (retention), with walking steps ~12 cm and running steps ~16 cm.
Backward walking reaches ~1.0 m/s (trained to 0.6 m/s).

**Retrain for the temporal study (Dec 2026, AWS A10G):** S1 passed at block 3, S2 at block 7,
S3 at block 5 (2.0 m/s run with 14 % flight, 0.8 % double support). The old checkpoints were not
available, so this S3 checkpoint is the base of the study.

Details of every reward term, each stage's settings, and every fix made along the way:
**[docs/REWARD_AND_CURRICULUM.md](docs/REWARD_AND_CURRICULUM.md)**.

---

## Temporal-context study (M1 / M2 / M3)

Does a short observation history help when the robot cannot see what changed, such as the floor
getting slippery or a push? Three models fine-tune from the same S3 checkpoint, with 5 seeds each:

- **M1**: the current input.
- **M2**: the input plus noise of the same size as M3's history. This is the capacity control: same network size, but the extra inputs carry no information.
- **M3**: the input plus a 5-step history.

They train under random pushes and friction changes, and are evaluated at low friction (lower
than in training), under a friction switch, and with a sideways push. Design, commands and the
scope of what was not done: **[docs/TEMPORAL_STUDY.md](docs/TEMPORAL_STUDY.md)**.

**Status (2026-12-20):** running on AWS. Seeds 0–1 are done. Seeds 3–4 are queued, and the
full results are expected on 2026-12-21. Preliminary numbers and the run log are in
TEMPORAL_STUDY.md. Server launch scripts: `scripts/aws/`; Telegram progress bot:
`scripts/notify_telegram.py`.

Presentation tools:

- `scripts/make_presentation_assets.py`: curriculum plots.
- `scripts/render_compare_video.py`: side-by-side videos.
- `scripts/teleop_v3.py`: drive the robot with the keyboard.

---

## Repository layout

```text
.
├── src/envs/
│   ├── g1_v3.py                 # G1 environment for periodic_v3: commands, modes, gait clock, observations
│   ├── periodic_v3_reward.py    # The reward (all terms, GaitConfig, gait schedule) — pure JAX
│   ├── g1_m1.py                 # Base G1 env (M1 baseline), evaluation rollout (evaluate_trial)
│   └── …                        # Terrain / humanlike-v2 / campaign code from earlier work
├── scripts/
│   ├── run_v3_curriculum.py     # Curriculum supervisor: trains blocks, runs gate tests, promotes stages
│   ├── train_kaggle.py          # Single training block or a single evaluation (--eval-only)
│   ├── probe_v3_policy.py       # Gait audit of a checkpoint (cadence, flight, double support, …)
│   ├── render_v3_videos.py      # MP4 videos of every block / stage
│   ├── expand_obs_checkpoint.py # Add zero-weight inputs to a checkpoint (S4 lift inputs, study history)
│   ├── run_temporal_study.py    # M1/M2/M3 study: expand, fine-tune, evaluate scenario matrix
│   ├── analyze_temporal_study.py# Study tables (mean ± std over seeds) and plots
│   ├── make_presentation_assets.py # Curriculum plots: learning curve, gates per block, S4 metrics
│   ├── render_compare_video.py  # Side-by-side videos of checkpoints in the same scenario
│   ├── teleop_v3.py             # Keyboard-driven live demo in the MuJoCo viewer
│   ├── auto_probe_blocks.sh     # Probe each new S4 block automatically
│   └── …                        # Terrain viewer, campaign runner, older tools
├── configs/
│   ├── stages/periodic_v3_S1…S4.json   # Per-stage command mix, sampling and reward overrides
│   └── terrain.yaml                    # Procedural terrain (earlier terrain work)
├── tests/                       # pytest suite (reward, env, trainer, terrain, campaign)
├── docs/                        # Design notes, training plans (Vietnamese), Kaggle guide, reward doc
├── notebooks/                   # Kaggle notebooks for the M1 baseline
├── assets/                      # Terrain depth-map figure
├── requirements-m1.in / .txt    # Pinned dependencies (Python 3.12)
└── setup_m1_kaggle.sh           # Creates the pinned environment and fetches the G1 assets
```

Not in the repository (see `.gitignore`): `runs/` (checkpoints, logs, videos — ~2 GB),
`results/`, `backups/`.

---

## Setup

Python **3.12** and an NVIDIA GPU (CUDA 12) are required.

```bash
# Creates a venv (default /tmp/m1-venv, override with M1_VENV), installs the pinned
# requirements and fetches the pinned MuJoCo Menagerie G1 assets.
M1_VENV=$HOME/.venvs/g1 bash setup_m1_kaggle.sh
export PYTHON=$HOME/.venvs/g1/bin/python
```

Recommended environment variables for every command below:

```bash
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
       JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax \
       XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
```

---

## Training

### Run the curriculum

```bash
$PYTHON -u scripts/run_v3_curriculum.py \
  --run-dir runs/my_run --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8
```

- Each **block** is 49,152,000 environment steps (8192 envs, ~40 min on an RTX 5060 Ti),
  warm-started from the previous block, followed by the gate tests (~35 min).
- Progress is saved in `<run-dir>/state.json`; `<run-dir>/curriculum.log` has one line per test.
- **Pause:** create `<run-dir>/STOP` — the supervisor halts after the current block's tests.
  **Resume:** delete `STOP` and run the same command again; it continues from `state.json`.
- A stage stops "without passing" after `--patience` blocks without improvement or at
  `--max-blocks`; resume by clearing `stopped` in `state.json`.

### Evaluate, audit, render

```bash
# One gate-style evaluation (100 trials × 20 s) of a checkpoint
$PYTHON scripts/train_kaggle.py --eval-only --require-gpu \
  --restore <checkpoint_dir> --v3-stage configs/stages/periodic_v3_S4.json \
  --eval-command 0 0 0 --eval-mode hop_left --output-dir /tmp/eval_hop_left

# Gait audit (cadence, flight, double support, clearance, …); --dump saves per-step arrays
$PYTHON scripts/probe_v3_policy.py --checkpoint <checkpoint_dir> \
  --stage configs/stages/periodic_v3_S4.json --cases hop_l hop_r run2p0 --out /tmp/probe

# Videos of every finished block, one file per block and per stage
$PYTHON scripts/render_v3_videos.py --run-dir runs/my_run --out-dir runs/my_run/videos
```

`--eval-mode` options: `stand`, `walk`, `run`, `hop`, `stand_left`, `stand_right`, `hop_left`,
`hop_right` (single-leg names give the **support** foot).

---

## How a stage passes (gate tests)

Each test runs 100 episodes of 20 s with a fixed command. A stage passes when **all** of its
tests and all earlier stages' tests pass:

- **Survival** ≥ 90 % of episodes.
- **Velocity error** of the **1 s-averaged** velocity ≤ max(0.08, 0.2 × |command|) m/s
  (averaging over one gait cycle ignores normal sway within a stride).
- **Gait requirements** for specific tests:

| Test | Requirement |
|---|---|
| Run 2.0 m/s | flight ≥ 10 %, double support ≤ 5 % |
| Stand on left / right foot | raised foot touching ≤ 2 % |
| Hop on left / right foot | flight ≥ 25 %, raised foot touching ≤ 5 %, hop height ≥ 10 cm |

| Stage | Tests added |
|---|---|
| S1 | stand, walk 0.2, walk 0.5 m/s |
| S2 | walk 1.0, backward 0.4, sideways 0.3 m/s, walk 0.3 + turn 0.5 rad/s |
| S3 | run 2.0 m/s |
| S4 | stand left, stand right, hop left, hop right |

---

## Policy inputs and outputs

- **Actor input (106):** pelvis velocity, gyro, gravity direction, command (vx, vy, yaw rate),
  29 joint angles, 29 joint velocities, last action, gait-clock phase (cos/sin of each foot),
  and **3 single-leg inputs** (lift left, lift right, single-leg hop) added in S4.
- **Critic input (224):** actor input plus privileged state (contacts, foot forces, torques, …).
- **Output (29):** joint position targets for all actuators.

The S4 inputs were added to an existing checkpoint with `scripts/expand_obs_checkpoint.py`
(zero weights for the new inputs, so behaviour is unchanged at the start).

---

## Tests

```bash
$PYTHON -m pytest -q tests/test_periodic_v3_reward.py tests/test_g1_v3_env.py tests/test_m1_trainer.py \
  tests/test_temporal_study.py
```

The reward tests check each design decision (for example: a run beats a fast walk, a real hop
beats standing still, a skip off the raised foot earns no flight bonus).

