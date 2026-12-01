# Running on Kaggle with Dual NVIDIA Tesla T4 GPUs

This guide explains how to train and evaluate the Unitree G1 adaptive locomotion policy on **Kaggle Notebooks with Dual T4 GPUs (2 × 16GB VRAM)**.

For the approved saved-segment M1 walking baseline and matched M3 study, use
[KAGGLE_SEGMENTS.md](KAGGLE_SEGMENTS.md). The experiments below document the
earlier pilot workflow.

---

## 1. Kaggle Notebook Settings

In your Kaggle notebook, configure the following settings in the right-hand panel:

1. **Accelerator:** Select **`GPU T4 x2`**.
2. **Internet:** Turn **`Internet ON`** (required for downloading dependencies and MuJoCo Playground).
3. **Environment:** Leave as Default / Latest.

---

## 2. One-Click Environment Setup

In the first code cell of your Kaggle Notebook, run:

```bash
!bash setup_kaggle.sh
```

### What this script does:
- Detects both Tesla T4 GPUs via `nvidia-smi`.
- Configures memory management variables to prevent OOM errors:
  ```bash
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
  export TF_FORCE_GPU_ALLOW_GROWTH=true
  export CUDA_VISIBLE_DEVICES=0,1
  ```
- Installs JAX with CUDA 12 support (`jax[cuda12]`).
- Installs `mujoco`, `mujoco-playground`, `brax`, `flax`, `optax`, `orbax-checkpoint`, and dependencies.
- Runs a self-check verifying that JAX sees both GPU devices (`cuda(id=0)` and `cuda(id=1)`).

---

## 3. Verify Dual-GPU Acceleration & Throughput

In the next cell, run the benchmark script:

```bash
!python scripts/benchmark_gpu.py --batch-size 4096 --steps 500
```

This will measure:
- Multi-device discovery (`2 devices: Tesla T4`).
- Environment sharding across GPUs (e.g. 2,048 environments per GPU).
- JIT compilation time.
- Total stepping throughput (steps/second).

---

## 4. Run Training with Diverse Procedural Terrain

You can train any of the 4 experimental models defined in `PLAN-1.md`:
- **`M1`**: Standard PPO baseline (current observation only)
- **`M2`**: Parameter-capacity control MLP
- **`M3`**: Causal History Stacking ($[o_t, h_t]$)
- **`M4`**: Learned History Encoder ($z_t = f_\phi(h_t)$)

### Example: Train M3 (History Stacking) on Dual T4:
```bash
!python scripts/train_kaggle.py \
    --model M3 \
    --terrain-config configs/terrain.yaml \
    --num-envs 4096 \
    --history-len 5 \
    --seed 42 \
    --output-dir results/m3_run
```

---

## 5. Terrain Configuration & Customization

The procedural terrain arena is configured in `configs/terrain.yaml`:
- **Flat Ground:** Baseline reset & nominal walking (row 0 is always flat).
- **Uniform Rough Ground:** Stepped height variations.
- **Harmonic Perlin Ground:** Smooth multi-frequency undulations.
- **Slopes & Ramps:** Inclines, declines, and pyramid slopes.
- **Stationary Stairs:** Low-rise fixed steps for curriculum/stretch testing.

All terrains are completely reproducible: the same seed generates the identical heightfield matrix and MuJoCo `<hfield>` asset.

### Bounded M3 pilot in an existing runtime

From the repository root, run the smoke check and pilot in sequence. Both use the installed Playground G1 joystick task, the configured terrain, seed 42, and five previous observation–action pairs.

```bash
python scripts/train_kaggle.py --model M3 --smoke &&
python scripts/train_kaggle.py --model M3
```

The smoke run performs two optimizer updates in `results/m3_smoke/`. The pilot performs ten in `results/m3_pilot/`. Each uses one environment per visible JAX device by default. Use a fresh `--output-dir` for a repeat. `--num-timesteps` accepts an exact multiple of the rollout batch size, which the CLI reports for an incompatible budget.

Each directory contains the compiled scene inputs, resolved dimensions and PPO settings, initial and trained evaluations on ten matched seeds, training metrics, and the Brax inference checkpoint. A successful fresh-process action check writes `reload.json`. The pilot samples the initial curriculum stage for the run and feeds completed training episodes into a curriculum update at its end.

If the installed Playground package does not contain the Menagerie meshes, put
the G1 STL files from the Menagerie revision declared by Playground in
`results/m3_robot_assets/`. The pilot reads this directory as a fallback for
meshes missing from the installed package. On a memory-constrained GPU, run
the pilot with `XLA_PYTHON_CLIENT_PREALLOCATE=false` for that command.

### Train M1 and compare it with M3

Run [the M1 baseline notebook](kaggle/m1-baseline.ipynb) in the configured
Kaggle session with `experiment = "baseline"` for the 1.6M-step run.
Enable Internet for the initial clone and attach the G1 mesh dataset
for training. The first cell clones the `m3-kaggle` branch into
`/kaggle/working/Bipedal-Locomotion` or reuses the existing branch checkout.
The mesh cell copies missing STL files from
`/kaggle/input/datasets/trung1311/robot-assets/results/m3_robot_assets`.
It also accepts `m3-robot-assets.zip` or another extracted folder.
**Set up the training environment** checks that the trainer imports and JAX
sees both T4s. If no existing environment passes, it installs the training
stack in a temporary environment for the session. Keep Internet enabled for
the first install. For a custom M3 environment, set `m3_python` to its Python executable.
The notebook verifies the final M1 checkpoint and prints its initial and trained
evaluations. To compare later, attach the saved 1.6M-step M3 run and rerun
the optional comparison cell. Set `reference` there if the run directory has
a different name. The two models share the PPO trainer, critic inputs, terrain,
and evaluation seeds. M1 sees the current 67 values. M3 adds five previous
observation–action pairs for a total of 547 values.

From the checkout, the equivalent training command is:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u scripts/train_kaggle.py \
  --model M1 --num-envs 8 --seed 42 --num-timesteps 1600000 \
  --output-dir results/m1_1p6m_env8_lr1e4
```

### Compare the M1 actor observations

Open the same notebook on **GPU T4 x2** and keep the default
`experiment = "upstream"`. Attach the saved `m1_160k_control` folder as a
Kaggle input to reuse it. Keep its folder name, or set `control_reference`
in the first cell. If the control is unavailable, the notebook trains it.
Use the same runtime as the control. Both runs use 160,000 steps, eight
environments, seed 42, and matching PPO settings. The new run uses the
103-input standard Playground G1 actor observation. The notebook reports
tracking, survival, and foot-to-foot contact on matched stand-still and
0.50 m/s forward commands. Download `results/m1_160k_upstream_obs`
from the notebook output.

For the earlier 69-input velocity comparison, set `experiment = "velocity"`.
That variant adds pelvis-frame forward and lateral velocity and saves to
`results/m1_160k_velocity_obs`.

### Diagnose the M1 PPO updates

In the configured training environment, run the 50-update M1 diagnostic.
It uses the same simulator and PPO settings, with one logging interval per
update and separate outputs.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python -u scripts/train_kaggle.py \
  --model M1 --num-envs 8 --seed 42 --diagnose-ppo \
  --output-dir results/m1_ppo_diagnostic
```

`ppo_diagnostic.jsonl` contains one row per optimizer update. Each row includes
the KL between the rollout policy and the policy at loss computation before
SGD, the fraction of sampled action components with magnitude at least 0.95,
and the fraction of transitions with at least one such component. The single
SGD pass uses the same actor weights for both distributions, so this KL measures
the effect of the observation-statistics update. The run also saves the usual
initial and final evaluations and verifies the final checkpoint.

### Gated M1 and M3 walking and recovery study

In the configured dual-T4 training runtime, run `python -m scripts.run_m3_study` from the repository root. It trains M1 first with 64 environments and 1.28M steps. Each policy must complete at least eight of ten 20-second trials with mean planar tracking error at most 0.15 m/s, independently at 0 and 0.5 m/s. Training uses the existing terrain and push settings. Fixed-command validation disables random pushes. The diagnostic run saves validation results at initialization and every quarter of the budget.

For a new Kaggle session, select **GPU T4 x2** and enable Internet. Open `kaggle/m1-baseline.ipynb`, run its checkout cell and **Load the G1 meshes for training** cell, then run **Set up the training environment**. Attach the robot-assets dataset described above before loading the meshes. Stop before the notebook's M1 experiment cells. In a new code cell, use the Python executable selected by setup:

```python
subprocess.run(
    [training_python, "-u", "-m", "scripts.run_m3_study"],
    cwd=repo, env=env, check=True,
)
```

Use a fresh checkout of `m3-kaggle` for this study. If the notebook reuses an older checkout, update it with `git -C /kaggle/working/Bipedal-Locomotion pull --ff-only origin m3-kaggle` before running the study. Save the Kaggle notebook version to retain its `results/m3_walking_study` outputs.

If both duration and tracking improve in both commands but the seed-42 policy misses the threshold, the runner allows one fresh 5.12M-step budget and matches the models at that budget. A failed gate stops the study. Completed runs and paired scores for training seeds 42–44 are in `results/m3_walking_study`. Partial runs are preserved for inspection.

For an existing checkpoint, use `python -m scripts.evaluate_walking RUN NEW_OUTPUT` to save matched trained-policy and zero-action traces. Adding `--final` evaluates the trained policy on 20 separate seeds, including a friction reduction or lateral velocity impulse five seconds into a 0.5 m/s trial. The simulator checks foot-floor friction against active contacts. Recovery time is measured to confirmation of one continuous second within 0.15 m/s. Missing recovery times and incomplete two-second integrations are stored as null.
