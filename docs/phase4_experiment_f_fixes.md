# Phase 4.5 — Experiment F: Why M4 never walked, and what was fixed

**Date:** 2026-11-25
**Scope:** `src/envs/m4_mjx_env.py`, `src/training/m4_mjx_ppo.py`, `scripts/train_m4_gpu.py`,
`scripts/render_experiment_e.py`, new `configs/experiment_f_walk.yaml` / `experiment_f_noref.yaml`,
new `notebooks/experiment_f_kaggle.ipynb` (built by `scripts/build_experiment_f_notebook.py`).

Experiments D/E did not fail for lack of training budget. The MJX pipeline contained bugs that made
learning a gait essentially impossible. Each item below was reproduced/verified before fixing.

## 1. Critical: PPO sampled with a different std than it scored (`m4_mjx_ppo.py`)

`M4ActorCritic` returns `(mean, std, value)` where `std = exp(log_std)` is **already exponentiated**.
The MJX trainer named it `log_std` and did:

```python
std = jnp.exp(log_std)                      # = exp(0.35) = 1.42  (never below exp(0) = 1.0)
action = mean + std * noise
log_prob = gaussian_log_prob(action, mean, log_std)   # scored with std = 0.35
```

* Exploration noise was `>= 1.0 * action_scale = 0.25 rad` on all 23 joints at 50 Hz and could never shrink.
* Log-probs assumed sigma = 0.35 for samples drawn with sigma = 1.42, so PPO ratios were meaningless. This is
  visible in every old `metrics.jsonl`: `clip_fraction` 0.7–1.0 and `approx_kl` 0.1–1.5 (healthy: ~0.1–0.2 and ~0.01).
* With this much noise, "stand stiffly" (kp = 500) was the only behaviour that survived, which is exactly the
  standing local optimum seen in Experiments D/E.

**Fix:** sample and score with the same `std`. Regression test: `tests/test_m4_mjx_ppo.py::test_sampling_std_matches_log_prob_std`.

## 2. Kinematic reference walked backwards and lifted the wrong leg (`m4_mjx_env.py`)

Verified on the G1 model: `hip_pitch < 0` moves the foot **forward** (−0.3 rad → foot x +0.17 m).
The old reference flexed the knee while the hip travelled from −A (front) to +A (back), i.e. the foot was
lifted while moving backward and dragged on the ground while moving forward (a backward gait). It also lifted
the **left** leg for φ ∈ [0, 0.5) while the reward and the anti-idle termination required the **right** foot
to be in the air → reward and reference fought each other and anti-idle terminated episodes.

**Fix:** right leg swings for φ ∈ [0, 0.5): `hip_r = A cos(2πφ)`, `knee_r = K max(0, sin 2πφ)`; left leg is half a
cycle later. Amplitudes in Experiment F: A = 0.15 rad (≈0.45 m/s nominal stride), K = 0.5 rad (≈6–7 cm swing clearance).
Test: `test_kinematic_reference_swing_leg_moves_forward`.

## 3. Reward used wrong physical quantities (`m4_mjx_env.py`)

* **Foot velocities:** `data.cvel[body, 3:6]` is a COM-based spatial velocity, not the velocity of the foot point.
  Example: hip swinging at −3 rad/s → true foot velocity 1.99 m/s, `cvel[3:6]` = −0.02 m/s. The swing-forward and
  stance-slip terms were therefore essentially noise. **Fix:** finite difference of the foot position over the control step,
  expressed in the pelvis frame.
* **Angular velocity:** for a free joint, `qvel[3:6]` is already in the local body frame; the code rotated it again
  (`R^T @ qvel[3:6]`), which mixes roll/pitch/yaw rates as soon as the robot yaws. **Fix:** use `qvel[3:6]` directly.
* **Pitch target sign:** `(R[2,0] - 0.05)^2` rewarded a slight *backward* lean (R[2,0] = −sin(pitch)).
  **Fix:** configurable `pitch_lean_target` (Experiment F: 0.05 rad forward). Legacy default preserved.
* Reward/eval no longer read velocities from the observation vector (raw values are in `state.info["vx"|"vy"|"wz"]`).

## 4. Training-pipeline issues

| Issue | Effect | Fix (Experiment F) |
|---|---|---|
| No observation scaling (joint velocities ±20 rad/s into tanh MLPs) | saturated units | `obs_scaling: true` (ang vel ×0.25, lin vel & cmd ×2, qdot ×0.05) |
| Actor & critic share the encoder; value clipping ±0.2 on returns of ~100 | critic barely moves; critic gradients dominate the shared trunk and global grad-norm clipping | `share_feature_extractor: false`, `clip_value_loss: false`, `reward_scale: 0.02` |
| No episode time limit | surviving envs never reset | `max_episode_steps: 1000` with value bootstrap on truncation |
| Rollout = Python loop with un-jitted model calls; PPO update = 16 host round-trips | slow on GPU (wastes quota) | rollout and update compiled with `lax.scan` |
| Fixed LR, KL not monitored | — | KL-adaptive LR (`desired_kl: 0.01`), unbiased KL estimator |
| `train_m4_gpu.py` silently ignored YAML keys (`alive_bonus`, `torso_pitch_*`, …) | config ≠ what ran | every key that matches a config field is applied; unknown keys are printed |
| Eval command fixed at 0.25 m/s while training used 0.30–0.45 m/s | off-distribution eval | eval at the middle of the training range |
| "Best" checkpoint = longest survival | a robot standing still for 10 s was "best" | best = forward distance (fall-penalised) |
| Render script rebuilt env config from defaults | could differ from training env | checkpoints now store `env_config`; render uses it |
| Anti-idle termination | every imperfect step was a terminal failure | disabled in Experiment F (phase rewards already penalise idling) |

## 5. Verification done before using GPU quota

* `tests/test_m4_experiment_e.py` (7 tests) and `tests/test_m4_mjx_ppo.py` (3 tests) pass.
* CPU smoke training with the Experiment F config: KL settles at ≈0.009 and clip fraction ≈0.14 after the LR adapts
  (old pipeline: KL 0.1–1.5, clip fraction 0.7–1.0).
* The self-contained notebook payload was extracted and trained/rendered in a clean directory.

## 6. Running on Kaggle (quota-safe)

Upload `notebooks/experiment_f_kaggle.ipynb` (File → Import Notebook), Accelerator **GPU T4 x2**, Internet **ON**,
edit `TRAIN_MINUTES` in the first code cell, then *Save Version → Save & Run All*.

* The notebook aborts before training if JAX cannot see the GPU.
* GPU 0 trains `experiment_f_walk`, GPU 1 trains the `experiment_f_noref` ablation in parallel (same quota).
* Training stops gracefully at `TRAIN_MINUTES`; total GPU time ≈ `TRAIN_MINUTES` + ~12 min (install, compile, render).
* Download `experiment_f_results.zip` from the notebook output (metrics, curves, best/final checkpoints, videos).

What to look for in the log: `R/step` and `EpLen` rising, `vx` approaching the command (0.30–0.45 m/s),
`KL` ≈ 0.005–0.02, and in eval lines `Dist` approaching the target (≈3.75 m in 10 s) with `Falls: 0/8`.

## 7. Result — Kaggle run (2026-11-25, GPU T4 x2, 75 min per run, ~12.3M transitions each, ~3,190 FPS)

Kaggle note: the current Kaggle image ships Python 3.13 + JAX 0.11.1 with a CUDA-13 plugin. Installing
`jax[cuda12]` on top makes two plugins fight ("Failed to serialize StableHLO to plugin version 1.19.0").
The notebook therefore keeps Kaggle's JAX and only installs mujoco/mujoco-mjx 4.0.1, flax 0.12.12, optax 0.2.9,
and its GPU check now compiles + runs a kernel (device listing alone is not enough).

| Run | Best eval (8 ep, cmd 0.375 m/s, 10 s) | Falls | Mean vel | Gait in video |
|---|---|---|---|---|
| `experiment_f_walk` (M4 + forward reference) | **4.21 m** (target 3.75 m), lateral drift 0.05–1.23 m | **0/8** | 0.43 m/s | Alternating steps, swing-foot clearance 6–9 cm |
| `experiment_f_noref` (ablation) | 2.25 m | 0/8 | 0.29 m/s | Shuffling: feet lift only ~3–5 mm (not walking) |

* Walking emerged at ~6M transitions (iter ~180) and was reliable from ~10M (iter 300). PPO stayed healthy
  throughout (KL 0.013–0.016, clip fraction 0.18–0.24, policy std 0.50 → 0.40).
* Reward per step is almost identical for both runs although only the reference run steps — the reward alone does
  not separate stepping from shuffling; a contact-schedule / feet-air-time term is needed before dropping the reference.
* Eval distance still fluctuates between checkpoints (3.0–4.2 m) and heading drifts; training had not converged.
* Artifacts: `results/kaggle_experiment_f/` (videos, curves, logs, metrics, best/latest/final checkpoints).

## 8. Experiment G — upper-body and gait-style rewards (`configs/experiment_g_style.yaml`)

Motivation from the Experiment F video/metrics: heading drift (up to 1.2 m sideways in 10 s), unconstrained arms/waist,
occasional flight phases, and a reward that could not tell stepping from shuffling. All new terms live in
`M4G1MJXEnv._style_terms`; every weight defaults to 0, so earlier configs are unchanged (regression-tested).

| Group | Term (config key) | Form | G weight |
|---|---|---|---|
| Upper body | arm swing in reference (`kinematic_arm_amplitude`) | shoulder pitch ±A, anti-phase with the same-side leg | 0.25 rad |
| | waist + arm pose (`upper_body_pose_weight`) | `w·u·exp(-Σ w_i (q_i - q_ref,i)² / 0.25)`, waist ×2 | 0.30 |
| | pelvis + torso upright (`orientation_weight`) | `-w (|g_xy|²_pelvis + |g_xy|²_torso)` | 1.0 |
| Gait | heading hold (`heading_weight`) | `w·u·exp(-yaw² / 0.05)` | 0.20 |
| | contact schedule (`contact_schedule_weight`) | stance foot down, swing foot up in mid-swing | 0.30 |
| | swing-foot trajectory (`swing_height_weight`) | `exp(-(z - z_des(φ))² / 0.02²)`, apex 8 cm | 0.30 |
| | flat stance feet (`foot_flat_weight`) | `-w Σ_contact |g_xy|²_foot` | 1.0 |
| | lateral foot spacing (`feet_distance_weight`) | penalty outside [0.18, 0.32] m | 2.0 |
| | leg posture (`leg_pose_weight`) | `-w Σ (hip roll, hip yaw, ankle roll error)²` | 0.5 |
| | bobbing (`vertical_vel_weight`) | `-w v_z²` | 0.5 |
| | smoothness (`joint_vel_weight`, `torque_weight`) | `-w Σ q̇²`, `-w Σ τ²` | 1e-4, 1e-6 |

`swing_clearance_weight` is halved (0.30 → 0.15) because the swing trajectory term now shapes the foot path.
Logged per iteration: `style`, `r_upper_pose`, `r_heading`, `r_contact_sched`, `r_swing_height`, `|yaw|`,
`upper_body_err`; eval adds mean |lateral drift| and |final yaw|.

Notebook: `scripts/build_experiment_g_notebook.py [--warm-start-ckpt results/kaggle_experiment_f/.../checkpoint_best.pkl]`.
GPU 0 fine-tunes from Experiment F (if the checkpoint is embedded or attached as Kaggle input), GPU 1 trains from scratch.

## 9. Result — Experiment G on Kaggle (2026-11-26, GPU T4 x2, 75 min per run, ~12.6M transitions each)

The imported notebook was the build WITHOUT the embedded Experiment F checkpoint, so both GPUs trained
from scratch (`experiment_g_style_s42`, `experiment_g_style_s1`) — a 2-seed from-scratch test of the new rewards.
Artifacts: `results/kaggle_experiment_g/`.

| Metric (best checkpoint, 8 eval episodes, cmd 0.375 m/s, 10 s) | F walk | G s42 | G s1 |
|---|---|---|---|
| Falls | 0/8 | 0/8 | 0/8 |
| Forward distance (target 3.75 m) | 4.21 m | 3.94 m | 4.03 m |
| Mean velocity | 0.43 m/s | 0.41 m/s | 0.42 m/s |
| Swing / stance per foot (render ep. 1, 10 s) | 5.9+5.0 s swing (sum > 10 s → flight phases) | 4.1 / 5.9 s (~40/60 %, no flight) | 4.1 / 5.9 s |
| Mean roll / pitch | 3.1° / 2.3° | 1.6° / 1.7° | 2.7° / 2.0° |
| Upper-body tracking error (Σ w·err², training) | — | 0.13 → 0.090 | 0.13 → 0.085 |
| Contact-schedule match (training) | — | 98 % | 98 % |
| Mean abs final yaw / lateral drift | not measured / 0.05–1.23 m | 26° / 0.75 m | 11° / 0.58 m |

* Gait quality improved: a human-like ~40/60 swing/stance split with double support and no flight phase,
  swing apex 6–9 cm instead of F's 10–12 cm stomping, steadier pelvis, waist/arms tracking the arm-swing reference.
* Walking from scratch is as fast and robust as F (both seeds), so the new terms do not hurt learning.
* **Heading hold did not work** (training |yaw| ≈ 1.1 rad over 20 s episodes; later s1 checkpoints turn 60–90°).
  Root cause: the policy cannot observe its heading — the 60-D observation has angular velocity but no yaw, and
  `exp(-yaw²/0.05)` gives no gradient beyond ~15°. Fix for the next run: a heading command
  (`wz_cmd = clip(k·wrap(ψ_target − ψ))` written into the existing command slot of the observation, legged_gym style),
  which keeps the 60-D observation contract for M1–M4.

## 10. Zero-shot terrain test of the flat-trained policies (CPU MuJoCo, `scripts/eval_terrain_cpu.py`)

The flat-trained, blind (proprioceptive-only) policies were run on the project's TerrainGenerator heightfields with
the exact training robot model / control loop / observation builder; only the ground is replaced by an hfield.
Parity on flat ground: G s1 4.04 m vs 4.03 m in the MJX training eval (10 s). 3 episodes × 20 s per cell,
cmd 0.375 m/s, spawn x = 8 m (12.5 m for steep_slopes_obstacles so the obstacles at x > 14 m are reached).
Results: `results/terrain_eval_zero_shot/` (json per policy, `summary_table.md`, video `g_s1_terrains_d05.mp4`).

| Terrain | d | G seed 1 | G seed 42 | F |
|---|---|---|---|---|
| flat | – | 3/3, 20 s, +7.4 m | 3/3, 20 s, +7.2 m | 3/3, 20 s, +6.4 m |
| gentle_slopes | 0.0 / 0.5 / 1.0 | 3/3 · 0/3 · 0/3 | 2/3 · **3/3 (+3.0 m, +0.33 m climb)** · 0/3 | 2/3 · 0/3 · 0/3 |
| rolling_hills | 0.0 / 0.5 / 1.0 | 3/3 · 0/3 · 0/3 | 3/3 · 0/3 · 0/3 | 3/3 · 1/3 · 0/3 |
| rough_terrain | 0.0 / 0.5 / 1.0 | 1/3 · 0/3 · 0/3 | 1/3 · 0/3 · 0/3 | 1/3 · 0/3 · 0/3 |
| steep_slopes_obstacles | 0.0 / 0.5 / 1.0 | 0/3 · 0/3 · 0/3 | 0/3 · 0/3 · 0/3 | 0/3 · 0/3 · 0/3 |

(cells: episodes surviving 20 s.) Observations:
* As expected for flat-only training, the policies only transfer to near-flat terrain (flat, rolling_hills d=0,
  gentle_slopes d≤0.5 for one seed). Medium/hard hills, rough ground and steep slopes cause falls within 1–3 s.
* On slopes the robots **turn around (yaw 130–170°) and walk downhill** — heading drift plus the gravity torque.
  The Experiment H heading command addresses the drift.
* `rough_terrain` as generated is per-cell (8 cm) random steps of ±2–10 cm — much harsher than typical "rough
  ground" benchmarks; consider smoothing or larger blocks.
* Bug in the existing terrain helpers: MuJoCo hfields have rows along **y** and columns along **x**, but
  `scripts/view_terrain_mujoco.py` / `src/envs/terrain_utils.py` write `heights[ix, iy]` with `nrow = nx`, so slopes
  ascend along +y there. `eval_terrain_cpu.py` writes the transposed array.
* MJX supports this hfield + the G1 foot/body contact pairs (`mjx.put_model` + `mjx.step` verified), so terrain
  training with the README's curriculum is feasible on GPU — the next step for real terrain robustness (and the
  setting where M4's history encoder should matter).

## 11. Experiment I — one policy per README terrain + anti-limp gait training

### 11.1 The five README terrains (`configs/terrain.yaml`, README §2)

| Level | Category | Shape | Hardest setting (d = 1) | Experiment I config |
|---|---|---|---|---|
| 0 | `flat` | constant 0 m | — | `experiment_i_flat_gait.yaml` (gait refinement) |
| 1 | `gentle_slopes` | linear gradient | 10.2° (0.18 gradient) | `experiment_i_gentle_slopes.yaml` |
| 2 | `rolling_hills` | multi-octave waves / Gaussian hills | amplitude 0.40 m | `experiment_i_rolling_hills.yaml` |
| 3 | `rough_terrain` | stepped random noise | ±0.10 m | `experiment_i_rough_terrain.yaml` |
| 4 | `steep_slopes_obstacles` | ramps + stairs + platforms | 19.3°, platforms 0.25 m | `experiment_i_steep_slopes_obstacles.yaml` |

### 11.2 Why the flat policy limps (`scripts/analyze_gait_symmetry.py`)

Measured on the Experiment G seed-1 policy (12 s, 0.375 m/s command): left step **0.120 m** vs right step
**0.216 m** → step asymmetry **56 %** (Experiment F: 112 %). The policy also keeps a constant hip-yaw bias,
which is the cause of the slow turning/drift seen in the videos. Nothing in the reward penalised a policy that
does a long step with one leg and a short shuffle with the other, as long as the pelvis moved forward.

### 11.3 What Experiment I adds

* **Mirror-symmetry loss** (`src/training/symmetry.py`, Yu et al. 2018; coefficient ramped 0 → 0.5 over the first 40 updates): the actor is also evaluated on the
  left↔right mirrored observation, and `‖π(s) − M_a(π(M_s(s)))‖²` is added to the PPO loss
  (`symmetry_coef: 0.5`). Joint permutation swaps left/right legs and arms; roll and yaw joints change sign;
  the gait clock is shifted by half a period (`sin, cos → −sin, −cos`). Tested to be an involution and to
  match the physically mirrored MuJoCo state (`tests/test_symmetry.py`).
* **Heading command** (Experiment H, legged_gym style): the yaw-rate command is computed from the heading error,
  so a constant yaw bias is corrected instead of accumulating.
* **Terrain training on MJX** (`terrain_category != "flat"`): 10 difficulty tiles of the chosen category
  (d = 0 … 1, 14 m × 6 m each) are cut from `TerrainGenerator`, placed side by side in one hfield, and each env
  spawns at the start of its own tile. All height-based terms (fall detection, base height, foot contact,
  swing height, anti-idle) are measured relative to the ground under the robot (`_ground_height`).
* **Curriculum** (legged_gym style): an env that walks > 4 m in its episode moves one tile up; one that falls before
  1.5 m moves one tile down (levels clamped to 0–9). Initial levels 0–2. Evaluation at levels 2 / 5 / 9.
* Every run fine-tunes from Experiment G seed 1 (the notebook refuses to train without it).

### 11.4 Running it

```
python scripts/build_experiment_i_notebook.py --warm-start-ckpt \
    results/kaggle_experiment_g/results/experiments/experiment_g_style_s1/checkpoints/checkpoint_best.pkl
# -> notebooks/experiment_i_kaggle.ipynb  (Kaggle: GPU T4 x2, Internet ON, Save & Run All)
```

The 5 runs are queued on the two T4s, longest first (steep 70 min, rough/gentle/hills 50 min, flat 40 min →
≈ 2 h 20 min of training wall clock, ≈ 2.7 h of Kaggle GPU quota including setup and evaluation). Post-processing: flat video +
gait-symmetry comparison G vs I, and a CPU-MuJoCo evaluation + video of every terrain policy on its own
terrain at d = 0 / 0.5 / 1 (`scripts/eval_terrain_cpu.py --categories <cat>`).

## 12. Result — Experiment I on Kaggle (2026-11-28, GPU T4 x2, run 374953318, ≈ 2.7 GPU-h)

Artifacts: `results/kaggle_experiment_i/` (logs, curves, best/final checkpoints, videos, eval JSONs).

**Flat gait (40 min, 6.8M transitions).** Best checkpoint: 4.50 m in 10 s, 0/8 falls, drift 0.68 m, |yaw| 8°
(render: 3/3 episodes, 4.50 m). The symmetry loss fell from 1.49 to 0.019, i.e. the policy is now almost exactly
mirror-symmetric; mean hip-roll/yaw and ankle-roll offsets became mirror images (hip yaw +0.020 / −0.020 rad vs
G's +0.011 / −0.047) and mean pelvis roll went from −1.14° to −0.01°.

| Checkpoint (12 s, cmd 0.375 m/s) | step L | step R | asymmetry | distance |
|---|---|---|---|---|
| G seed 1 (before) | 0.120 m | 0.216 m | 56 % | 4.27 m |
| I flat best | 0.223 m | 0.152 m | 38 % | 4.86 m |
| I flat final | 0.211 m | 0.159 m | 28 % | 4.79 m |

The limp is halved but not gone (gate was < 15 %). With a symmetric policy the remaining difference is most likely a
non-symmetric limit cycle (the episode always starts with the right leg swinging) rather than a policy bias.

**Terrain runs (50–70 min each, 5.9–8.4M transitions, ≈ 1,950 FPS).** The curriculum did not progress: the mean level
collapsed from ~1 to ~0 within 1–2M steps for gentle_slopes, rough_terrain and steep_slopes_obstacles (rolling_hills
settled at ~0.55). On the slope categories the policies drifted into the standing local optimum (rollout vx fell
to 0.07–0.16 m/s while episode length rose), so the forward distance in training evals stayed ≤ 0.7 m.

CPU-MuJoCo evaluation on each policy's own terrain (episodes surviving 20 s out of 3, d = 0 / 0.5 / 1), vs the
zero-shot G seed 1 policy from §10:

| Terrain | G s1 zero-shot | Experiment I | Note |
|---|---|---|---|
| gentle_slopes | 3 · 0 · 0 | 3 · 0 · 0 | best ckpt = iter 20; d = 0 walks only 3.25 m in 20 s |
| rolling_hills | 3 · 0 · 0 | 3 · 1 · 0 | d = 0: 7.0 m |
| rough_terrain | 1 · 0 · 0 | 3 · 0 · 0 | d = 0: 4.0 m |
| steep_slopes_obstacles | 0 · 0 · 0 | 0 · 3 · 0 | d = 0.5 survives but only 1.4 m in 20 s (+0.34 m climb) |

Next: make standing unattractive on terrain (demote when the robot walks < 50 % of the commanded distance, not
only on falls; gate the alive/posture terms by velocity tracking), start every env at level 0, warm-start from the
I-flat final checkpoint, add a height-scan observation for rough/steep terrain, and budget far more steps per
terrain (legged_gym-style rough-terrain policies use ~10² × more samples than the 6–8M used here).

## 13. Experiment J — one policy for README terrains 1–4 (`configs/experiment_j_all_terrains*.yaml`)

Starting point: `m4/policies/i_flat_gait_final.pkl` (Experiment I flat gait, most symmetric walker). Applies the
§12 next steps; everything else (reward weights, PPO, M4 MLP history encoder K = 5) is unchanged from I.

| Change | Where | Why (§12) |
|---|---|---|
| ONE grid of 4 categories × 10 levels (40 rows × 4 m, 14 m long); env *i* keeps category *i* mod 4 and the curriculum moves only inside its own block | `M4MJXConfig.terrain_categories`, `_rollout_impl` | one policy for all four terrains, equal sample share per terrain |
| all envs start at d = 0 (`terrain_init_level_max: 0`), promote at > 5 m in a 20 s episode | config | I started at levels 0–2 and fell back immediately |
| demote also when an episode (fall **or time-out**) covered < 50 % of `vx_cmd · t` (`terrain_demote_progress_frac`) | `_rollout_impl` | standing still was never demoted |
| progress gate: alive, pelvis height, upper-body pose, heading, contact schedule, swing height and clearance rewards × (0.3 + 0.7 · clip(vx / vx_cmd, 0, 1)) (`progress_gate_floor`) | `_compute_reward` | I on gentle slopes: vx 0.08 m/s but 1.47 reward/step (flat walking: 2.2) — marching in place paid almost as well as walking. The floor keeps the reward of a standing robot positive, so falling never becomes attractive |
| 7 × 5 height scan (x −0.15…0.75 m, y ±0.2 m, heading frame), `clip(z_pelvis − h − 0.785, ±1)`, appended to the observation (60 → 95-D), mirrored y → −y in the symmetry loss | `_height_scan`, `symmetry.obs_mirror_spec` | blind policies cannot see 25 cm obstacles / stairs |
| warm start into the larger observation: old weights copied, rows of the new inputs = 0 → identical policy at iteration 0 (`tests/test_experiment_j.py`) | `src/training/warm_start.py` | keep the flat gait as the starting point |
| 2048 envs × 24 steps, ~9.5 h per run (≈ 60M+ transitions, ~10× I) | config, notebook | §12: far more samples |

Runs (`scripts/build_experiment_j_notebook.py` → Kaggle, T4 x2, one run per GPU):
`experiment_j_all_terrains` (height scan) and `experiment_j_all_terrains_blind` (no scan; ablation for the M4
question — how far does the learned history encoder alone get on terrain?). Training evals: levels 4 (d = 0.44) and
9 (d = 1) of every category; afterwards CPU-MuJoCo evaluation on each terrain at d = 0 / 0.5 / 1 (3 × 20 s).
The CPU evaluator (`scripts/eval_terrain_cpu.py`) feeds the height scan from its own hfield scene.

## 14. Experiment J results and Experiment K design

**Experiment J (Kaggle, about 67M transitions per run; survival out of 9 = 3 unseen seeds x 3 spawns, 20 s, CPU MuJoCo):**

| Terrain (d = 0.5 / 1) | scan, MuJoCo 4.0.1 | blind, 4.0.1 | scan, MuJoCo 3.4.0 | blind, 3.4.0 |
|---|---|---|---|---|
| gentle_slopes | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 |
| rolling_hills | 9 / 9 | 9 / 9 | 9 / 8 | 9 / 9 |
| rough_terrain | 9 / 9 | 9 / 9 | 9 / **0** | 9 / **0** |
| steep_slopes_obstacles | 9 / **4** | 7 / **1** | 6 / **0** | 5 / **0** |

The two stacks also differ in JAX, Flax and NumPy; MuJoCo is the likely but unproven cause. gentle_slopes has no random
component, so its three seeds are the same terrain. Each variant was trained with one seed only.

**Problems found in J:** evaluation and training used the same terrain seed; the 10 s in-training evaluation ended before the
second obstacle row; spawns stayed within +-0.75 m of the row centre; robots that fell after 5 m were still promoted
(levels were inflated); the scan was too narrow (+-0.2 m) to see the edges of the 1.2 m obstacles; parallel processes
shared generated scene files (no effect on the J results was found).

**Experiment K** (warm start: J scan best; `configs/experiment_k_{robust,nodr}.yaml`): 9 x 9 scan (superset of J's 7 x 5, new
inputs start at zero), 2 terrain seeds (grid centred on y = 0), spawn x 0.5..4.5 m and y +-1.5 m, promotion only for
episodes that reach the time limit, best checkpoint by 20 s success on unseen seed 777. `robust` adds randomized friction,
torso mass, PD gains, contact time constant and velocity kicks; `nodr` is the ablation. After training, checkpoints are
selected on seeds 505 / 606 under both stacks and reported on seeds 101 / 202 / 303.
Obstacles at d = 1 are 17.5 to 32.5 cm high on a 35 % slope (plus 15 cm steps); whether they can be climbed or avoided is not known.

### 14.1 Why J falls on steep d = 1, and the obstacle-aware terms added to K

Measured with CPU MuJoCo 3.4.0 (J scan best, 20 s, terrain altered one factor at a time): 35 % slope only 6/6; slope + 15 cm
steps 0/6; slope + obstacles 0/6; 12 % slope + obstacles 0/6; 15 cm steps on flat ground 3/3. On the 35 % slope, step heights
5 / 8 / 10 / 12 / 15 cm gave 3 / 3 / 1 / 2 / 0 out of 3. The trace shows a foot striking the vertical face, then the robot pitching
forward (a real fall: judging pelvis height against the lower ground behind it still gave 0/6). The same runs at
MuJoCo 4.0.1 were not made. Likely cause (inferred, not tested by retraining): the swing target is 8 cm above the ground directly under the foot and
cannot react to a step ahead of it.

Added (`obstacle_*`, `stumble_weight`, default off): swing target raised by the step ahead with a wider kernel; penalty for a low
swing foot near a step face (a geometric proxy, not a contact-force measurement); no heading cost up to 45 deg while a step is ahead;
pelvis height measured from the lower side of an edge in reward and termination. Steps are jumps between 8 cm samples, so slopes
count as zero. Rough terrain at d = 1 also triggers them (heading freedom at about 20 % of positions, a raised foot target
at about 40 %). The CPU evaluation keeps the original, stricter fall rule. Both K runs have these terms, so `robust` vs
`nodr` isolates only the randomization.
