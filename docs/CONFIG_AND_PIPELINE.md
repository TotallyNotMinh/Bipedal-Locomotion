# Configuration and training pipeline (periodic_v3)

This document lists every setting the project uses to train the Unitree G1 policy: software,
simulator and environment, network and PPO, the four curriculum stages, the reward and its change
history, the gate tests, the terrain fine-tune, and the commands that run each step.

Values are read from the code and from the saved run configs
(`runs/*/train/m1_config.json`). Where a value differs between the code default and what was
actually used, both are given.

| Source of truth | File |
|---|---|
| Stage settings | [`configs/stages/periodic_v3_S1…S4.json`](../configs/stages) |
| Reward terms, weights, gait settings | [`src/envs/periodic_v3_reward.py`](../src/envs/periodic_v3_reward.py) (`GaitConfig`, `SCALES`) |
| Environment, commands, modes, inputs | [`src/envs/g1_v3.py`](../src/envs/g1_v3.py) (`V3Stage`, `G1PeriodicV3`) |
| Terrain environment | [`src/envs/g1_v3_terrain.py`](../src/envs/g1_v3_terrain.py), [`src/envs/g1_m1_terrain.py`](../src/envs/g1_m1_terrain.py), [`src/envs/terrain.py`](../src/envs/terrain.py) |
| Terrain settings | [`configs/terrain.yaml`](../configs/terrain.yaml) |
| PPO settings, single block | [`scripts/train_kaggle.py`](../scripts/train_kaggle.py) |
| Curriculum and gate tests | [`scripts/run_v3_curriculum.py`](../scripts/run_v3_curriculum.py) |
| Terrain evaluation | [`scripts/eval_v3_terrain.py`](../scripts/eval_v3_terrain.py) |

---

## 1. Pipeline overview

```text
 configs/stages/S1.json ──► run_v3_curriculum.py ──► train_kaggle.py (1 block = 49.152 M steps)
                                   │                        │
                                   │                        ▼
                                   │                 checkpoint (warm start of next block)
                                   │                        │
                                   ▼                        ▼
                              gate tests  ◄──── train_kaggle.py --eval-only (100 trials × 20 s per test)
                                   │
              all tests pass? ─────┼── yes ──► next stage (S1 → S2 → S3 → S4)
                                   └── no  ──► next block (stops after --patience / --max-blocks)

 S4 final checkpoint ──► train_kaggle.py --terrain mixed (terrain fine-tune, 102.4 M steps)
                                   │
                                   ▼
                      eval_v3_terrain.py (5 terrains × 11 tests) ──► render_v3_terrain_videos.py
```

1. **Curriculum on flat ground.** `run_v3_curriculum.py` trains one block, tests it, and either
   moves to the next stage or trains another block. Each block continues from the previous
   checkpoint. Every stage must keep passing the tests of earlier stages.
2. **Adding inputs.** Before the redesigned S4, three single-leg inputs were added to the S3/S4
   checkpoint with `expand_obs_checkpoint.py` (new weights set to zero, so behaviour does not change).
3. **Terrain fine-tune.** The final S4 checkpoint is trained further on the existing mixed terrain.
4. **Evaluation and videos.** Every terrain category is tested and rendered.

---

## 2. Software and hardware

| Item | Value |
|---|---|
| Python | 3.12 |
| JAX | `jax[cuda12]==0.6.2` |
| Brax (PPO) | `brax==0.14.2` |
| Flax / Optax / Orbax | `flax==0.10.7`, `optax==0.2.6`, `orbax-checkpoint==0.11.23` |
| MuJoCo / MJX | `mujoco==4.0.1`, `mujoco-mjx==4.0.1` |
| MuJoCo Playground | git commit `124a73fa3303f75a62f8fe04d329b829ed0ebdfb` |
| Robot model | MuJoCo Menagerie Unitree G1 (pinned commit, fetched by `setup_m1_kaggle.sh`) |
| GPU used | 1 × NVIDIA RTX 5060 Ti, 16 GB |

Full pins: `requirements-m1.in` / `requirements-m1.txt`. Setup: `setup_m1_kaggle.sh`.

Environment variables used for every run:

```bash
export MUJOCO_GL=egl                      # headless rendering
export XLA_PYTHON_CLIENT_PREALLOCATE=false # do not grab all GPU memory at start
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export XLA_FLAGS="--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false"
```

The two XLA flags avoid GPU autotuning failures seen on this card.

---

## 3. Environment

The environment is `G1PeriodicV3` (in `g1_v3.py`), built on MuJoCo Playground's G1 joystick task.

### Simulation

| Setting | Value |
|---|---|
| Physics step (`sim_dt`) | 0.002 s |
| Control step (`ctrl_dt`) | 0.02 s (50 Hz), 10 physics steps per action |
| Episode length | 1000 steps = 20 s |
| Actuators | 29, position control |
| Action | joint position target = default pose + 0.5 × action (`action_scale` 0.5) |
| Joint soft limits | 95 % of the joint range (`soft_joint_pos_limit_factor`) |
| Sensor noise on actor inputs | Playground default, level 1.0: gravity 0.05, gyro 0.2, joint angle 0.03, joint velocity 1.5, linear velocity 0.1 |
| Pushes | off in every stage (`push: false`) |
| Contact buffers | `naconmax` 65,536, `njmax` 90 |
| Body weight (for force limits) | 327.1 N |

### Episode ends when

- the pelvis drops below 0.40 m above the ground (`min_pelvis_height`), or
- the torso tilts more than 60° (`max_tilt_deg`), or
- the base task's own fall check triggers.
- On terrain also: the robot leaves its lane, or a shin or the torso hits the ground.

### Reset

- Position: ±0.5 m random offset, random heading.
- Joints: default pose scaled by a random factor in `[1 − 0.5·s, 1 + 0.5·s]`, plus ±0.05 rad, where `s` is the stage's `reset_noise`.
- Base velocity: random up to `0.1 + 0.4·s` m/s (rad/s).
- The lowest sole point is placed 1 mm above the ground.

### Command modes

| Mode | What the robot is asked to do |
|---|---|
| `stand` | stand still on both feet |
| `walk` | walk at a commanded vx, vy, yaw rate |
| `run` | run forward 1.4–2.5 m/s |
| `hop` | two-foot hop (used in the early S4 design only) |
| `stand1` | stand on one foot (S4) |
| `hop1` | hop on one foot (S4) |

A command is held for a random 4–8 s segment, then a new one is drawn. Command changes are ramped:
2.0 m/s² for linear speed and 4.0 rad/s² for yaw rate. In single-leg modes, a flag says which foot
to lift: left with probability `single_lift_left_prob`.

### Policy inputs and outputs

| | Size | Content |
|---|---|---|
| Actor input (`state`) | 106 | pelvis linear velocity, gyro, gravity direction, command (vx, vy, yaw rate), 29 joint angles (from default pose), 29 joint velocities, last action, gait-clock phase cos/sin per foot (indices 99–102), lift-left, lift-right, single-leg-hop flags (indices 103–105) |
| Critic input (`privileged_state`) | 224 | actor input + gait schedule, foot contact forces (÷ body weight), contacts and other simulator state |
| Output | 29 | joint position targets (the network outputs 58 numbers: mean and std of each action) |

Older checkpoints (S1–S3) have a 103-dim actor input; the three S4 flags were appended later.

---

## 4. Network and PPO

### Network

| Setting | Value |
|---|---|
| Actor (policy) | MLP 512 → 256 → 128 |
| Critic (value) | MLP 512 → 256 → 128 |
| Critic input | privileged state (asymmetric actor–critic, `--privileged-critic`) |
| Input normalisation | on (running mean/std, eps 1e-6) |

The code default in `train_kaggle.py` is 256 → 256 with shared input; the curriculum always passes
`--policy-hidden 512 256 128 --value-hidden 512 256 128 --privileged-critic`.

### PPO settings

| Setting | Curriculum blocks | Terrain fine-tune |
|---|---|---|
| Parallel robots (`num_envs`) | 8,192 | 20,480 |
| Steps per run | 49,152,000 | 102,400,000 |
| Unroll length | 20 | 20 |
| Minibatches | 32 | 32 |
| Batch size (`num_envs / minibatches`) | 256 | 640 |
| Update epochs per batch | 4 | 4 |
| Discount γ | 0.97 | 0.97 |
| GAE λ | 0.95 | 0.95 |
| Clipping ε | 0.2 | 0.2 |
| Entropy cost | 0.005 | 0.005 |
| Max gradient norm | 1.0 | 1.0 |
| Learning rate | 3e-4 max, adaptive KL schedule (target KL 0.01) | same |
| Checkpoints per run | 10 (+ initial) | 10 (+ initial) |
| Seed | 42 + block number | 1949594168 (random) |
| Warm start | previous block's checkpoint (weights only, not optimiser state) | S4 block 25 |

Code defaults that the runs override: `--gamma` default 0.99 (runs used 0.97), `--num-envs`
default 512, `--num-minibatches` default 8.

**Memory limit on 16 GB:** 20,480 robots is the largest that fits on terrain; 24,576 and 32,768
ran out of memory.

**Speed:** about 21,500 steps/s on flat ground (8,192 robots), about 5,640 steps/s on terrain
(20,480 robots). One flat block takes about 40 min plus about 35 min of gate tests.

---

## 5. Curriculum stages

### Summary

| | S1 | S2 | S3 | S4 (final) |
|---|---|---|---|---|
| Skill | stand, walk forward | walk in all directions, turn | run | stand and hop on one leg, higher steps |
| Mode mix | stand 0.4, walk 0.6 | stand 0.2, walk 0.8 | stand 0.15, walk 0.5, run 0.35 | stand 0.1, walk 0.3, run 0.1, stand1 0.2, hop1 0.3 |
| Walk speed bins (m/s) | 0.1–0.3, 0.3–0.6 | 0.1–0.4, 0.4–0.8, 0.8–1.4 | same as S2 | same as S2 |
| Walk direction (fwd / back / side) | 0.7 / 0.15 / 0.15 | 0.4 / 0.3 / 0.3 | 0.4 / 0.2 / 0.4 | 0.35 / 0.2 / 0.45 |
| Max backward / sideways speed | 0.3 / 0.3 m/s | 0.6 / 0.5 (default) | 0.6 / 0.5 | 0.6 / 0.5 |
| Walk with yaw | no | 50 % of walk commands, up to 1.0 rad/s | 50 % | 50 % |
| Run speed | — | — | 1.4–2.5 m/s (sideways ≤ 0.3, yaw ≤ 0.5) | 1.4–2.5 m/s |
| One-leg hop forward speed | — | — | — | 0–0.2 m/s |
| Left-foot-lifted share | — | — | — | 0.35 |
| `reset_noise` | 0.0 | 0.3 | 0.5 | 0.5 |
| `lambda_style` (style + landing terms) | 0.3 | 0.6 | 0.8 | 1.0 |
| `lambda_reg` (smoothness terms) | 0.2 | 0.5 | 0.7 | 0.8 |
| Tracking σ (min / gain) | 0.25 / 0.2 (looser) | 0.15 / 0.25 (stricter) | 0.15 / 0.25 | 0.25 / 0.2 (looser) |
| Other reward overrides | — | — | `flight_gain` 15, `run_ds_cost` 2 | see §5.4 |
| Gate tests added | stand, walk 0.2, walk 0.5 | walk 1.0, back 0.4, side 0.3, walk 0.3 + turn 0.5 | run 2.0 | stand L, stand R, hop L, hop R |
| Blocks to pass | 8 | 16 | 7 | not passed: 10 / 12 at block 25 |

**Why style and smoothness weights rise by stage:** a policy that starts with heavy style and
smoothness penalties learns that standing still is safest. Movement is learned first, then polished.

**Why tracking strictness switches:** the tracking reward is
`exp(−error² / σ²)` with `σ = max(σ_min, gain × |command|)`. A looser σ still pays something for a
half-learned gait, which a new skill needs. Once the gait exists, a stricter σ sharpens speed
accuracy (this fixed sideways walking in S2 and S3). S4 is looser again because one-leg skills are new.

### 5.1 S1: stand and walk forward

- 40 % stand, 60 % walk, mostly forward with slow backward/sideways (≤ 0.3 m/s).
- No reset noise; lowest style and smoothness weights.
- Looser σ: with the stricter σ the from-scratch policy stood still (blocks 1–2 under 0.5 m/s).
- Passed at block 8.

### 5.2 S2: walk in every direction and turn

- 80 % walk up to 1.4 m/s, 30 % backward, 30 % sideways, half the walk commands with yaw.
- Started with the looser σ (a standing policy got no gradient toward walking backward), then the
  stricter σ from block 6 once every direction had a real gait.
- A narrower yaw kernel (0.08) was tried in blocks 11–12 and reverted.
- The gate was changed to the 1 s-averaged velocity (normal stride sway was counted as error);
  block 16 passed.

### 5.3 S3: run

- 35 % run at 1.4–2.5 m/s, sideways share raised to 0.4 to keep sideways walking accurate.
- `flight_gain` 15 and `run_ds_cost` 2 (see §6.4) so that a real run with flight pays more than a fast walk.
- Passed at block 7 (run 2.0 m/s: flight 18.7 %, double support 0.6 %).

### 5.4 S4: one-leg stand and hop (final stage)

- 20 % one-leg stand, 30 % one-leg hop, the rest stand/walk/run so earlier skills are kept.
- Higher swing targets for later stair climbing: walk 12 cm, run 14 cm.
- One-leg hop: 1.0 Hz, foot down 45 % of the cycle, target height 15 cm; raised foot held at 18 cm.
- Left foot lifted 35 % of the time (more practice standing and hopping on the weaker left foot).

S4 reward overrides (all in `gait_overrides`):

| Field | Value | Effect |
|---|---|---|
| `track_sigma_min` / `track_sigma_gain` | 0.25 / 0.2 | looser tracking while learning |
| `flight_gain` | 15 | flight bonus multiplier |
| `run_ds_cost` | 2 | penalty for both feet down while running |
| `hop_air_cost`, `hop_single_cost` | 3, 3 | two-foot hop rules (mode unused in final S4) |
| `walk_clearance` / `run_clearance` | 0.12 / 0.14 m | swing height targets |
| `lift_gain` | 5 | raised-foot height bonus, linear up to 18 cm |
| `lift_touch_cost` | 12 | per step the raised foot touches the ground |
| `lift_touchdown_cost` | 80 | per landing of the raised foot |
| `lift_clean_s` | 0.7 s | flight bonus pays only after the raised foot has been up this long |
| `swing_lift_gain` | 3 | linear swing-height bonus for walk/run steps |
| `stand1_air_cost` | 8 | support foot leaving the floor in one-leg stand |
| `hop1_freq` / `hop1_duty` | 1.0 Hz / 0.45 | one-leg hop rhythm |
| `hop1_lift_gain` | 10 | linear hop-height bonus up to 15 cm |

Final result at block 25: 10 / 12. Stand on left foot fails (touch 2.8 %, limit 2 %); hop on left
foot fails (height 9.99 cm, limit 10 cm).

---

## 6. Reward

### 6.1 Structure

At every control step:

```text
reward = ctrl_dt × Σ weight_i × term_i
   style and landing terms are multiplied by lambda_style,
   smoothness terms by lambda_reg,
   gait and style bonuses are scaled down to 50 % when the command is not tracked (task_gate_floor).
```

Speed tracking uses an exponential moving average of the pelvis velocity with a 0.5 s time
constant (`track_filter_tau`), so rocking the pelvis cannot fake speed.

### 6.2 Gait clock

Each foot has a phase that advances at the stride frequency. The clock gives, for the current
command, whether the foot should be in stance or swing and how high it should be. Stance is a
smooth indicator with width 0.04 of the cycle (`kappa`); the phase offset between feet can change
at most 2π rad/s.

| Mode | Duty (foot-down fraction) | Frequency | Swing height |
|---|---|---|---|
| Stand | 1.0 (both feet always down) | — | — |
| Walk | 0.62 → 0.55 with speed | 1.0 + 0.3 × v Hz | 8 cm (12 cm in S4) |
| Walk → run blend | blended between 1.4 and 1.8 m/s | | |
| Run | 0.40 → 0.33 | 1.5 → 1.8 Hz up to 2.5 m/s | 12 cm (14 cm in S4) |
| Two-foot hop | 0.45, feet together | 1.8 Hz | 10 cm |
| One-leg stand | support foot 1.0, raised foot 0 | — | raised foot 18 cm |
| One-leg hop | hopping foot 0.45 (S4), raised foot 0 | 1.0 Hz (S4) | hop 15 cm, raised foot 18 cm |

Code defaults for the one-leg hop are duty 0.5 and 1.5 Hz; S4 overrides them.

### 6.3 Terms and weights (`SCALES`)

| Group | Term | Weight | Rewards / penalises |
|---|---|---|---|
| Task | `track_lin` | +1.5 | matching commanded vx, vy |
| | `track_yaw` | +0.8 | matching commanded yaw rate (kernel σ² 0.25) |
| | `alive` | +0.5 | each step not fallen |
| | `termination` | −100 | falling |
| Body | `lin_vel_z` | −0.5 | vertical bouncing |
| | `ang_vel_xy` | −0.15 | roll/pitch rocking |
| | `torso_tilt` | −3.0 | torso tilt beyond the lean target + 0.10 rad dead band |
| Gait | `gait_clock` | +1.0 | foot loaded in stance, unloaded in swing |
| | `swing_height` | +0.5 | swing foot near the target height (σ 3 cm) + linear height bonus |
| | `contact_sync` | +0.3 | feet together in two-foot hop, matched to the clock |
| | `flight` | +0.3 | flight bonus minus foot-placement penalties (§6.4) |
| Style (× `lambda_style`) | `torso_upright` | +0.6 | upright torso with a small forward lean when moving forward (0.04 rad per m/s of vx, max 0.12 rad) |
| | `pelvis_height` | +0.4 | normal pelvis height (σ 4 cm; 3 cm lower allowed when running) |
| | `pelvis_level` | −0.3 | pelvis roll/pitch |
| | `arm_swing` | +0.3 | arms swing opposite the legs (gain 0.5 walk, 0.8 run) |
| | `elbow_pose` | +0.15 | elbow bend (0.6 rad walk, 1.4 rad run) |
| | `arm_tuck` | −0.3 | arms pressed to the body |
| | `waist` | −0.5 | waist twist beyond 0.15 rad |
| | `hip_dev` | −0.25 | hip roll/yaw away from neutral |
| | `knee_stance` | −0.3 | stance knee outside 0.10–1.0 rad |
| | `foot_flat` | −0.5 | foot not flat in stance |
| | `foot_yaw` | −0.2 | toes turned beyond 0.2 rad |
| | `feet_width` | −1.0 | feet closer than 0.10 m or wider than 0.28 m |
| Landing (× `lambda_style`) | `impact` | −0.5 | contact force above the cap (1.5 × body weight walk, 2.8 run, 3.5 hop, 4.0 one-leg hop) |
| | `touchdown_vel` | −1.0 | fast foot touchdown |
| | `landing_knee` | −0.5 | landing with a straight knee (< 0.35 rad) |
| Standing | `stand_pose` | −0.5 | moving away from the default pose when told to stand |
| | `stand_still` | −1.0 | joint motion when told to stand |
| Smoothness (× `lambda_reg`) | `action_rate` | −0.02 | change between actions |
| | `action_smooth` | −0.01 | second difference of actions |
| | `dof_acc` | −2.5e-7 | joint acceleration |
| | `torque` | −0.05 | joint torque |
| | `energy` | −0.02 | mechanical power |
| Limits | `dof_pos_limits` | −1.0 | joints beyond the soft limit |
| | `collision` | −0.1 | self-collision |

### 6.4 The `flight` bundle

| Part | Field (code default → value used) | Effect |
|---|---|---|
| Flight bonus | `flight_gain` (1 → 15 in S3, S4) | both feet off the ground in the clock's flight window, only while tracking speed; in one-leg modes only after the raised foot has been up `lift_clean_s` |
| Run double support | `run_ds_cost` (0 → 2) | both feet down while running, scaled by the run blend |
| Two-foot hop planted | `hop_air_cost` (0 → 3) | both feet down when they should be airborne |
| Two-foot hop single support | `hop_single_cost` (0 → 3) | landing or taking off on one foot |
| Raised foot touching | `lift_touch_cost` (3 → 12) per step, `lift_touchdown_cost` (0 → 80) per landing | the raised foot must stay up |
| Raised foot height | `lift_gain` (0 → 5) | linear up to 18 cm |
| Hopping foot planted | `hop1_air_cost` (3) | hopping foot down in its flight window |
| Support foot leaving the floor | `stand1_air_cost` (0 → 8) | no balancing micro-hops in one-leg stand |

Extra height shaping inside `swing_height`: `swing_lift_gain` (0 → 3) for walk/run steps and
`hop1_lift_gain` (0 → 10) for the one-leg hopping foot, both linear up to the target height.

### 6.5 Change history

| Rev. | Date | Change | Problem it fixed |
|---|---|---|---|
| 3.0 | 2026-12-02 | gait-clock reward, 4 stages | — |
| 3.1 | 2026-12-03 | torso-tilt hinge penalty; gait/style bonuses drop to 50 % when not tracking; stricter σ 0.15 / 0.25 | robot bowed forward; posture rewards collected while frozen; half-speed gaits scored 76 % |
| 3.2 | 2026-12-04 | tracking on a 0.5 s average of pelvis velocity; looser σ in S1 | S1 rocked the pelvis at ~4 Hz with no net motion for half the tracking reward |
| gate v2 | 2026-12-05 | gate uses the 1 s gait-averaged velocity | stride sway counted as tracking error |
| 3.3 | 2026-12-05 | `flight_gain` 5, `run_ds_cost` 2, pelvis bonus kept during flight | S3 "run" was a fast walk (flight 0.6 %) |
| 3.4 | 2026-12-05 | `flight_gain` 15, flight bonus × tracking; S3 sideways share 0.4 | flight still under 1 %; prevent jumping in place |
| run gate | 2026-12-05 | run 2.0 needs flight ≥ 10 %, double support ≤ 5 % | speed-only test passed a fast walk |
| 3.5 | 2026-12-05 | feet-together reward matched to the hop clock; `hop_air_cost` 3 | two-foot hop: robot stood still and collected the reward |
| 3.6 | 2026-12-05 | `hop_single_cost` 3 | robot skipped instead of hopping |
| 3.7 | 2026-12-06 | S4 redesigned: one-leg stand and hop on each foot; 3 new inputs; swing heights 12 / 14 cm; new gate | robot could not know which foot to lift; stairs need higher feet |
| 3.8 | 2026-12-06 | `lift_gain` 5, `lift_touch_cost` 8 | foot never lifted (3 cm-wide height kernel gave no reward for a small lift) |
| 3.9 | 2026-12-07 | `lift_touch_cost` 12, `swing_lift_gain` 1, `stand1_air_cost` 3 | steps stuck at 8 cm; support-foot micro-hops |
| 3.10 | 2026-12-07 | foot-width rule in one-leg modes; one-leg share 0.5; `swing_lift_gain` 3 | raised foot held out sideways |
| 3.11 | 2026-12-07 | `lift_touchdown_cost` 30; left-lift share 0.65 | brief landings on the raised foot between hops |
| 3.12 | 2026-12-07 | `lift_clean_s` 0.7 | robot pushed off the raised foot each hop for extra air |
| — | 2026-12-07 | `hop1_freq` 1.5 → 1.0 Hz, `hop1_duty` 0.5 → 0.45 | hops settled at 0.8 Hz with 5 cm height |
| 3.13 | 2026-12-07 | `hop1_lift_gain` 6; left-lift share 0.35 | clean hops but only 3–5 cm high |
| — | 2026-12-07 | sideways share 0.3 → 0.45 | sideways walking regressed (error 0.084) |
| — | 2026-12-08 | `stand1_air_cost` 3 → 8, `hop1_lift_gain` 6 → 10 | balancing micro-hops; fast shallow left hops |
| — | 2026-12-08 | `lift_touchdown_cost` 30 → 80 | deliberate balance tap of the raised foot every ~1.5 s |
| — | 2026-12-16 | S5 (final mix with pushes) removed; S4 is final | — |

---

## 7. Gate tests

Run by `run_v3_curriculum.py` after every block, using `train_kaggle.py --eval-only`.

| Setting | Value |
|---|---|
| Trials per test | 100 |
| Trial length | 20 s (1000 steps), fixed command, deterministic policy |
| Survival | ≥ 90 % of trials reach 20 s |
| Velocity error | mean error of the 1 s-averaged velocity ≤ max(0.08, 0.2 × √(vx² + vy²)) m/s |

| Stage | Test | Command (vx, vy, yaw) | Extra requirement |
|---|---|---|---|
| S1 | stand | 0, 0, 0 | — |
| | walk 0.2 | 0.2, 0, 0 | — |
| | walk 0.5 | 0.5, 0, 0 | — |
| S2 | walk 1.0 | 1.0, 0, 0 | — |
| | backward 0.4 | −0.4, 0, 0 | — |
| | sideways 0.3 | 0, 0.3, 0 | — |
| | turn | 0.3, 0, 0.5 | — |
| S3 | run 2.0 | 2.0, 0, 0 | flight ≥ 10 %, double support ≤ 5 % |
| S4 | stand left | 0, 0, 0, mode `stand_left` | raised foot touching ≤ 2 % |
| | stand right | 0, 0, 0, mode `stand_right` | raised foot touching ≤ 2 % |
| | hop left | 0, 0, 0, mode `hop_left` | flight ≥ 25 %, touching ≤ 5 %, hop height ≥ 10 cm |
| | hop right | 0, 0, 0, mode `hop_right` | flight ≥ 25 %, touching ≤ 5 %, hop height ≥ 10 cm |

Mode names give the **support** foot (`stand_left` = standing on the left foot).

### Curriculum control

| Setting | Default | Used in the main run |
|---|---|---|
| `--block-steps` | 49,152,000 | 49,152,000 |
| `--num-envs` / `--num-minibatches` | 8,192 / 32 | 8,192 / 32 |
| `--gamma` | 0.99 | 0.97 |
| `--seed` | 42 | 42 (block seed = 42 + block) |
| `--max-blocks` (per stage) | 6 | raised during the run (8 → 13 → 15 → 22) when progress continued |
| `--patience` (blocks without improvement) | 3 | 3, raised to 4 in S2 and to 8 in S4 |

- **Score** of a block: (tests passed, mean survival, −mean error capped at 1.5). A block counts as
  an improvement if it passes more tests, or survival rises by 0.02, or the error drops by 0.01.
- **Stage passes** when every test of this and earlier stages passes; the next stage starts from
  that checkpoint.
- **Stage stops** after `patience` blocks without improvement or at `max-blocks`; resume by
  clearing `stopped` in `state.json`.
- **Pause:** create `<run-dir>/STOP`; the supervisor halts after the current block's tests.
- **Resume after a crash:** run the same command; `state.json` records the stage, block, checkpoint
  and a `pending_eval` flag so interrupted tests are rerun.
- Every manual change during the run is recorded in `state.json` → `notes`.

---

## 8. Terrain fine-tune

### Terrain (`configs/terrain.yaml`, existing map, not rebuilt)

| Setting | Value |
|---|---|
| Map seed | 42 |
| Arena | 80 m × 80 m, 8 cm cells (1000 × 1000), height step 2 mm, border 4 m |
| Layout | one lane per category, all in one MuJoCo heightfield |
| Difficulty | 0.5 for every category |

| Category | d = 0 | **d = 0.5 (used)** | d = 1 |
|---|---|---|---|
| Flat | level | level | level |
| Gentle slopes | slope 0.04 (2.3°) | **0.11 (6.3°)** | 0.18 (10.2°) |
| Rolling hills | 8 cm, 10 m wavelength, 3 octaves | **24 cm, 7 m** | 40 cm, 4 m |
| Rough terrain | noise 2 cm | **6 cm** | 10 cm |
| Steep slopes & obstacles | slope 0.12 (6.8°), 6 cm blocks | **0.235 (13.2°), 15.5 cm blocks, 10 cm step rise** | 0.35 (19.3°), 25 cm blocks |

Steep lane: uphill along +x only; commands must point uphill within ±45°. Blocks are 0.5 m wide,
every 1.5 m.

### Terrain environment (`G1PeriodicV3Terrain`)

Same observation (106), command modes, gait clock and reward as `G1PeriodicV3`. Differences:

- Ground height under the feet and pelvis comes from the heightfield.
- Spawn on a random lane (uniform, 20 % each), random x in [15 m, span − 15 m], random heading.
  Steep lane: x between the uphill spawn point and 30 m, heading within ±45° of uphill.
- Extra termination: leaving the lane, shin or torso hitting the ground.
- For evaluation (`eval_category`): spawn at x = 20 m facing +x (±0.1 rad).

### Fine-tune run

| Setting | Value |
|---|---|
| Start checkpoint | `runs/periodic_v3_2_full_20261204/S4_block25/train/checkpoints/000049152000` |
| Stage file | `configs/stages/periodic_v3_S4.json` (same commands and reward) |
| Robots | 20,480 |
| Steps | 102,400,000 (5.1 h) |
| PPO | as in §4 (batch size 640) |
| Seed | 1949594168 |
| Output | `runs/terrain_ft_d05_20261222/` |

### Terrain evaluation (`eval_v3_terrain.py`)

- 5 categories × 11 tests: stand, walk 0.5, walk 1.0, backward 0.4, sideways 0.3, turn, run 2.0,
  stand L, stand R, hop L, hop R.
- 100 trials × 20 s per test, run 50 at a time, same pass rules as the gate (§7).
- Writes `results.json` (resumable) and `summary.md`.

---

## 9. Commands

```bash
PYTHON=/path/to/venv/bin/python
```

Full curriculum from scratch:

```bash
$PYTHON -u scripts/run_v3_curriculum.py --run-dir runs/my_run --start-stage S1 \
  --gamma 0.97 --seed 42 --max-blocks 30 --patience 8
```

One training block by hand (what the supervisor runs):

```bash
$PYTHON -u scripts/train_kaggle.py --require-gpu \
  --v3-stage configs/stages/periodic_v3_S4.json \
  --policy-hidden 512 256 128 --value-hidden 512 256 128 --privileged-critic \
  --num-envs 8192 --num-minibatches 32 --checkpoints 10 --seed 43 --gamma 0.97 \
  --log-training-metrics --steps 49152000 \
  --restore <previous_checkpoint> --output-dir runs/my_run/S4_blockNN/train
```

One gate test:

```bash
$PYTHON scripts/train_kaggle.py --eval-only --require-gpu \
  --restore <checkpoint> --v3-stage configs/stages/periodic_v3_S4.json \
  --eval-command 0 0 0 --eval-mode hop_left --output-dir /tmp/eval_hop_left
```

Add zero-weight inputs to a checkpoint (used for the S4 flags):

```bash
$PYTHON scripts/expand_obs_checkpoint.py --help
```

Terrain fine-tune:

```bash
$PYTHON -u scripts/train_kaggle.py --require-gpu --terrain mixed --difficulty 0.5 \
  --v3-stage configs/stages/periodic_v3_S4.json \
  --policy-hidden 512 256 128 --value-hidden 512 256 128 --privileged-critic \
  --num-envs 20480 --num-minibatches 32 --checkpoints 10 --seed <random> --gamma 0.97 \
  --log-training-metrics --steps 102400000 \
  --restore runs/periodic_v3_2_full_20261204/S4_block25/train/checkpoints/000049152000 \
  --output-dir runs/terrain_ft_d05/train
```

Terrain evaluation and videos:

```bash
$PYTHON -u scripts/eval_v3_terrain.py --checkpoint <checkpoint> --difficulty 0.5 --out <out_dir>
$PYTHON -u scripts/render_v3_terrain_videos.py --checkpoint <checkpoint> --out-dir <out_dir>
```

Gait audit and flat videos:

```bash
$PYTHON scripts/probe_v3_policy.py --checkpoint <checkpoint> \
  --stage configs/stages/periodic_v3_S4.json --cases hop_l hop_r run2p0 --out /tmp/probe
$PYTHON scripts/render_v3_videos.py --run-dir runs/my_run --out-dir runs/my_run/videos
```

Tests:

```bash
$PYTHON -m pytest -q tests/test_periodic_v3_reward.py tests/test_g1_v3_env.py tests/test_m1_trainer.py
```

---

## 10. Run outputs

| Path | Content |
|---|---|
| `<run>/state.json` | stage, block, current checkpoint, best score, every block's test results, manual notes |
| `<run>/curriculum.log` | one line per training block and per test |
| `<run>/S<k>_blockNN/train/` | `m1_config.json` (all settings of that block), `checkpoints/`, training log |
| `<run>/S<k>_blockNN/eval_<test>/tracking.json` | per-trial results of one gate test |
| `runs/terrain_ft_d05_20261222/` | terrain fine-tune: `RUN_INFO.txt`, `train/`, `eval_finetuned/`, `eval_baseline_S4b25/`, `videos/` |

`runs/`, `results/` and `backups/` are not in the repository (`.gitignore`).
