# Reward and curriculum (periodic_v3, revision 3.13)

Source: [`src/envs/periodic_v3_reward.py`](../src/envs/periodic_v3_reward.py) (terms, weights,
`GaitConfig`), [`src/envs/g1_v3.py`](../src/envs/g1_v3.py) (modes, commands, inputs) and
[`configs/stages/`](../configs/stages) (per-stage settings).

## 1. How the reward is built

At every control step (0.02 s) the reward is a weighted sum of ~35 terms, multiplied once by the
control period. A **gait clock** per foot drives the gait terms: for the current command it says
when each foot should be on the ground (stance) and how high it should be when swinging.

| Command mode | Clock |
|---|---|
| Stand | both feet always in stance |
| Walk (0.1–1.4 m/s) | feet half a cycle apart; each foot down 62 → 55 % of the cycle; 1.0 + 0.3·v Hz |
| Run (1.4 → 2.5 m/s, blended in 1.4–1.8 m/s) | each foot down 40 → 33 % → real flight phase; 1.5 → 1.8 Hz |
| Two-foot hop | feet together, down 45 %, 1.8 Hz |
| Single-leg stand (S4) | support foot always down; raised foot always up |
| Single-leg hop (S4) | hopping foot down 45 %, 1.0 Hz; raised foot always up |

Swing-height targets: walk 8 cm (12 cm in S4), run 12 cm (14 cm in S4), two-foot hop 10 cm,
single-leg hop 15 cm, raised foot 18 cm.

### Terms used in every stage

| Group | Term (`SCALES` name, weight) | Rewards / penalises | Why |
|---|---|---|---|
| Task | `track_lin` (+1.5) | matching commanded forward/sideways speed | main objective |
| | `track_yaw` (+0.8) | matching commanded turning rate | turning on command |
| | `alive` (+0.5), `termination` (−100) | staying up / falling | survival |
| | `lin_vel_z` (−0.5), `ang_vel_xy` (−0.15), `torso_tilt` (−3) | bouncing, rocking, leaning too far | stable body |
| Gait | `gait_clock` (+1.0) | foot loaded in stance, unloaded in swing | the periodic gait |
| | `swing_height` (+0.5) | swing foot at the target height | clean steps, no shuffling |
| | `contact_sync` (+0.3) | feet together in two-foot hop (matching the clock) | two-foot hop only |
| | `flight` (+0.3 × bundle) | flight bonus minus foot-placement penalties (§3) | running and hopping |
| Style (× `lambda_style`) | `torso_upright`, `pelvis_height`, `arm_swing`, `elbow_pose` (+) | human-like posture, arms swinging opposite the legs | natural look |
| | `arm_tuck`, `waist`, `hip_dev`, `knee_stance`, `foot_flat`, `foot_yaw`, `feet_width` (−) | awkward joint positions, bad foot placement | stops odd poses |
| Landing (× `lambda_style`) | `impact`, `touchdown_vel`, `landing_knee` (−) | hard or stiff-legged landings | soft landings |
| Standing | `stand_pose`, `stand_still` (−) | moving when told to stand | standing means still |
| Smoothness (× `lambda_reg`) | `action_rate`, `action_smooth`, `dof_acc`, `torque`, `energy` (−) | jittery, wasteful control | smooth, efficient motion |
| Limits | `dof_pos_limits` (−1), `collision` (−0.1) | unsafe angles, self-collision | hardware safety |

Three rules apply everywhere:

1. **Speed is judged on a 0.5 s average** of pelvis velocity (`track_filter_tau`, v3.2), so the
   robot cannot fake speed by rocking the pelvis back and forth.
2. **Gait and style bonuses shrink to 50 % when the command is not tracked**
   (`task_gate_floor`, v3.1), so a frozen pose cannot farm posture rewards.
3. **Speed strictness** (`track_sigma_min` / `track_sigma_gain`): "looser" 0.25 / 0.2 or
   "stricter" 0.15 / 0.25. The stricter setting punishes small errors more at low speed.

## 2. Settings per stage

| | S1 stand & walk | S2 omni-walk & turn | S3 run | S4 single-leg (final) |
|---|---|---|---|---|
| Command mix | 40 % stand, 60 % walk | 20 / 80 | 15 / 50 / 35 run | 10 stand, 30 walk, 10 run, 20 one-leg stand, 30 one-leg hop |
| Walk directions (fwd / back / side) | 70 / 15 / 15 | 40 / 30 / 30 | 40 / 20 / 40 | 35 / 20 / 45 |
| `lambda_style` / `lambda_reg` | 0.3 / 0.2 | 0.6 / 0.5 | 0.8 / 0.7 | 1.0 / 0.8 |
| Speed strictness | looser | stricter | stricter | looser |
| Reset noise | 0 | 0.3 | 0.5 | 0.5 |
| Extra reward settings | — | — | `flight_gain` 15, `run_ds_cost` 2 | S3 settings + single-leg settings (§3) |

**Why style/smoothness weights rise stage by stage:** a policy learning from scratch with heavy
style penalties learns to stand still. Movement first, then polish.

**Why speed strictness switches:** learning a *new* skill needs the looser setting (early attempts
still earn reward). Once the gait exists, the stricter setting sharpens it — this fixed sideways
walking in S2 and again in S3. S4 is looser again because single-leg hopping is new.

> **S4 is the final stage.** S5 (a final mix with pushes) was removed on 2026-12-16; its old config is kept
> locally in `backups/removed_S5/` (not in the repository).

## 3. The `flight` bundle and the single-leg settings (S3–S4)

The `flight` term combines everything about feet leaving or touching the ground:

| Part | Config field (S4 value) | Effect |
|---|---|---|
| Flight bonus | `flight_gain` (15) | both feet in the air during the clock's airborne window, only while tracking speed, and in single-leg modes only after the raised foot has been up for `lift_clean_s` (0.7 s) |
| Run double support | `run_ds_cost` (2) | both feet down while running |
| Two-foot hop | `hop_air_cost` (3), `hop_single_cost` (3) | planted when it should be airborne; landing on one foot |
| Raised foot touching | `lift_touch_cost` (12) per step, `lift_touchdown_cost` (80) per landing | the raised foot must stay up |
| Raised foot height | `lift_gain` (5) | grows linearly with the raised foot's height up to 18 cm |
| Hopping foot planted | `hop1_air_cost` (3) | hopping foot on the ground during its airborne window |
| Support foot leaving the floor | `stand1_air_cost` (8) | no small balancing hops in single-leg stand |

Height shaping in `swing_height`: `swing_lift_gain` (3) for walk/run/hop swing feet and
`hop1_lift_gain` (10) for the single-leg hopping foot, both linear up to the target height.

Other S4 settings: `hop1_freq` 1.0 Hz, `hop1_duty` 0.45, `walk_clearance` 0.12, `run_clearance`
0.14, `single_lift_left_prob` 0.35 (more practice for standing / hopping on the left foot).

## 4. Change history and why

| Rev. | Change | Problem it fixed |
|---|---|---|
| 3.1 | Torso-tilt penalty; bonuses shrink when the command is ignored | Bowing forward; posture rewards earned while frozen |
| 3.2 | Speed judged on a 0.5 s average | Pelvis rocking faked forward speed while standing |
| — | Gate on 1 s-averaged velocity | Normal stride sway was counted as tracking error |
| 3.3 | Flight bonus ×5; double-support penalty when running; pelvis bonus kept in flight | "Running" was a fast walk with no flight |
| 3.4 | Flight bonus ×15, paid only while tracking speed | Flight still too rare; prevents jumping in place |
| — | Run test requires flight ≥ 10 %, double support ≤ 5 % | The speed-only test passed a fast walk |
| 3.5 | Feet-together reward must match the hop clock; planted-in-air penalty | Two-foot hop: robot stood still and collected the reward |
| 3.6 | Single-support penalty in two-foot hop | Robot skipped instead of hopping |
| 3.7 | Single-leg stand/hop modes, 3 new inputs, step heights 12 / 14 cm | Robot couldn't know which foot to lift; stairs need higher feet |
| 3.8 | Linear raised-foot height bonus | It never lifted: the 3 cm-wide height kernel gave no reward for a small lift |
| 3.9 | Linear swing-height bonus; support-foot-off-floor penalty | Steps stuck near 8 cm; balancing micro-hops |
| 3.10 | Foot-spacing rule in single-leg modes; more single-leg practice | Raised foot held out sideways instead of a stair-like knee lift |
| 3.11 | Per-landing penalty for the raised foot | Brief landings on the raised foot between hops |
| 3.12 | Flight bonus needs the raised foot up for 0.7 s | Robot skipped: pushed off the raised foot every hop for extra air |
| 3.13 | Separate hop-only height bonus | Clean hops but only 3–5 cm high |
| — | Hop rhythm 1.5 → 1.0 Hz; support-foot penalty 3 → 8; hop height bonus 6 → 10; raised-foot landing 30 → 80; side practice biased to the weaker foot | Low hops at the faster rhythm; balance taps while standing on one foot |

## 5. S4 progress (gate results)

| Block | Stand L touch | Stand R touch | Hop L (flight / height) | Hop R (flight / height) | Passed |
|---|---|---|---|---|---|
| 18 | 3.8 % | 2.1 % | 0.15 / 10.4 cm | 0.28 / 5.3 cm | 8 / 12 |
| 21 | 3.9 % | **1.6 %** | 0.21 / 5.9 cm | **0.35 / 13.3 cm** | 10 / 12 |
| 23 | 3.9 % | **1.0 %** | 0.24 / 6.0 cm | **0.37 / 16.5 cm** | 10 / 12 |
| 25 | 2.8 % | **1.4 %** | 0.29 / 9.99 cm | **0.42 / 18.0 cm** | 10 / 12 |
| Limit | ≤ 2 % | ≤ 2 % | ≥ 0.25 / ≥ 10 cm | ≥ 0.25 / ≥ 10 cm | |
