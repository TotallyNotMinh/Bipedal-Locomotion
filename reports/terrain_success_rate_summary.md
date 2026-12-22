# Terrain Evaluation & Survival Rate Summary (M1 Multi-Skill)

## Current Data Status

Right now, there is **no separate success rate table for each individual terrain type** (`flat`, `gentle_slopes`, `rolling_hills`, `rough_terrain`, `steep_slopes_obstacles`) saved in either the local repository or Google Drive.

- **Google Drive logs** (`MyDrive/Bipedal-Locomotion/`) only record **combined evaluation metrics** across the full evaluation environment (such as `G1JoystickFlatTerrain` or `mixed_terrains` at difficulty `d = 0.45`), without splitting results by terrain category.
- **Repository checkpoints** (`assets/checkpoints/`) include the trained `m1_multiskill_terrains_d45_153m_seed42_params` checkpoint, but no standalone per-terrain benchmark script has been run to log isolated success rates for each terrain category yet.

## How the 20-Second Survival Rate Is Calculated

In MuJoCo Playground (`G1Joystick*` environments), each evaluation episode runs for up to **1,000 steps (20.0 seconds)** at `ctrl_dt = 0.02 s`. Falling triggers a termination penalty of `-100`. From `training_summary.json` and `metrics.jsonl`, the **20-second full-episode survival rate** is:

$$\text{20s Survival Rate (\%)} = 100 + \text{eval/episode\_reward/termination}$$

All four runs below share the same base setup: **Unitree G1 (29-DOF)**, **M1 Asymmetric PPO** (`[512, 256, 128]` policy and value networks, `107-D` actor state, `220-D` critic privileged state), `num_envs = 2048`, `seed = 42`, and 4-skill training (`walk_run`, `jump`, `hop_left`, `hop_right`).

## Verified Results from Google Drive Logs

| Training Run (Google Drive) | Environment / Terrain | Eval Checkpoint | Eval Reward | Avg Length (steps / sec) | Termination Penalty | 20s Survival Rate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| [m1_multiskill_v2_120m_seed42](https://drive.google.com/drive/folders/1QliZxgMR8mRUTNx2omy2JqPBKkySllEW) | `G1JoystickFlatTerrain` (flat, 4 skills) | Final (`120M`) | `+30.024` | `517.8` (`10.36 s`) | `-90.625` | **9.38%** |
| [m1_multiskill_v3_150m_seed42](https://drive.google.com/drive/folders/19oGjIP7ug7ft9bZdy5tjCZ9ZvfsbTtMg) | `G1JoystickFlatTerrain` (flat, 4 skills) | Final (`150M`) | `+53.917` | `499.6` (`9.99 s`) | `-82.813` | **17.19%** |
| [m1_multiskill_terrains_d45_seed42](https://drive.google.com/drive/folders/1yGcmBkYuQU6E0HLs30hUKOykeAHCTrM4) | `mixed_terrains` (`d = 0.45`, 4 skills) | Step `0` (zero-shot) | `+14.962` | `219.0` (`4.38 s`) | `-99.219` | **0.78%** |
| [m1_multiskill_terrains_d45_seed42](https://drive.google.com/drive/folders/1yGcmBkYuQU6E0HLs30hUKOykeAHCTrM4) | `mixed_terrains` (`d = 0.45`, 4 skills) | `32.44M` | `+33.660` | `399.7` (`7.99 s`) | `-92.188` | **7.81%** |
| [m1_multiskill_terrains_d45_seed42](https://drive.google.com/drive/folders/1yGcmBkYuQU6E0HLs30hUKOykeAHCTrM4) | `mixed_terrains` (`d = 0.45`, 4 skills) | `43.25M` (end of stage 1) | `+32.578` | `373.3` (`7.47 s`) | `-90.625` | **9.38%** |
| [m1_multiskill_terrains_d45_resumed_seed42](https://drive.google.com/drive/folders/1teA7goEU_ZifOTa0PMoS_5QfN5ZiQcgw) | `mixed_terrains` (`d = 0.45`, 4 skills) | Step `0` (resume) | `+31.873` | `351.1` (`7.02 s`) | `-94.531` | **5.47%** |
| [m1_multiskill_terrains_d45_resumed_seed42](https://drive.google.com/drive/folders/1teA7goEU_ZifOTa0PMoS_5QfN5ZiQcgw) | `mixed_terrains` (`d = 0.45`, 4 skills) | Peak survival (`78.64M`) | `+37.261` | `410.5` (`8.21 s`) | `-89.844` | **10.16%** |
| [m1_multiskill_terrains_d45_resumed_seed42](https://drive.google.com/drive/folders/1teA7goEU_ZifOTa0PMoS_5QfN5ZiQcgw) | `mixed_terrains` (`d = 0.45`, 4 skills) | Peak reward (`94.37M`) | `+38.629` | `400.1` (`8.00 s`) | `-92.969` | **7.03%** |
| [m1_multiskill_terrains_d45_resumed_seed42](https://drive.google.com/drive/folders/1teA7goEU_ZifOTa0PMoS_5QfN5ZiQcgw) | `mixed_terrains` (`d = 0.45`, 4 skills) | Final (`110.10M`) | `+27.115` | `333.0` (`6.66 s`) | `-91.406` | **8.59%** |

## Key Notes on Interpreting These Numbers

1. **Multi-skill mixing lowers the 20s survival rate:** On `mixed_terrains` (`d = 0.45`), evaluation randomly samples `walk_run` (55%), `jump` (20%), `hop_left` (12.5%), and `hop_right` (12.5%), resampling commands every 250 steps (5 seconds). Two-foot jumps and single-leg hops on uneven ground cause many more falls than walking or running alone.
2. **Survival oscillated in the second half of the A100 run:** During `m1_multiskill_terrains_d45_resumed_seed42` (total wall time `4,948.93 s`, ~82.5 min on NVIDIA A100-SXM4-40GB), performance peaked at `78.64M` steps (`10.16%` survival, `410.5` avg steps) and `94.37M` steps (`+38.629` reward), before dipping at the final `110.10M` checkpoint (`8.59%` survival, `+27.115` reward).
3. **Different definition from curriculum targets:** In `configs/terrain.yaml`, the 5 sequential terrain stages (`flat`, `gentle_slopes`, `rolling_hills`, `rough_terrain`, `steep_slopes_obstacles`) define stage mastery as:
   - `prerequisite_success_rate >= 90%` and `frontier_mastery_success_rate >= 90%`
   - `min_avg_distance >= 6.0 m`
   - `max_fall_rate <= 20%` (evaluated over a rolling window of 50 episodes per stage)
   
   These curriculum targets measure single-stage forward progress rather than surviving 20 full seconds of mixed jumping and hopping.

## Recommended Next Step

To get an accurate per-terrain success rate table:
1. Load `assets/checkpoints/m1_multiskill_terrains_d45_153m_seed42_params` (and optionally the peak checkpoints at `78.64M` / `94.37M` from Google Drive).
2. Run a dedicated evaluation script across each terrain category (`flat`, `gentle_slopes`, `rolling_hills`, `rough_terrain`, `steep_slopes_obstacles`), reporting **walk/run only** and **full 4-skill** success rates separately.
