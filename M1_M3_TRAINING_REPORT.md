# M1 and M3 Training Report

The 1.6 million-step Kaggle runs produced working checkpoints for M1 and M3. The three matched 160,000-step M1 pilots all fell in about one second. The 103-input Playground G1 actor had fewer foot-to-foot terminations and slightly lower forward tracking error than the 67-input control. It still ended every trial early. The next M1 experiment collects more transitions per PPO update on the same flat terrain.

## Work completed

- Set up the M1 Kaggle notebook to load the G1 meshes, reuse or install a compatible training runtime, verify both T4s, and train and evaluate M1 independently. The M3 comparison is optional. [M1 notebook](kaggle/m1-baseline.ipynb)
- Checked the imported M1 and M3 results. Both trained for 1.6 million environment steps on two T4s, with eight environments, training seed 42, learning rate `1e-4`, the same flat terrain, and the same ten evaluation seeds. Both checkpoints reproduced their saved probe actions on local reload. [M1 settings](results/m1_1p6m_env8_lr1e4/settings.json) · [M3 settings](results/m3_1p6m_env8_lr1e4/settings.json)
- Added `--diagnose-ppo` for M1 and ran it locally for 50 updates, or 8,000 environment steps. It logs KL before SGD and the fraction of sampled action components with magnitude at least 0.95 on every update. The diagnostic checkpoint passed reload, and 26 tests passed when the change was verified. [Diagnostic implementation](src/training/m3_pilot.py) · [Diagnostic data](results/m1_ppo_diagnostic_local/ppo_diagnostic.jsonl)

## What the runs show

The saved evaluations use deterministic actions. Mean duration is the mean episode length multiplied by the 0.02 s control period. Velocity error measures the difference between commanded and actual planar velocity. Each episode contributes its own mean tracking error, so a shorter episode can have lower error while still failing earlier.

| Policy | Mean duration | Mean velocity error | Mean return | Early terminations |
| --- | ---: | ---: | ---: | ---: |
| M1 initial, updated run | 1.064 s | 1.153 m/s | −3.76 | 10/10 |
| M1 trained, updated run | 0.964 s | 1.099 m/s | −2.75 | 10/10 |
| M3 initial | 1.068 s | 1.217 m/s | −3.66 | 10/10 |
| M3 trained | 1.028 s | 1.332 m/s | −9.81 | 10/10 |

[M1 initial evaluation](results/m1_1p6m_env8_lr1e4/initial_evaluation.json) · [M1 trained evaluation](results/m1_1p6m_env8_lr1e4/trained_evaluation.json) · [M3 initial evaluation](results/m3_1p6m_env8_lr1e4/initial_evaluation.json) · [M3 trained evaluation](results/m3_1p6m_env8_lr1e4/trained_evaluation.json)

The first M1 run averaged 0.812 s after training. The updated checkpoint reaches 0.964 s, short of its own initial policy's 1.064 s. In local replays, **all ten episodes from the updated M1 ended on foot-to-foot contact**. Only 0.2% of the deterministic action components had magnitude at least 0.95. The earlier M1 ended five episodes on foot-to-foot contact and five on torso inversion. The saved M3 ended all ten on torso inversion, including one with foot-to-foot contact. Some local episodes ended at different steps than in Kaggle.

A separate local check held lateral and turning commands at zero. With a stand-still command, M1 averaged 0.66 m/s forward over 1.02 s. With a 0.50 m/s forward command, it averaged 0.62 m/s over 1.00 s. Foot-to-foot contact ended all ten trials in each case. The positive mean under the stand-still command and the spread across seeds point to weak command tracking in both scenarios. [Fixed-command summary](results/m1_fixed_command_check/summary.json) · [Foot and velocity traces](results/m1_fixed_command_check/trajectories.csv)

## Why walking is still unreliable

**Observation normalization can change the policy before SGD.** The default fixed-rate Brax path collects a rollout using one set of observation statistics and refreshes them before computing the loss. The local pilot uses one minibatch and one SGD pass, so its pre-SGD KL compares the rollout and loss distributions at the same actor weights. KL started at **26.26**, fell to **0.028** by update 3, and reached **0.00031** at update 50. Near-limit action components fell from **12.5%** to **1.2%**. This local run used one RTX 2050 and JAX 0.12.1. [Brax 0.14.2 PPO source](https://github.com/google/brax/blob/v0.14.2/brax/training/agents/ppo/train.py) · [Diagnostic data](results/m1_ppo_diagnostic_local/ppo_diagnostic.jsonl)

**The updated M1 run has low mean KL and still falls.** The reported mean KL was **57.25** in the first M1 run, **0.00379** in the updated M1 run, and **74.01** in the saved M3 run. The updated M1 results folder contains a training summary. It has no per-update PPO trace or record of the normalization order. The recorded settings and package versions match the earlier runs. Preserve the Kaggle notebook and the trainer revision or patch so the lower-KL result can be reproduced. [M1 training metrics](results/m1_1p6m_env8_lr1e4/training.json) · [M3 training metrics](results/m3_1p6m_env8_lr1e4/training.json)

**The observation and rollout budget are two other candidates.** M1 sees 67 values and leaves out direct pelvis linear velocity and foot contacts. M3 adds five previous observation–action pairs for 547 inputs. At 50 Hz this covers 0.10 s and may help the actor infer how the robot responded to a recent action. It also adds 245,760 weights to the first layer. The pilot uses 160 transitions per PPO update for both models. Testing the upstream G1 actor inputs or collecting larger rollouts can help distinguish an observation limitation from a training limitation. [Actor observation code](src/training/m3_env.py) · [Playground G1 PPO configuration](https://github.com/google-deepmind/mujoco_playground/blob/0ce4c2b9589101d239cc833c92dd5f7c8da67b9e/rss2025/mujoco_playground/config/locomotion_params.py)

## Normalization comparison on Kaggle

**1. Confirm the trainer used for the updated M1 run.** Record the Kaggle notebook version, checkout commit, and any edits to Brax. If the updated run used the after-SGD change, keep it as a completed long-run result and move on to the flat-ground walking test below. If the normalization order is still unclear or needs a controlled comparison, open the notebook in a GPU T4 x2 session with `experiment = "upstream"` and run through **Set up the training environment**. Confirm it reports two T4s, then run the diagnostic command below in a separate cell.

```python
subprocess.run([
    training_python, "-u", "scripts/train_kaggle.py",
    "--model", "M1", "--num-envs", "8", "--seed", "42",
    "--num-timesteps", "160000", "--diagnose-ppo",
    "--output-dir", "results/m1_160k_normalizer_before_sgd",
], cwd=repo, env=env, check=True)
```

Keep `ppo_diagnostic.jsonl`, `trained_evaluation.json`, `training.json`, and the checkpoint. Inspect the full KL trace, especially after the first few updates.

**2. Compare normalization order if it is still unresolved.** The repository's diagnostic flag measures behavior using the selected trainer. The after-SGD variant requires the trainer implementation used in Kaggle or an equivalent change. Use the current actor and critic statistics to collect the rollout and compute the PPO loss. Apply the optimizer step, then update the observation statistics from the rollout for use on the next update. Keep the learning rate at `1e-4` so the comparison tests update order alone. Repeat the same 160,000-step run in `results/m1_160k_normalizer_after_sgd`. Use the same logging cadence and compare evaluation duration, early terminations, return, and velocity tracking.

| What you see | What to do |
| --- | --- |
| M1 stays upright longer and tracks the commands better | Run matched longer M1 trials and check whether the improvement holds across training seeds. |
| Pre-SGD KL drops but walking stays near one second | Compare the saved M1 observation runs and test a larger rollout batch on the same flat terrain. |
| The short run looks healthy but the 1.6M run fails | Keep logging throughout a longer matched run. Check when KL and near-limit actions rise relative to episode length. |

## M1 observation results

The 67-input control, 69-input velocity variant, and 103-input Playground variant each trained for 160,000 steps on two T4s with eight environments, seed 42, and matching PPO settings. The runs used identical heightfields and the same critic inputs. Each trained policy ended all ten episodes early in both fixed-command scenarios. The 103-input checkpoint reproduced its saved action on local reload with maximum absolute error of `5.03e-8`. [67-input results](results/m1_160k_control/fixed_command_evaluation.json) · [69-input results](results/m1_160k_velocity_obs/fixed_command_evaluation.json) · [103-input results](results/m1_160k_upstream_obs/fixed_command_evaluation.json)

| Actor | Target forward speed | Mean actual forward speed | Mean duration | Mean planar tracking error | Foot-to-foot terminations |
| --- | ---: | ---: | ---: | ---: | ---: |
| 67 inputs | 0.00 m/s | 0.520 m/s | 1.052 s | 1.021 m/s | 6/10 |
| 69 inputs | 0.00 m/s | 0.529 m/s | 1.026 s | 0.972 m/s | 10/10 |
| 103 inputs | 0.00 m/s | 0.557 m/s | 1.050 s | 1.012 m/s | 4/10 |
| 67 inputs | 0.50 m/s | 0.507 m/s | 1.052 s | 0.865 m/s | 7/10 |
| 69 inputs | 0.50 m/s | 0.543 m/s | 1.032 s | 0.827 m/s | 10/10 |
| 103 inputs | 0.50 m/s | 0.527 m/s | 1.034 s | 0.824 m/s | 6/10 |

The 103-input policy had the fewest foot-to-foot terminations. Its longest trial lasted 1.56 s. It averaged 0.557 m/s forward when told to stand and 0.527 m/s when told to walk, so the near-target walking average is weak evidence of command tracking. Its mean duration on sampled joystick commands fell from 1.108 s before training to 1.038 s after training. [Initial joystick evaluation](results/m1_160k_upstream_obs/initial_evaluation.json) · [Trained joystick evaluation](results/m1_160k_upstream_obs/trained_evaluation.json)

On local replay using the same ten seeds and saved terrain, torso inversion occurred at termination in six standing trials and five forward trials. One standing trial also had foot-to-foot contact. With zero actions, which hold the robot's default joint targets, the same simulations averaged about 0.53 m/s forward and still ended after about 1.07 s under either command. That comparison shows that the robot can drift at about the target walking speed during a fall. The local replay used an RTX 2050 and JAX 0.12.1.

Each run logged 1,000 PPO updates. Pre-SGD KL started at 26.68 for the 67-input control, 25.40 for the 69-input variant, and 13.32 for the 103-input variant. From update 11 onward, it stayed below 0.0016 in all three runs and ended near 0.00029. [67-input PPO trace](results/m1_160k_control/ppo_diagnostic.jsonl) · [69-input PPO trace](results/m1_160k_velocity_obs/ppo_diagnostic.jsonl) · [103-input PPO trace](results/m1_160k_upstream_obs/ppo_diagnostic.jsonl)

## Next M1 experiment and M3 validation

On Kaggle **GPU T4 x2**, open the M1 notebook with `experiment = "upstream"` and run through **Set up the training environment**. Run this command in a new cell using the same runtime as the saved M1 pilot. With 64 environments and a 20-step rollout, PPO sees 1,280 transitions per update, compared with 160 in the eight-environment pilot. The 1,280,000-step budget holds the number of updates at 1,000. Keep the actor, learning rate, terrain, command distribution, and seed from the 103-input pilot. [M1 notebook](kaggle/m1-baseline.ipynb)

```python
subprocess.run([
    training_python, "-u", "scripts/train_kaggle.py",
    "--model", "M1", "--num-envs", "64",
    "--seed", "42", "--num-timesteps", "1280000",
    "--actor-upstream", "--diagnose-ppo", "--fixed-command-eval",
    "--output-dir", "results/m1_1280k_upstream_obs_env64",
], cwd=repo, env=env, check=True)
```

Compare duration, completion, measured speed, and planar tracking error in `fixed_command_evaluation.json`. If the run improves, an eight-environment run at the same 1,280,000 steps can help assess how much of the difference comes from the extra experience. The walking gate is **at least 8 of 10 validation episodes surviving the 20 s horizon** in each scenario, with measured velocity close to its target. Reserve separate scenarios for final reporting.

Once M1 passes that gate, train **M3 with `--history-len 5`** using the same actor observation fields, PPO settings, normalization order, terrain, step budget, and diagnostic flag. Train the matched policies from fresh initialization. The command below applies if the 64-environment M1 run passes.

```python
subprocess.run([
    training_python, "-u", "scripts/train_kaggle.py",
    "--model", "M3", "--history-len", "5", "--num-envs", "64",
    "--seed", "42", "--num-timesteps", "1280000",
    "--actor-upstream", "--diagnose-ppo", "--fixed-command-eval",
    "--output-dir", "results/m3_1280k_upstream_obs_env64_k5",
], cwd=repo, env=env, check=True)
```

First verify that M3 can complete the same flat-ground walking test. Then compare M1 and M3 on the same pushes or traction changes. Measure recovery success, recovery time, and tracking error after each event. Check more than one training seed before drawing a conclusion about history. [Project evaluation plan](PLAN-1.md#phase-7--evaluation-and-statistical-analysis)
