# Project plan: Temporal context for robust bipedal locomotion

_As of 2026-12-17; status updated 2026-12-20. Presentation: **2027-01-11**._

## Summary

We propose a controlled experiment that tests whether giving a walking policy a short memory of
its recent observations makes it more robust to changes it cannot see directly: floor friction and
external pushes. The study builds on our existing gait-clock curriculum for the Unitree G1
humanoid (MuJoCo Playground / MJX, PPO). It compares three policies under identical training
budgets, each trained with five random seeds (three in the original plan), and evaluates them on four perturbation scenarios.
The work needs about 1–1.5 GPU-days on a single data-centre GPU and fits within the remaining 5–10
days before the presentation.

## Status update (2026-12-20)

- **Compute:** AWS `g5.2xlarge` (A10G 24 GB) in us-east-1. L40S had no capacity. One 49 M-step
  block takes about 45 min, and one (model, seed) job about 3 h including evaluation.
- **Base policy:** retrained. S1 passed at block 3, S2 at block 7, S3 at block 5 (2026-12-19).
- **Study:**
    - Started 2026-12-19; the sanity check passed (all three models start identical).
    - With the presentation on 2027-01-11, the study was extended from 3 to **5 seeds**: the first two
      seeds showed no clear M3 advantage, and more seeds make either conclusion firmer.
    - Expected to finish on 2026-12-21. Preliminary numbers: [TEMPORAL_STUDY.md](TEMPORAL_STUDY.md#results).
- **Evaluation fix:** the stage's random training pushes were active during evaluation. This was
  fixed before any fine-tuned model was evaluated, and the base evaluation is redone.
- **Demo-only extra:** `S3_style`, a short fine-tune for a less crouched, slower-cadence gait. It is
  used only for gait videos and is labelled as such. It never enters the M1/M2/M3 comparison.
  Imitation-based methods (AMP, motion capture) are future work.

## Background and current progress

The locomotion pipeline works end to end: a staged curriculum has already taught the G1 to stand,
walk, run and attempt single-leg hopping. The remaining gap is a research result rather than a
working robot.

- **Environment:** Unitree G1 humanoid in MuJoCo Playground on MJX (JAX), trained with Brax PPO
  and 8,192 parallel environments.
- **Reward:** a periodic gait-clock reward (`periodic_v3`) that shapes foot contact and swing
  phases.
- **Curriculum:** four gated stages. A stage advances only after the policy passes a fixed set of
  evaluation tests.
    - S1 (standing and slow walking): passed.
    - S2 (walking at higher speeds): passed.
    - S3 (walking and running with tight tracking): passed.
    - S4 (single-leg hopping): reached 10 of 12 gate tests.
- **Critic:** asymmetric actor-critic. The critic receives privileged simulator state, but not
  floor friction.
- **Tooling added for this study:** perturbation scenarios, history inputs, a study supervisor
  with resume support, analysis and plotting scripts, side-by-side video rendering, a keyboard
  teleoperation demo, and unit tests. All of it is on the `feature/temporal-study` branch.

The earlier checkpoints are no longer available, so the base policy (S1→S3) will be retrained
before the study starts.

## Research question and hypotheses

**Research question:** does a short history of past observations help a locomotion policy stay
upright and keep tracking its commanded velocity when the dynamics change in ways it cannot
observe directly?

The current policy sees one time step (106 values). From one frame it cannot tell whether it is
slipping because the floor is slippery or because it stepped badly, and it cannot tell that it has
just been pushed. A few past frames could let it infer these hidden conditions from how its joints
and body have been responding. In the literature this is called implicit system identification.

- **H1, robustness:** the history policy (M3) survives more often and recovers faster than the
  baseline (M1) on low friction, sudden friction changes and pushes.
- **H2, source of the gain:** any improvement comes from the information in the history, not from
  extra inputs or parameters. Therefore M3 outperforms a size-matched control with uninformative
  inputs (M2), and M2 performs about the same as M1.
- **H3, no forgetting:** fine-tuning for robustness does not degrade the skills learned in S1–S3
  under nominal conditions.

A null result, where history does not help, is also informative. It would suggest that one frame
plus the curriculum already gives enough robustness for this task.

## Methodology

All three policies start from the same S3 checkpoint, are fine-tuned with the same budget and
seeds, and are evaluated on the same fixed scenarios. Only the actor's input differs between them.

### Models

| Model | Actor input | Input size | Role |
|---|---|---|---|
| M1 | Current observation | 106 | Baseline |
| M2 | Current observation + 465 random N(0,1) values, redrawn every step | 571 | Capacity control: same architecture and parameter count as M3, but the extra inputs carry no information |
| M3 | Current observation + the previous 5 steps of proprioception (93 values per step) | 571 | Short-term memory |

All actors use the same 512-256-128 MLP. Each history frame contains the angular velocity, the
gravity vector, joint positions, joint velocities and the previous action.

### Fair initialisation

M2 and M3 are created from the S3 checkpoint by inserting the extra inputs with zero weights. At
the start of fine-tuning all three models therefore produce identical actions. A sanity check
confirms this before training begins.

### Robustness fine-tuning

Each model is fine-tuned for about 98 M environment steps (2 training blocks) on a robustness stage
(`configs/stages/periodic_v3_T_robust.json`) that keeps the S3 command mix and adds the following:

- floor friction sampled per episode from U(0.3, 1.2);
- a 50% chance of a friction switch at a random time during the episode;
- random pushes of 0.1–1.0 m/s.

The design is 3 models × 5 seeds, giving 15 training runs (originally 3 seeds, 9 runs). The discount factor is inherited from the
base checkpoint, so the critic's value scale does not change.

### Evaluation

Every policy is evaluated with deterministic, identical perturbations at three commanded speeds:
walk 0.5 m/s, walk 1.0 m/s and run 2.0 m/s.

| Scenario | Perturbation |
|---|---|
| Nominal | Friction 1.0, no push |
| Low friction | Friction 0.25. Never seen in training, so this tests generalisation |
| Friction switch | Friction drops from 1.0 to 0.3 at t = 5 s |
| Push | 1.0 m/s lateral push at t = 5 s |

The nominal S1–S3 gate tests are run again to measure retention (H3).

**Metrics** are reported as mean ± standard deviation over seeds:

- survival rate;
- velocity tracking error;
- recovery time, i.e. the time until the 1-second average tracking error returns below the gate
  threshold after a perturbation;
- the fraction of episodes that recover.

## Compute and timeline

The full study needs about 1–1.5 GPU-days on one data-centre GPU: an NVIDIA A100, or an L40S cloud
instance such as AWS `g6e.2xlarge` (see [AWS_SETUP.md](AWS_SETUP.md)). Every training run uses a
single GPU. Runs save their state after each block, so they can resume after an interruption.

| Phase | Days | Work | Est. GPU time |
|---|---|---|---|
| 1. Setup | 1 | Provision the GPU, install the environment, benchmark, run a smoke test | ~10 min |
| 2. Base policy | 1–3 | Retrain the curriculum S1→S3 | 7–13 h |
| 3. Study | 3–5 | 9 fine-tuning runs (2 blocks each) and about 220 evaluation runs | 12–14 h |
| 4. Analysis | 5–6 | Tables, plots, comparison videos, teleoperation demo | Minimal |
| 5. Optional | Remaining time | Continue to S4 for a hopping video; size-matched larger-MLP control (M2b) | As available |

The GPU estimates come from benchmarks on smaller GPUs and will be confirmed by the benchmark in
phase 1.

## Deliverables

1. **Results:** a table of every metric for M1, M2 and M3 in each scenario (mean ± std over 5
   seeds), plus bar charts with individual seeds shown.
2. **Curriculum figures:** learning curves, gate tests passed per training block, and gait
   statistics (flight time, foot clearance, contacts).
3. **Videos:** side-by-side clips of M1 and M3 under the same push and friction-switch conditions.
4. **Live demo:** keyboard teleoperation of the trained policy (speed, turning, gait mode, manual
   pushes). It runs on a laptop GPU.
5. **Code and documentation:** reproducible scripts, unit tests and a written study description
   ([TEMPORAL_STUDY.md](TEMPORAL_STUDY.md)).
6. **Presentation:** a 15-minute talk structured as problem, method, results, demo and
   limitations.

## Scope and limitations

The study tests one clear question with a fair comparison. It does not try to cover every possible
architecture.

- **Simulation only.** There is no transfer to a physical robot, which is beyond our time and
  hardware.
- **No learned history encoder (M4), LSTM or Transformer.** These architectures are natural next
  steps, but each would need its own tuning budget. Comparing them fairly would require more GPU
  time than we have.
- **Capacity control.** M2 controls capacity by adding uninformative inputs, which keeps the
  architecture identical to M3. A wider MLP (M2b, 768-384-192, with a parameter count matched to M3)
  will be added if GPU time remains.
- **Limited perturbation types.** Only friction and pushes are perturbed. Mass, motor strength and
  sensor latency are not varied.
- **Few seeds.** Five seeds per model give a reasonable estimate of variance but limited
  statistical power. Results will be reported with their spread, not as significance claims.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| GPU quota or availability is delayed | Request the cloud GPU quota immediately. Fall back to a smaller GPU (A10G) with 2 seeds instead of 3. |
| Base curriculum takes longer than planned to pass S3 | Training stops automatically once S3 passes. The patience and block limits cap the time spent. |
| Training pipeline fails on the new hardware | Run a short smoke test before any long job. Unit tests cover the new environment features. |
| Cloud instance is interrupted | Runs save their state after every block and resume from the last checkpoint. |
| M3 shows no improvement | Report it as a valid negative result. The controlled design still supports a clear conclusion. |
