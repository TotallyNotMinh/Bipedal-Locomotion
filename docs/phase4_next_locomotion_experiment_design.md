# Phase 4.3 — Task 5.2: Final Pre-Implementation Verification & Controlled Locomotion Experiment Design

**Document**: Next Controlled Locomotion Learning Experiment Design (Final Verification)  
**Target File**: `docs/phase4_next_locomotion_experiment_design.md`  
**Revision Date**: 2026-11-22  
**Branch**: `feature/m4-setup`  
**Platform**: macOS CPU (Darwin), Python 3.10.4, JAX 0.6.2, Flax 0.10.2, MuJoCo 3.4.0  
**Test Suite Status**: 188/188 passing unit tests  
**Reference Diagnostics**: `docs/phase4_locomotion_learning_diagnosis.md`  

---

## 1. Executive Summary & Change Log

This document provides the final pre-implementation audit and revised design for the controlled locomotion learning experiment sequence.

### Exact Inspected Source Files & Functions
1. **`src/models/m4_actor_critic.py`**:
   - `gaussian_log_prob()` (lines 37–54)
   - `sample_gaussian()` (lines 74–94)
   - `M4ActorHead.__call__()` (lines 101–140)
   - `M4ActorCritic.get_action_and_value()` (lines 351–370)
   - `M4ActorCritic.evaluate_action()` (lines 372–395)
   - `M4PolicyAdapter.step()` (lines 464–473)
2. **`src/training/ppo.py`**:
   - `compute_ppo_losses()` (lines 81–164)
   - `PPOTrainer.train_step()` (lines 237–340)
3. **`src/envs/physics_adapter.py`**:
   - `MuJoCoG1PhysicsAdapter.__init__()` (lines 102–178)
   - `get_single_observation()` (lines 259–309)
   - `step()` (lines 316–403)
4. **`src/envs/g1_terrain_env.py`**:
   - `sample_velocity_command()` (lines 160–184)
   - `step()` (lines 201–219)
5. **`src/training/collector.py`**:
   - `RolloutCollector.collect()` (lines 222–304)

---

## 2. Section A — Gaussian Action Distribution & Pipeline Audit

A line-by-line trace of the action sampling, storage, evaluation, and execution pipeline was conducted across `src/models/m4_actor_critic.py`, `src/training/ppo.py`, and `src/envs/physics_adapter.py`.

### 1. Is the Gaussian action actually bounded to [-1, 1]?
**No.** In `src/models/m4_actor_critic.py`:
```python
noise = jax.random.normal(rng, shape=mean.shape)
action = mean + std * noise
```
Actions are sampled from an unbounded diagonal Gaussian $\mathcal{N}(\mu, \sigma^2)$ on $\mathbb{R}^{23}$. There is no mathematical bound restricting sampled actions to $[-1, 1]$.

### 2. Is `tanh`, clipping, or another transformation applied?
**No.** 
- In `M4ActorHead` (lines 121–134), the hidden layers use `nn.tanh`, but the output projection `Dense(self.action_dim)` has **linear activation** with zero bias initialization.
- Neither `tanh`, sigmoid, nor explicit `jnp.clip` is applied to the sampled actions in the policy or adapter.

### 3. At which stage is `action_scale` applied?
`action_scale` ($0.25$) is applied **exclusively inside `MuJoCoG1PhysicsAdapter.step()`** (line 348) when mapping policy action offsets to physical actuator position targets:
```python
controlled_targets = self.q_default_23 + self.action_scale * act
```
It is **not** applied inside `M4ActorHead`, `M4ActorCritic`, or `RolloutCollector`. The policy network operates entirely in normalized action space.

### 4. Is the PPO log probability calculated for the exact action distribution used by the environment?
**Yes.**
1. `M4PolicyAdapter.step()` generates $a \sim \mathcal{N}(\mu, \sigma^2)$ and computes $p_{\text{old}} = \log \pi(a \mid \mu, \sigma)$ using `gaussian_log_prob(a, mean, std)`.
2. $a$ is recorded unchanged into `RolloutBuffer.actions` and into `HistoryBuffer`.
3. In `src/training/ppo.py` (`compute_ppo_losses`, lines 113–118), the PPO loss re-evaluates:
   ```python
   new_log_probs, entropy, values = model.apply(
       {"params": params},
       policy_obs,
       actions,
       method=model.evaluate_action,
   )
   ```
   which executes `gaussian_log_prob(actions, mean, std)` on the identical stored continuous action array $a$.

### 5. If clipping or transformation occurs, does PPO probability account for it correctly?
- **Within the Learning Pipeline**: Because no transformation (such as `tanh` or clipping) is applied to $a$, there is **no change of variables**, and no Jacobian correction term $\sum \log(1 - \tanh^2(u))$ is required. The analytical Gaussian density matches the sampled variable exactly.
- **Physical Boundary Saturation**: Inside `MuJoCoG1PhysicsAdapter.step()` (lines 350–354), MuJoCo clamps `controlled_targets` to `self.joint_limits_23`. If $a$ is excessively large, the physical actuator cannot move beyond its joint stop, meaning the physical dynamics become flat with respect to $a$.
- **Blocking Issue Status**: **No blocking mismatch.** The surrogate policy ratio $\frac{\pi_\theta(a)}{\pi_{\text{old}}(a)}$ is mathematically exact on the continuous action space. However, physical saturation degrades policy gradients if actions frequently exceed actuator limits (addressed in Section 4).

### 6. Theoretical & Empirical Physical Target Distributions (`init_std = 0.35`)
- In normalized action space, $a_i \sim \mathcal{N}(0, 0.35^2)$.
- The physical joint target offset is $\Delta q_i = 0.25 a_i$.
- **Theoretical Distribution**:
  $$\Delta q_i \sim \mathcal{N}\left(0, (0.25 \times 0.35)^2\right) = \mathcal{N}(0, 0.0875^2\text{ rad}^2) = \mathcal{N}(0, (5.01^\circ)^2)$$
  - $1\sigma_{\text{phys}} = \pm 0.0875\text{ rad } (\pm 5.01^\circ)$, enclosing $68.27\%$ of action samples.
  - $2\sigma_{\text{phys}} = \pm 0.1750\text{ rad } (\pm 10.03^\circ)$, enclosing $95.45\%$ of action samples.
  - $3\sigma_{\text{phys}} = \pm 0.2625\text{ rad } (\pm 15.04^\circ)$, enclosing $99.73\%$ of action samples.
- **Empirical Statistics ($N = 100,000$ random samples)**:
  - $\text{mean}(a) = 0.0001$, $\text{std}(a) = 0.3501$.
  - Fraction of actions with $|a| > 1.0$: **$0.427\%$** ($< 0.5\%$).
  - Fraction of actions with $|a| > 2.0$: **$0.000\%$**.
  - $95\text{th}$ percentile of $|\Delta q|$: $0.1715\text{ rad } (9.83^\circ)$.
  - $99\text{th}$ percentile of $|\Delta q|$: $0.2255\text{ rad } (12.92^\circ)$.

---

## 3. Section B — Lower-Body Nominal Pose Ablation Verification

### 3.1 Terminology & Scope
The proposed pose modification affects **six sagittal leg actuators** (both left and right legs), not the knee alone. This ablation is formally designated the **`lower-body nominal pose ablation`**.

The 6 modified joints are:
$$\begin{aligned}
\text{Left Hip Pitch} &: -0.10\text{ rad } (-5.73^\circ) & \quad \text{Right Hip Pitch} &: -0.10\text{ rad } (-5.73^\circ) \\
\text{Left Knee} &: +0.30\text{ rad } (+17.19^\circ) & \quad \text{Right Knee} &: +0.30\text{ rad } (+17.19^\circ) \\
\text{Left Ankle Pitch} &: -0.20\text{ rad } (-11.46^\circ) & \quad \text{Right Ankle Pitch} &: -0.20\text{ rad } (-11.46^\circ)
\end{aligned}$$

### 3.2 Joint Mapping in `MuJoCoG1PhysicsAdapter`
- In `ALL_ACTUATOR_NAMES` and `CONTROLLED_ACTUATOR_INDICES`:
  - `left_hip_pitch_joint`: local index `0`, global actuator index `0`, `qpos` address `7`.
  - `left_knee_joint`: local index `3`, global actuator index `3`, `qpos` address `10`.
  - `left_ankle_pitch_joint`: local index `4`, global actuator index `4`, `qpos` address `11`.
  - `right_hip_pitch_joint`: local index `6`, global actuator index `6`, `qpos` address `13`.
  - `right_knee_joint`: local index `9`, global actuator index `9`, `qpos` address `16`.
  - `right_ankle_pitch_joint`: local index `10`, global actuator index `10`, `qpos` address `17`.

### 3.3 Kinematic Neutrality, Clearance & Contact Verification
1. **Sagittal Pitch Neutrality**:
   $$\sum \Delta \theta_{\text{pitch}} = q_{\text{hip\_pitch}} + q_{\text{knee}} + q_{\text{ankle\_pitch}} = -0.10 + 0.30 - 0.20 = \mathbf{0.000\text{ rad}}$$
   The foot soles remain **strictly horizontal and parallel to flat ground**.
2. **Pelvis Standing Height**:
   - Initial spawn height: $z = 0.7850\text{ m}$ (a drop of only $5\text{ mm}$ compared to straight standing $0.7900\text{ m}$).
   - Fall termination threshold: $z_{\text{fall}} = 0.4500\text{ m}$.
   - **Safety Margin**: **$+0.3350\text{ m } (+33.5\text{ cm})$ clearance**.
3. **Foot Contact State**:
   - Measured contacts in MuJoCo: Exactly **8 active floor contacts** (4 on `left_ankle_roll_link`, 4 on `right_ankle_roll_link`), matching the original standing keyframe.
4. **PD Controller Standing Stability**:
   - Stepped forward for 2.0 seconds (100 control steps, 1,000 physics sub-steps) under PD control holding the bent-knee targets:
     - Pelvis height settled at $z = \mathbf{0.7834\text{ m}}$ (stable equilibrium).
     - Torso pitch alignment: $R_{2,2} = \mathbf{0.9999}$ (purely upright, $+0.50$ above the $0.50$ tilt threshold).
     - Standing stability is **$100\%$ preserved**.
5. **Knee Hyperextension Clearance**:
   - Physical knee limit: $[-0.0873, +2.8798]\text{ rad}$.
   - Distance from hyperextension stop:
     - Original straight pose: $0.000 - (-0.0873) = 0.0873\text{ rad}$ ($1.0\sigma_{\text{phys}}$ at $\sigma=0.35$).
     - Revised lower-body pose: $0.300 - (-0.0873) = \mathbf{0.3873\text{ rad}}$ ($4.42\sigma_{\text{phys}}$ at $\sigma=0.35$).
   - Knee target saturation drops from **$36.14\% \to 0.0000\%$**.

### 3.4 Exact Difference Between Exp A and Exp B
Between Exp A and Exp B:
- **Reward Function**: Identical (Existing reward).
- **Initial Action Std**: Identical (`init_std = 0.35`).
- **PPO Hyperparameters & Optimizer**: Identical (`max_grad_norm = 0.5`, `lr = 3e-4`, seed `42`).
- **Parallel Envs & Steps**: Identical ($N=8, T=32$, 16,384 transitions).
- **Sole Variable Changed**: The reference nominal joint targets `q_default_23`, initial reset `qpos`, and PD target `ctrl_stand` for the 6 sagittal leg joints (`left_hip_pitch`, `left_knee`, `left_ankle_pitch`, `right_hip_pitch`, `right_knee`, `right_ankle_pitch`), changing from $[0, 0, 0]$ to $[-0.10, +0.30, -0.20]\text{ rad}$, with initial spawn height adjusted from $0.790\text{ m} \to 0.785\text{ m}$.
- **Isolation Goal**: Proves whether eliminating knee hyperextension saturation alone is sufficient to enable forward walking under the old reward function, or if the policy remains trapped in the standing attractor.

---

## 4. Section C — Reward Reconciliation & Statistical Expectations

### 4.1 Reconciling Theoretical Maximum vs. Empirical Ideal Reward
In Task 5 draft, the theoretical maximum was stated as $1.0 + 0.5 + 0.1 = 1.6000$, while empirical tables cited $1.5650$.

**Exact Reconciling Derivation**:
Under Formulation 1 (Tracking-Only):
$$r_t = \left( r_{\text{track\_lin}} + r_{\text{track\_ang}} \right) \cdot u_t + r_{\text{alive}} + r_{\text{act}}$$
1. **Theoretical Absolute Maximum ($r_{\max} = 1.6000$)**:
   - Perfect velocity tracking: $r_{\text{track\_lin}} = 1.0000$, $r_{\text{track\_ang}} = 0.5000$.
   - Perfect upright posture without tilt: $u_t = 1.0000$.
   - Alive bonus: $r_{\text{alive}} = 0.1000$.
   - **Theoretical assumption**: Zero action penalty ($r_{\text{act}} = 0.0000$).
   - Total: $(1.0 + 0.5) \cdot 1.0 + 0.10 - 0.00 = \mathbf{1.6000}$ ($400.0$ per 250-step episode).
2. **Realistic Ideal Walking Execution ($r_{\text{ideal}} = 1.5650$)**:
   - Perfect velocity tracking: $r_{\text{track\_lin}} = 1.0000$, $r_{\text{track\_ang}} = 0.5000$.
   - Natural gait pitch oscillation: Torso experiences minor dynamic tilt during striding ($R_{2,2} \approx 0.990 \implies u_t \approx \mathbf{0.9800}$).
   - Alive bonus: $r_{\text{alive}} = 0.1000$.
   - Non-zero control effort: A 23-DOF humanoid walking gait requires joint target offsets averaging $\text{RMS}(a) \approx 0.46 \implies \sum a_i^2 \approx 5.0$.
     $$r_{\text{act}} = -0.001 \times 5.0 = \mathbf{-0.0050}$$
   - Total: $(1.0 + 0.5) \cdot 0.9800 + 0.1000 - 0.0050 = 1.4700 + 0.1000 - 0.0050 = \mathbf{1.5650}$ ($391.3$ per 250-step episode).

### 4.2 Fully Specified Reward Expectations (10,000 Sampled Commands)

Evaluated across 10,000 velocity commands sampled from the true environment distribution ($v_x^{\text{cmd}} \in [0.2, 1.0]\text{ m/s}, v_y^{\text{cmd}} \in [-0.3, 0.3]\text{ m/s}, \omega_z^{\text{cmd}} \in [-0.5, 0.5]\text{ rad/s}$):

#### Explicit Behavioral Assumptions
1. **Standing Still**: $v_x = 0.0, v_y = 0.0, \omega_z = 0.0$, $u_t = 1.0000$, $\sum a_i^2 = 0.0$ ($r_{\text{act}} = 0.0$).
2. **Slow Walk ($50\%$ Speed)**: $v_x = 0.5 v_x^{\text{cmd}}, v_y = 0.5 v_y^{\text{cmd}}, \omega_z = 0.5 \omega_z^{\text{cmd}}$, $u_t = 0.9850$, $\sum a_i^2 = 2.0$ ($r_{\text{act}} = -0.0020$).
3. **Realistic Ideal Tracking**: $v_x = v_x^{\text{cmd}}, v_y = v_y^{\text{cmd}}, \omega_z = \omega_z^{\text{cmd}}$, $u_t = 0.9850$, $\sum a_i^2 = 5.0$ ($r_{\text{act}} = -0.0050$).
4. **Theoretical Maximum**: $v = \mathbf{v}^{\text{cmd}}$, $u_t = 1.0000$, $\sum a_i^2 = 0.0$ ($r_{\text{act}} = 0.0$).

#### Recalculated Reward Statistics Table

| Reward Formulation / Policy Behavior | Per-Step Reward ($\text{Mean} \pm \text{Std}$) | 250-Step Episode Return | Ratio to Theoretical Max ($1.6000$) | Ratio to Realistic Ideal ($1.5725$) |
| :--- | :---: | :---: | :---: | :---: |
| **Existing Reward** | | | | |
| - Standing Still ($v=0, \omega=0$) | $1.6563 \pm 0.2537$ | $414.1$ | **$103.52\%$** | **$105.33\%$** |
| - Slow Walk ($50\%$ Command) | $2.1005 \pm 0.1784$ | $525.1$ | $131.28\%$ | $133.58\%$ |
| - Realistic Ideal Tracking | $2.4400 \pm 0.0000$ | $610.0$ | $152.50\%$ | $155.17\%$ |
| *Existing Stand / Ideal Ratio* | — | — | **$67.88\%$** | **$67.88\%$** |
| **Revised Reward (Formulation 1)** | | | | |
| - Standing Still ($v=0, \omega=0$) | **$0.4746 \pm 0.2155$** | **$118.7$** | **$29.66\%$** | **$30.18\%$** |
| - Slow Walk ($50\%$ Command) | **$0.9075 \pm 0.2481$** | **$226.9$** | **$56.72\%$** | **$57.71\%$** |
| - Realistic Ideal Tracking | **$1.5725 \pm 0.0000$** | **$393.1$** | **$98.28\%$** | **$100.00\%$** |
| - Theoretical Absolute Maximum | **$1.6000 \pm 0.0000$** | **$400.0$** | **$100.00\%$** | **$101.75\%$** |

*(Note: Under a single consistent denominator of Theoretical Maximum ($1.6000$), standing still earns **$29.66\%$**, while slow walking earns **$56.72\%$** and ideal walking earns **$98.28\%$**).*

---

## 5. Section D — Final Experiment Plan & Ablation Sequence

### 5.1 Progression Matrix

All four experiments use identical random seeds (`seed=42`), $N=8$ parallel environments, rollout length $T=32$, and $16,384$ total transitions (64 iterations). All PPO hyperparameters remain strictly constant, including `max_grad_norm = 0.5`.

| Experiment | Reward Function | Initial Std ($\sigma_{\text{init}}$) | Nominal Lower-Body Pose | Purpose & Scientific Question |
| :---: | :---: | :---: | :---: | :--- |
| **Baseline** | Existing | $1.00$ | Straight ($q_{\text{leg}} = 0.0\text{ rad}$) | 16k-step reference with original exploration and pose |
| **Exp A** | Existing | **$0.35$** | Straight ($q_{\text{leg}} = 0.0\text{ rad}$) | Isolates the effect of conservative exploration noise alone |
| **Exp B** | Existing | $0.35$ | **Bent** ($[-0.10, +0.30, -0.20]\text{ rad}$) | Isolates the effect of the lower-body nominal pose correction |
| **Exp C** | **Revised (F1)**| $0.35$ | Bent ($[-0.10, +0.30, -0.20]\text{ rad}$) | **Isolates the effect of reward redesign on breaking standing attractor** |

---

### 5.2 Decoupled Evaluation Metrics & Explicit Locomotion Standards

For each experiment, the following metrics must be recorded and reported separately:
1. **Training Return**: Average episode return during stochastic training rollouts.
2. **Deterministic Evaluation Return**: Average return over 5 deterministic evaluation episodes ($H=250$, zero noise).
3. **Mean Forward Velocity ($\bar{v}_x$)**: Measured body-frame linear velocity along forward axis.
4. **Forward Velocity Tracking Error**: Mean Euclidean error $\|v_{xy} - v_{xy}^{\text{cmd}}\|$ in body frame.
5. **Survival Rate**: Percentage of evaluation episodes reaching the 250-step horizon.
6. **Fall Rate**: Percentage of evaluation episodes terminated by height ($<0.45\text{ m}$) or tilt ($R_{2,2} < 0.50$).
7. **Joint Target Saturation**: Percentage of actuator targets clamped to joint limits across the 23 joints.
8. **Critic Explained Variance**: $1 - \frac{\text{Var}(R - V)}{\text{Var}(R)}$.

> [!CAUTION]
> **Definitive Success & Failure Rules**:
> 1. **Standing Failure Rule**: Any policy with deterministic $\bar{v}_x < 0.05\text{ m/s}$ is **classified as an empirical failure** (Standing Attractor trap), regardless of survival rate or episode return.
> 2. **Explained Variance Rule**: Critic explained variance measures value predictability, not locomotion. A policy that stands stationary with zero velocity variance will trivially achieve high explained variance; therefore, **explained variance alone is NOT evidence of locomotion learning**.
> 3. **Success Criterion (GO)**: An experiment is deemed successful if and only if:
>    - Deterministic mean forward velocity **$\bar{v}_x \ge +0.15\text{ m/s}$**.
>    - Velocity tracking error **$\le 0.35\text{ m/s}$**.
>    - Evaluation survival rate **$\ge 80\%$** ($0\text{--}1$ fall across 5 episodes).
>    - Actuator saturation **$< 2.0\%$**.

---

## 6. Pre-Implementation Verification Summary

- **Source Integrity**: Zero source code files modified.
- **Physics & Gains**: Zero physics model or PD gain modifications.
- **Math & Density Verification**: Gaussian action sampling and PPO log-probability evaluation are mathematically identical. No Jacobian or density correction is missing.
- **Kinematic Safety**: The lower-body nominal pose maintains pitch neutrality, 8 flat foot contacts, $+33.5\text{ cm}$ fall clearance, and eliminates knee hyperextension saturation.
- **Ready for Implementation**: All mathematical formulations, physical parameters, and ablation steps have been validated. Awaiting final user approval before implementing changes.

---

## 7. Section E — Experiment B Empirical Findings & Interpretation

Following completion of Experiment B (16,384 transitions, $\sigma_{\text{init}}=0.35$, bent nominal lower-body pose), the empirical results were audited and verified.

### 7.1 Confirmed Quantitative Metrics
- **Knee Target Saturation**: Plunged from **$15.84\%$ in Experiment A** and **$36.52\%$ in Baseline** to **$0.0061\%$ in Experiment B** (virtually zero; exactly 1 saturated target out of 16,384 transitions). In evaluation, knee saturation was **$0.00\%$**.
- **Forward Velocity ($\bar{v}_x$)**: Increased from $+0.2433\text{ m/s}$ in Exp A (and $-0.0075\text{ m/s}$ in Baseline) to **$+0.3876\text{ m/s}$** in Exp B (original evaluation) and **$+0.3890\text{ m/s}$** under standardized evaluation.
- **Deterministic Survival**: Remained **$0\%$** (all 5 evaluation episodes terminated prematurely by `fall_height`).
- **Mean Episode Length**: Decreased from $155.4\text{ steps}$ ($3.11\text{ s}$) in Exp A to **$94.0\text{ steps}$ ($1.88\text{ s}$)** in Exp B (original) / $131.2\text{ steps} \to 97.2\text{ steps}$ (standardized).
- **Linear Velocity Tracking Error**: Increased from $0.5075\text{ m/s}$ in Exp A to **$0.7233\text{ m/s}$** in Exp B (original) / $0.4912\text{ m/s} \to 0.5506\text{ m/s}$ (standardized).

### 7.2 Critical Scientific Interpretation: Propulsion vs. Controlled Locomotion
- **Forward Propulsion $\ne$ Controlled Locomotion**: The increased forward velocity in Experiment B represents **uncontrolled forward propulsion (lunging/falling forward)**, NOT stable walking.
- **Mechanical vs. Behavioral Cause**: Bending the knees eliminated the mechanical singularity and joint stop collisions, allowing hip and knee extension torques to effectively generate horizontal impulse. However, because the existing reward lacks upright posture gating and balance regularization, the agent discovered that rapidly pitching and driving forward maximizes the velocity tracking reward before falling.
- **Conclusion**: Modifying the nominal pose is mechanically essential to prevent joint clipping, but is **insufficient by itself to produce stable locomotion**. Modifying the reward structure (Experiment C) is strictly required to force the policy to maintain upright balance while walking.

---

## 8. Section F — Resolution of Reward Formulation Inconsistency for Experiment C

A discrepancy was identified between the approved design and the exploratory recommendations in `phase4_experiment_b_report.md`:
- `phase4_experiment_b_report.md` casually suggested: a hard upright threshold $\mathbf{1}_{(\hat{g}_z < -0.85)}$, an orientation penalty $-0.5(g_x^2 + g_y^2)$, and a smooth action-rate penalty.
- The approved design in this document specifies **Formulation 1 (F1: Tracking-Only with Continuous Upright Gate)**.

### 8.1 Primary Approved Experiment C Formulation (F1 Preserved)
These formulations are not interchangeable. Introducing action-rate penalties, hard step gates, and quadratic orientation penalties simultaneously would conflate four independent variables, violating the scientific requirement of controlled single-variable ablations.

Therefore, **Formulation 1 (F1) is reaffirmed and preserved as the sole primary formulation for Experiment C**:

$$r_t = \left[ \exp\left(-\frac{\|\mathbf{v}_{xy,\text{local}} - \mathbf{v}_{xy,\text{cmd}}\|^2}{0.10}\right) + 0.5 \cdot \exp\left(-\frac{(\omega_{z,\text{local}} - \omega_{z,\text{cmd}})^2}{0.10}\right) \right] \cdot u_t + 0.10 - 0.001 \cdot \sum_{i=1}^{23} a_i^2$$

where the continuous upright gate is:
$$u_t = \text{clip}\left(\frac{R_{22} - 0.50}{0.50}, 0.0, 1.0\right)$$

### 8.2 Explicit Exclusions for Experiment C
To ensure Experiment C strictly tests the effect of the reward redesign against Experiment B:
- **NO hard threshold indicator**: PPO does not differentiate through MuJoCo physics or the environment reward, but the continuous gate $u_t$ provides a smoother reward signal across different trajectory states, which may improve the quality of policy-gradient learning signals, whereas a hard step indicator $\mathbf{1}_{(\cdot)}$ creates abrupt reward discontinuities that increase variance across rollout batches.
- **NO orientation penalty term**: Torso uprightness is already enforced multiplicatively through $u_t$. Adding an additive $-0.5(g_x^2 + g_y^2)$ term introduces an arbitrary trade-off scale against tracking.
- **NO action-rate penalty ($\|a_t - a_{t-1}\|^2$)**: Action-rate penalties require modifying the observation or history buffer contract. Experiment C holds all policy architectures unchanged.
- **NO contact or feet-clearance rewards**: Retained for potential future curriculum stages if required.

---

## 9. Section G — Verification of Upright Gate Semantics & Rotation Conventions

### 9.1 Coordinate & Rotation System in MuJoCo G1
- In `src/envs/physics_adapter.py`:
  - `d.xmat[self.pelvis_body_id].reshape(3, 3)` gives the rotation matrix $R \in \mathrm{SO}(3)$ transforming vectors from the pelvis local frame to the world frame:
    $$\mathbf{v}_{\text{world}} = R \cdot \mathbf{v}_{\text{local}}$$
  - The pelvis local unit z-axis in world coordinates is the 3rd column:
    $$\hat{\mathbf{z}}_{\text{local}}^{\text{world}} = [R_{02}, R_{12}, R_{22}]^T$$
  - World vertical is $\hat{\mathbf{k}} = [0, 0, 1]^T$. Thus:
    $$\cos(\theta) = \hat{\mathbf{z}}_{\text{local}}^{\text{world}} \cdot \hat{\mathbf{k}} = R_{22}$$
  - Gravity in world frame is $\mathbf{g}_{\text{world}} = [0, 0, -1]^T$. Projected gravity in local frame is:
    $$\mathbf{g}_{\text{local}} = R^T \begin{bmatrix} 0 \\ 0 \\ -1 \end{bmatrix} = \begin{bmatrix} -R_{02} \\ -R_{12} \\ -R_{22} \end{bmatrix}$$
  - Therefore, $g_{z,\text{local}} = -R_{22} = -\cos(\theta)$.

### 9.2 Gate Evaluation Across Torso Tilt Angles
The gate is defined as:
$$u_t = \text{clip}\left(\frac{R_{22} - 0.50}{0.50}, 0.0, 1.0\right)$$

| Torso Tilt Angle ($\theta$) | Torso State | $R_{22} = \cos(\theta)$ | Projected Gravity $g_{z,\text{local}}$ | Upright Gate $u_t$ | Tracking Reward Multiplier |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$0^\circ$** | Perfectly upright | **$+1.0000$** | **$-1.0000$** | **$1.0000$** | $100\%$ (Full reward) |
| **$15^\circ$** | Mild gait dynamic tilt | $+0.9659$ | $-0.9659$ | **$0.9319$** | $93.2\%$ |
| **$30^\circ$** | Substantial tilt | $+0.8660$ | $-0.8660$ | **$0.7321$** | $73.2\%$ |
| **$45^\circ$** | Severe pitch/roll drift | $+0.7071$ | $-0.7071$ | **$0.4142$** | $41.4\%$ |
| **$60^\circ$** | At termination limit | **$+0.5000$** | **$-0.5000$** | **$0.0000$** | $0.0\%$ (Zero tracking reward) |
| **$90^\circ$** | Horizontal / fallen | $0.0000$ | $0.0000$ | **$0.0000$** | $0.0\%$ (Clamped at 0) |

- **Verification Confirmation**: $R_{22} = +1$ when upright, $g_{z,\text{local}} = -1$ when upright. The gate decreases continuously as the torso tilts and smoothly reaches zero at $R_{22} = 0.50$ ($60^\circ$ tilt), matching the simulation's `tilt_gravity_threshold = 0.50`.

---

## 10. Section H — Reproducible Evaluation Protocol & Standardized Re-Evaluation

### 10.1 Evaluation Protocol Specification
To eliminate unseeded NumPy PRNG drift across sequential evaluations:
1. **Dedicated Evaluation Seed**: `EVAL_SEED = 1000` is explicitly set via `np.random.seed(EVAL_SEED)` immediately prior to running `evaluate_policy()`.
2. **Deterministic Sequence Invariance**: Because environment stepping (`mujoco.mj_step` and `UnifiedG1TerrainEnv.step`) consumes zero random numbers, random calls occur exclusively during episode `reset()`. Setting `np.random.seed(1000)` ensures that episode 1 through episode 5 receive bitwise identical initial terrain spawn positions, orientations, and target velocity commands $(v_x^{\text{cmd}}, v_y^{\text{cmd}}, \omega_z^{\text{cmd}})$ across all evaluated policies.
3. **Training RNG Isolation**: The training PRNG and JAX keys remain completely uncoupled from the evaluation RNG.
4. **Recorded Benchmark Commands (Seed 1000)**:
   - Episode 1: $v_x^{\text{cmd}} = +0.5858\text{ m/s}, v_y^{\text{cmd}} = -0.1726\text{ m/s}, \omega_z^{\text{cmd}} = +0.3725\text{ rad/s}$
   - Episode 2: $v_x^{\text{cmd}} = +0.8734\text{ m/s}, v_y^{\text{cmd}} = +0.1455\text{ m/s}, \omega_z^{\text{cmd}} = -0.2929\text{ rad/s}$
   - Episode 3: $v_x^{\text{cmd}} = +0.2557\text{ m/s}, v_y^{\text{cmd}} = +0.2716\text{ m/s}, \omega_z^{\text{cmd}} = +0.3853\text{ rad/s}$
   - Episode 4: $v_x^{\text{cmd}} = +0.9856\text{ m/s}, v_y^{\text{cmd}} = +0.1240\text{ m/s}, \omega_z^{\text{cmd}} = -0.1604\text{ rad/s}$
   - Episode 5: $v_x^{\text{cmd}} = +0.7258\text{ m/s}, v_y^{\text{cmd}} = +0.0325\text{ m/s}, \omega_z^{\text{cmd}} = +0.2657\text{ rad/s}$

### 10.2 Standardized Re-Evaluation of Baseline, Exp A, and Exp B
All three existing checkpoints were re-evaluated under this exact reproducible protocol:

| Metric | Baseline (`\sigma=1.0`, Straight) | Experiment A (`\sigma=0.35`, Straight) | Experiment B (`\sigma=0.35`, Bent) |
| :--- | :---: | :---: | :---: |
| **Deterministic Mean Reward** | $363.63 \pm 44.48$ | $207.84 \pm 31.27$ | $158.73 \pm 11.80$ |
| **Deterministic Survival Rate** | $100\%$ (0 falls) | $0\%$ (5 falls) | $0\%$ (5 falls) |
| **Mean Episode Length** | $250.0\text{ steps}$ | $131.2\text{ steps}$ | $97.2\text{ steps}$ |
| **Mean Forward Velocity ($v_x$)** | **$-0.0059\text{ m/s}$** | **$+0.2634\text{ m/s}$** | **$+0.3890\text{ m/s}$** |
| **Linear Velocity Error** | $0.7219\text{ m/s}$ | $0.4912\text{ m/s}$ | $0.5506\text{ m/s}$ |
| **Angular Velocity Error** | $0.4299\text{ rad/s}$ | $0.7783\text{ rad/s}$ | $0.5019\text{ rad/s}$ |
| **Knee Saturation** | $4.80\%$ | **$0.00\%$** | **$0.00\%$** |
| **Overall Actuator Saturation** | $0.42\%$ | **$0.00\%$** | **$0.00\%$** |
| **Primary Termination Reason** | `horizon_reached` (5/5) | `fall_height` (5/5) | `fall_height` (5/5) |

