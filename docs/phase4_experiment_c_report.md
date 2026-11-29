# Phase 4.3 — Task 9: Experiment C Technical Report

**Document**: Experiment C Empirical Report & 4-Way Comparison (Baseline vs. Experiment A vs. Experiment B vs. Experiment C)  
**Deliverable File**: `docs/phase4_experiment_c_report.md`  
**Execution Date**: 2026-11-23  
**Branch**: `feature/m4-setup`  
**Platform**: macOS CPU (Darwin), Python 3.10.4, JAX 0.6.2, Flax 0.10.2, MuJoCo 3.4.0  
**Reference Design**: `docs/phase4_next_locomotion_experiment_design.md`  
**Implementation Blueprint**: `docs/phase4_experiment_c_implementation_plan.md`  

---

## 1. Executive Summary

We executed **Experiment C** to evaluate whether **Formulation 1 (F1: Tracking-Only with Continuous Upright Gate)** breaks the standing attractor and enforces torso balance during locomotion. Experiment C isolated the reward formulation while holding all other physical, architectural, and PPO parameters identical to Experiment B.

### Controlled Ablation Progression
1. **Baseline**: Straight nominal pose ($q_{\text{knee}} = 0.0$), $\sigma_{\text{init}} = 1.0$, existing unconstrained reward.
2. **Experiment A**: Straight nominal pose ($q_{\text{knee}} = 0.0$), **$\sigma_{\text{init}} = 0.35$**, existing unconstrained reward.
3. **Experiment B**: **Bent nominal pose** ($q_{\text{knee}} = +0.30$), $\sigma_{\text{init}} = 0.35$, existing unconstrained reward.
4. **Experiment C**: Bent nominal pose ($q_{\text{knee}} = +0.30$), $\sigma_{\text{init}} = 0.35$, **Formulation 1 (F1) continuous upright gated reward**.

### Key Empirical Findings
- **Highest Forward Velocity in Benchmark**: Deterministic forward velocity reached **$\bar{v}_x = +0.4884\text{ m/s}$**, compared to $+0.3890\text{ m/s}$ in B, $+0.2634\text{ m/s}$ in A, and $-0.0059\text{ m/s}$ (stationary) in Baseline. Across all 5 evaluation episodes, forward velocity was uniformly high ($0.458$ to $0.507\text{ m/s}$).
- **Best Velocity Tracking Fidelity**: Linear velocity tracking error dropped to **$0.4633\text{ m/s}$** (a $15.9\%$ improvement over Experiment B's $0.5506\text{ m/s}$), driven by the sharper tracking kernel bandwidth ($\sigma_v^2 = 0.10$).
- **Dramatic PPO Optimization Conditioning**: Pre-clip gradient norms dropped by **$84.3\%$** (from $171.74$ in B to **$26.96$ in C**), and training rollout falls reached an all-time low of **$193\text{ falls}$** (down from $357$ in Baseline).
- **Persistent Forward Fall Collapse**: Despite upright gating, deterministic evaluation survival remained at **$0\%$**, with an average episode length of **$79.4\text{ steps}$ ($1.59\text{ seconds}$)**.
- **Physical Trajectory Invariance**: Across Experiments A, B, and C, the robot traversed nearly identical physical forward distance before falling:
  - Exp A: $0.2634\text{ m/s} \times 2.624\text{ s} = \mathbf{0.691\text{ m}}$
  - Exp B: $0.3890\text{ m/s} \times 1.944\text{ s} = \mathbf{0.756\text{ m}}$
  - Exp C: $0.4884\text{ m/s} \times 1.588\text{ s} = \mathbf{0.776\text{ m}}$
  Because Experiment C propelled forward $25.5\%$ faster than B, it reached the unrecoverable pitch boundary in fewer timesteps.

---

## 2. Exact Implementation Details

### 2.1 Formulation 1 (F1) Reward Function
The environment computes the reward on each 50 Hz control step in `src/envs/physics_adapter.py`:

$$r_t = \left[ \exp\left(-\frac{\|\mathbf{v}_{xy,\text{local}} - \mathbf{v}_{xy,\text{cmd}}\|^2}{0.10}\right) + 0.5 \cdot \exp\left(-\frac{(\omega_{z,\text{local}} - \omega_{z,\text{cmd}})^2}{0.10}\right) \right] \cdot u_t + 0.10 - 0.001 \cdot \sum_{i=1}^{23} a_i^2$$

where the continuous upright gate is:
$$u_t = \text{clip}\left(\frac{R_{22} - 0.50}{0.50}, 0.0, 1.0\right)$$

- $R_{22}$ is extracted directly from the pelvis body rotation matrix `float(d.xmat[self.pelvis_body_id].reshape(3, 3)[2, 2])`.
- When upright ($R_{22} = +1.0$), $u_t = 1.0$.
- When torso tilts to $60^\circ$ ($R_{22} = 0.50$), $u_t = 0.0$.
- Linear tracking kernel bandwidth: $\sigma_v^2 = 0.10$.
- Angular tracking kernel bandwidth: $\sigma_\omega^2 = 0.10$ (weight $0.5$).
- Alive bonus: $0.10$ (if not terminated).
- Action penalty: $-0.001 \sum a_i^2$.

### 2.2 Controlled Hyperparameters
- Transitions: $16,384$ (64 iterations $\times 8$ parallel envs $\times 32$ horizon).
- Master seed: $42$.
- Initial action std: $\sigma_{\text{init}} = 0.35$.
- PPO settings: $\text{lr}=3\times 10^{-4}$, 4 epochs, 4 minibatches, $\gamma=0.99$, $\lambda=0.95$, $\epsilon=0.20$, $\text{max\_grad\_norm}=0.50$.
- Nominal lower-body pose: hip pitch $-0.10\text{ rad}$, knee $+0.30\text{ rad}$, ankle pitch $-0.20\text{ rad}$, pelvis height $0.785\text{ m}$.

---

## 3. Four-Way Standardized Comparison (Baseline vs. Exp A vs. Exp B vs. Exp C)

All four policies were evaluated under the exact standardized protocol (`EVAL_SEED = 1000`, 5 fixed episodes, max 250 steps, zero evaluation noise):

| Metric Category | Specific Metric | Baseline (`\sigma=1.0`, Straight) | Exp A (`\sigma=0.35`, Straight) | Exp B (`\sigma=0.35`, Bent) | Exp C (`\sigma=0.35`, Bent, F1) | Trend & Significance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Configuration** | **Reward Function** | Existing | Existing | Existing | **Formulation 1 (F1)** | **Sole variable vs B** |
| | **Nominal Leg Pose** | Straight ($0.0$) | Straight ($0.0$) | Bent ($-0.10/+0.30/-0.20$) | Bent ($-0.10/+0.30/-0.20$) | Held constant |
| | **Initial Std ($\sigma_{\text{init}}$)**| 1.00 | 0.35 | 0.35 | 0.35 | Held constant |
| | **Transitions / Iterations** | 16,384 / 64 | 16,384 / 64 | 16,384 / 64 | 16,384 / 64 | Identical |
| **Training Dynamics**| **Total Training Falls** | 357 falls | 199 falls | 207 falls | **193 falls** | **All-time lowest falls** |
| | **Mean Step Reward (Train)** | 0.9194 | 1.2296 | 1.3660 | **0.2817** | Scaled to F1 range |
| | **Pre-Clip Grad Norm** | 99.14 | 131.82 | 171.74 | **26.96** | **-84.3% gradient norm** |
| | **Mean Clip Fraction** | 0.1633 | 0.4538 | 0.4349 | **0.5215** | Active policy updates |
| | **Critic Explained Variance** | 0.6731 | 0.9294 | 0.9221 | **0.8118** | Healthy value tracking |
| | **Training Knee Saturation** | 36.52% | 15.84% | 0.0061% | **0.0003%** | Completely eliminated |
| | **Training Overall Saturation**| 6.60% | 1.46% | 0.139% | **0.103%** | Near zero |
| **Standardized Eval**| **Evaluation Mean Reward** | $363.63 \pm 44.48$ | $207.84 \pm 31.27$ | $158.73 \pm 11.80$ | **$39.55 \pm 7.99$** | F1 range ($\max \approx 400$) |
| | **Deterministic Survival Rate**| **100% (0 falls)** | 0% (5 falls) | 0% (5 falls) | **0% (5 falls)** | Standing vs Propelling |
| | **Mean Episode Length** | 250.0 steps (5.0s) | 131.2 steps (2.6s) | 97.2 steps (1.9s) | **79.4 steps (1.6s)** | Truncated by height stop |
| | **Forward Velocity ($v_x$)** | **$-0.0059\text{ m/s}$** | **$+0.2634\text{ m/s}$** | **$+0.3890\text{ m/s}$** | **$+0.4884\text{ m/s}$** | **Highest forward velocity** |
| | **Linear Velocity Error** | $0.7219\text{ m/s}$ | $0.4912\text{ m/s}$ | $0.5506\text{ m/s}$ | **$0.4633\text{ m/s}$** | **Best velocity tracking** |
| | **Angular Velocity Error** | $0.4299\text{ rad/s}$ | $0.7783\text{ rad/s}$ | $0.5019\text{ rad/s}$ | $0.7842\text{ rad/s}$ | Dynamic yaw swing |
| | **Eval Knee Saturation** | 4.80% | 0.00% | 0.00% | **0.00%** | Zero knee saturation |
| | **Eval Overall Saturation** | 0.42% | 0.00% | 0.00% | **0.00%** | Zero actuator saturation |
| | **Traversed Forward Distance** | $0.00\text{ m}$ | $0.691\text{ m}$ | $0.756\text{ m}$ | **$0.776\text{ m}$** | Trajectory limit invariant |

---

## 4. Per-Episode Evaluation Breakdown (Experiment C)

Evaluated under `EVAL_SEED = 1000` across the 5 benchmark command scenarios:

### Initial Untrained Policy (Iteration 0)
- **Episode 1** ($v_x^{\text{cmd}}=0.5858$): Reward = $62.14$, Length = $250$, $v_x = +0.0011\text{ m/s}$, Termination: `horizon_reached`
- **Episode 2** ($v_x^{\text{cmd}}=0.8734$): Reward = $78.30$, Length = $250$, $v_x = +0.0013\text{ m/s}$, Termination: `horizon_reached`
- **Episode 3** ($v_x^{\text{cmd}}=0.2557$): Reward = $115.97$, Length = $250$, $v_x = +0.0013\text{ m/s}$, Termination: `horizon_reached`
- **Episode 4** ($v_x^{\text{cmd}}=0.9856$): Reward = $121.90$, Length = $250$, $v_x = +0.0012\text{ m/s}$, Termination: `horizon_reached`
- **Episode 5** ($v_x^{\text{cmd}}=0.7258$): Reward = $87.78$, Length = $250$, $v_x = +0.0011\text{ m/s}$, Termination: `horizon_reached`

### Final Trained Policy (Iteration 64)
- **Episode 1** ($v_x^{\text{cmd}}=0.5858$): Reward = $37.06$, Length = $80$, $v_x = \mathbf{+0.4877\text{ m/s}}$, Error = $0.4555\text{ m/s}$, Termination: `fall_height`
- **Episode 2** ($v_x^{\text{cmd}}=0.8734$): Reward = $31.30$, Length = $73$, $v_x = \mathbf{+0.5002\text{ m/s}}$, Error = $0.5517\text{ m/s}$, Termination: `fall_height`
- **Episode 3** ($v_x^{\text{cmd}}=0.2557$): Reward = $31.92$, Length = $88$, $v_x = \mathbf{+0.4584\text{ m/s}}$, Error = $0.5087\text{ m/s}$, Termination: `fall_height`
- **Episode 4** ($v_x^{\text{cmd}}=0.9856$): Reward = $45.76$, Length = $76$, $v_x = \mathbf{+0.4889\text{ m/s}}$, Error = $0.4371\text{ m/s}$, Termination: `fall_height`
- **Episode 5** ($v_x^{\text{cmd}}=0.7258$): Reward = $51.72$, Length = $80$, $v_x = \mathbf{+0.5069\text{ m/s}}$, Error = $0.3636\text{ m/s}$, Termination: `fall_height`

---

## 5. Answers to the Core Evaluation Questions

### Question 1: Does C improve survival compared with B?
**Answer: No, deterministic survival remained at 0%, and mean episode length decreased from $97.2\text{ steps}$ to $79.4\text{ steps}$.**  
All 5 episodes terminated due to pelvis height dropping below $0.45\text{ m}$ (`fall_height`). Crucially, the **physical distance traversed before falling was invariant**: $0.776\text{ m}$ in C versus $0.756\text{ m}$ in B. Because the policy was traveling $25.5\%$ faster ($0.4884\text{ m/s}$ vs $0.3890\text{ m/s}$), it crossed that ~0.77 m distance and tipped over in fewer timesteps (1.59 seconds vs 1.94 seconds).

### Question 2: Does C maintain forward locomotion without uncontrolled forward pitching?
**Answer: Forward locomotion was maintained and accelerated, but uncontrolled forward pitching persists.**  
Forward velocity increased to $+0.4884\text{ m/s}$, demonstrating that the policy does not relapse into standing. However, the policy still relies on aggressive forward trunk pitch to achieve velocity. Continuous upright gating $u_t$ attenuates the tracking reward as tilt increases, but because $(r_{\text{track\_lin}} + r_{\text{track\_ang}}) \cdot u_t \ge 0$ is non-negative, the agent still earns net positive reward while pitched forward at high speed until $R_{22} \le 0.50$ ($60^\circ$ tilt) or height termination occurs.

### Question 3: Does linear velocity tracking error improve?
**Answer: Yes, significantly.**  
Linear tracking error decreased from $0.5506\text{ m/s}$ in Experiment B to **$0.4633\text{ m/s}$ in Experiment C** (a $15.9\%$ improvement), achieving the lowest tracking error across all four experiments. The narrower exponential bandwidth ($\sigma_v^2 = 0.10$ vs $0.25$) successfully created a steeper reward gradient that drove the policy closer to commanded target speeds ($0.45\text{--}0.51\text{ m/s}$).

### Question 4: Does the upright gate help maintain torso stability?
**Answer: Partially in optimization, but insufficiently in kinematic stabilization.**  
- **In Optimization**: The continuous gate drastically improved PPO training stability. Pre-clip gradient norms plummeted from $171.74 \to 26.96$ (an $84.3\%$ reduction), eliminating loss spikes, and training falls reached a series-low of 193.
- **In Kinematics**: $u_t$ alone does not actively penalize tilt or enforce center-of-mass support. Without ground reaction force timing or swing-leg clearance incentives, the feet drag and cannot catch the forward-falling torso.

### Question 5: Does the policy achieve meaningful locomotion rather than simply standing still?
**Answer: The policy achieves active forward propulsion, but NOT sustainable, periodic locomotion.**  
- **Locomotion Progression Taxonomy**:
  - Baseline: **Standing Attractor Trap** ($\bar{v}_x = -0.0059\text{ m/s}$, survived 250 steps purely by standing).
  - Experiment A: **Tentative Stepping / Joint Limit Collision** ($\bar{v}_x = +0.2634\text{ m/s}$, limited by knee hyperextension stop).
  - Experiment B: **High-Impulse Forward Lunge** ($\bar{v}_x = +0.3890\text{ m/s}$, bent knees unlocked horizontal push-off).
  - Experiment C: **Aggressive Forward Pursuit / Runaway Tilt** ($\bar{v}_x = +0.4884\text{ m/s}$, tight velocity tracking, but falls at $\sim 0.78\text{ m}$).
  The policy actively tracks velocity and generates strong bilateral leg extensions, but cannot sustain periodic limit cycle walking because it lacks contact scheduling and foot clearance.

---

## 6. Physical Interpretation of Failure Mode

Across all experiments where forward motion emerged (A, B, and C), the robot falls forward after traversing approximately **$0.70\text{--}0.78\text{ meters}$**.

### Why $0.75\text{ meters}$?
1. **The Single-Stride Impulse Horizon**:
   At spawn, the robot is in double-support standing ($z = 0.785\text{ m}$). To track $v_x^{\text{cmd}}$, the policy extends the hip and knee actuators.
2. **Lack of Swing-Leg Retraction & Ground Clearance**:
   The policy does not flex the swing leg upward during the stride. The trailing leg pushes off, sending the torso forward, but the swing foot scuffs the ground.
3. **Loss of Support Polygon**:
   The torso center of mass (CoM) passes forward beyond the foot contact polygon. Without a swing leg stepping forward to plant and establish a new base of support, the robot behaves as an unactuated inverted pendulum in free fall, striking the ground after traveling $\approx 0.75\text{ m}$.
4. **Reward Insufficiency**:
   Formulation 1 gates tracking by $u_t$, but when the robot is upright at step 0–40, $u_t \approx 1.0$. The agent learns that lunging forward earns large positive rewards early in the episode, which outweighs the eventual termination penalty.

---

## 7. Recommendation for the Next Phase

Experiment C demonstrated that:
1. Exploration noise reduction ($\sigma = 0.35$) stabilizes PPO rollouts.
2. Bent nominal pose ($q_{\text{knee}} = +0.30$) eliminates actuator saturation.
3. Formulation 1 (F1) dramatically improves gradient conditioning and velocity tracking ($0.4633\text{ m/s}$ error, $0.4884\text{ m/s}$ forward velocity).

However, **pure reward shaping on torso velocity and orientation cannot induce a periodic limit cycle from scratch within 16,384 transitions**.

### Concrete Recommendations for Phase 4.4
1. **Periodic Phase / Gait Clock**:
   Provide a cyclic reference phase $\phi_t = (t \cdot f) \pmod 1$ in the observation to break the continuous lunge attractor and give the policy a temporal scaffold for alternating left/right footsteps.
2. **Foot Clearance & Contact Regularization**:
   Penalize foot velocities during stance and reward foot elevation during swing to eliminate foot dragging.
3. **Orientation Penalty vs. Hard Gate**:
   Introduce an explicit negative penalty on roll and pitch rate ($\omega_{xy}^2$) and horizontal gravity projection ($g_x^2 + g_y^2$) to make leaning forward an active penalty rather than merely a scaled-down reward.
