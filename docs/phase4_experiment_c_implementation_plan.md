# Phase 4.3 — Task 8: Experiment C Implementation Plan

**Document**: Experiment C Technical Implementation Plan & Execution Blueprint  
**Deliverable File**: `docs/phase4_experiment_c_implementation_plan.md`  
**Execution Date**: 2026-11-23  
**Branch**: `feature/m4-setup`  
**Platform**: macOS CPU (Darwin), Python 3.10.4, JAX 0.6.2, Flax 0.10.2, MuJoCo 3.4.0  
**Reference Design**: `docs/phase4_next_locomotion_experiment_design.md`  
**Status**: Pre-Implementation Plan (No Source Modifications or Training Initiated)  

---

## 1. Executive Context & Objective

In **Experiment B**, we proved that adopting the bent lower-body nominal pose ($q_{\text{knee}} = +0.30\text{ rad}$) completely eliminated knee target saturation ($15.84\% \to 0.0061\%$) and dramatically increased forward propulsion ($+0.2433\text{ m/s} \to +0.3876\text{ m/s}$). However, deterministic survival remained at $0\%$ (all episodes terminating at $\sim 94\text{ steps}$).

**Core Scientific Diagnosis**:
The policy achieved forward propulsion, but NOT controlled, stable locomotion. Under the old reward function, velocity tracking was rewarded identically regardless of torso pitch or roll. The policy learned to aggressively pitch forward to maximize tracking velocity, which inevitably caused a fatal fall once torso tilt or base height passed the termination boundary.

**Objective of Experiment C**:
Isolate the effect of **Formulation 1 (F1: Tracking-Only with Continuous Upright Gate)** to determine whether coupling velocity tracking to torso uprightness forces the policy to maintain balance and achieve stable locomotion.

---

## 2. Exact Mathematical Reward Formulation

The primary approved Experiment C reward function is:

$$r_t = \left[ r_{\text{track\_lin}} + 0.5 \cdot r_{\text{track\_ang}} \right] \cdot u_t + r_{\text{alive}} + r_{\text{act}}$$

### 2.1 Exact Component Definitions
1. **Linear Velocity Tracking**:
   $$r_{\text{track\_lin}} = \exp\left(-\frac{\|\mathbf{v}_{xy,\text{local}} - \mathbf{v}_{xy,\text{cmd}}\|^2}{0.10}\right) = \exp\left(-\frac{(v_{x,\text{local}} - v_{x,\text{cmd}})^2 + (v_{y,\text{local}} - v_{y,\text{cmd}})^2}{0.10}\right)$$
   - Exponential kernel bandwidth: $\sigma_v^2 = 0.10$ (sharper gradient than old $0.25$, punishing large tracking errors).
   - Range: $[0.0, 1.0]$.
2. **Yaw Angular Velocity Tracking**:
   $$r_{\text{track\_ang}} = \exp\left(-\frac{(\omega_{z,\text{local}} - \omega_{z,\text{cmd}})^2}{0.10}\right)$$
   - Bandwidth: $\sigma_\omega^2 = 0.10$.
   - Scaled by weight $0.5$.
   - Range: $[0.0, 0.5]$.
3. **Continuous Upright Gate ($u_t$)**:
   $$u_t = \text{clip}\left(\frac{R_{22} - 0.50}{0.50}, 0.0, 1.0\right)$$
   - Where $R_{22} = \mathbf{z}_{\text{pelvis}}^{\text{world}} \cdot \hat{\mathbf{k}} = \cos(\theta_{\text{tilt}})$ is extracted directly from the pelvis rotation matrix `d.xmat[pelvis_id].reshape(3, 3)[2, 2]`.
   - Range: $[0.0, 1.0]$.
4. **Alive Bonus**:
   $$r_{\text{alive}} = 0.10 \quad \text{if not done, else } 0.0$$
   - Reduced from $0.50 \to 0.10$ to prevent the alive bonus from dominating velocity tracking incentives.
5. **Action Effort Penalty**:
   $$r_{\text{act}} = -0.001 \cdot \sum_{i=1}^{23} a_i^2$$
   - Penalizes excessive normalized action magnitudes ($a \in \mathbb{R}^{23}$).

### 2.2 Explicit Exclusions (Controlled Scope)
To preserve rigorous single-variable ablation against Experiment B:
- **NO hard upright threshold indicator** (e.g. $\mathbf{1}_{(\hat{g}_z < -0.85)}$ is excluded; PPO does not differentiate through MuJoCo physics or the environment reward, but the continuous gate $u_t$ provides a smoother reward signal across different trajectory states, which may improve the quality of policy-gradient learning signals).
- **NO separate torso orientation penalty** (e.g. $-0.5(g_x^2 + g_y^2)$ is excluded; orientation is enforced multiplicatively via $u_t$).
- **NO action-rate penalty** (e.g. $\|a_t - a_{t-1}\|^2$ is excluded; preserves history and observation contracts).
- **NO contact or feet-clearance rewards**.

---

## 3. Upright Gate Semantics & Coordinate Verification

### 3.1 Physics Coordinate System
In MuJoCo, `d.xmat[pelvis_body_id].reshape(3, 3)` defines the body orientation matrix $R$.
- Pelvis local unit z-axis in world coordinates: $\hat{\mathbf{z}}_{\text{local}}^{\text{world}} = [R_{02}, R_{12}, R_{22}]^T$.
- World vertical unit vector: $\hat{\mathbf{k}} = [0, 0, 1]^T$.
- Torso tilt angle $\theta$: $\cos(\theta) = R_{22}$.
- Local projected gravity vector: $\mathbf{g}_{\text{local}} = R^T [0, 0, -1]^T = [-R_{02}, -R_{12}, -R_{22}]^T \implies g_{z,\text{local}} = -R_{22}$.

### 3.2 Gate Numerical Values Across Tilt Angles

| Torso State | Tilt Angle ($\theta$) | $R_{22} = \cos(\theta)$ | Projected Gravity $g_{z,\text{local}}$ | Upright Gate $u_t$ | Multiplier Effect |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Upright** | $0^\circ$ | $+1.0000$ | $-1.0000$ | **$1.0000$** | $100\%$ tracking reward |
| **Dynamic Stride** | $15^\circ$ | $+0.9659$ | $-0.9659$ | **$0.9319$** | $93.2\%$ tracking reward |
| **Moderate Lean** | $30^\circ$ | $+0.8660$ | $-0.8660$ | **$0.7321$** | $73.2\%$ tracking reward |
| **Severe Lean** | $45^\circ$ | $+0.7071$ | $-0.7071$ | **$0.4142$** | $41.4\%$ tracking reward |
| **Terminal Threshold** | $60^\circ$ | $+0.5000$ | $-0.5000$ | **$0.0000$** | $0.0\%$ (Tracking disabled) |
| **Horizontal / Fallen** | $90^\circ$ | $0.0000$ | $0.0000$ | **$0.0000$** | $0.0\%$ (Clamped at 0) |

- **Sign and Scale Verification**: When upright, $R_{22} = +1.0$ and $u_t = 1.0$. As the robot pitches forward or rolls, $R_{22}$ drops continuously. At $60^\circ$ ($R_{22} = 0.50$), $u_t$ hits exactly zero, coinciding with the simulation's `tilt_gravity_threshold = 0.50`.

---

## 4. Reward Range & Theoretical Behavioral Expectations

Evaluated across the environment's command distribution ($v_x^{\text{cmd}} \in [0.2, 1.0]\text{ m/s}, v_y^{\text{cmd}} \in [-0.3, 0.3]\text{ m/s}, \omega_z^{\text{cmd}} \in [-0.5, 0.5]\text{ rad/s}$):

| Policy Behavior | Assumptions | Step Reward $r_t$ | 250-Step Return | % of Ideal |
| :--- | :--- | :---: | :---: | :---: |
| **Standing Still** | $v=0, \omega=0, u_t=1.0, \sum a^2=0$ | **$0.4746 \pm 0.2155$** | **$118.7$** | **$30.2\%$** |
| **Slow Walk (50% Speed)** | $v=0.5v^{\text{cmd}}, u_t=0.985, \sum a^2=2$ | **$0.9075 \pm 0.2481$** | **$226.9$** | **$57.7\%$** |
| **Realistic Ideal Walking** | $v=v^{\text{cmd}}, u_t=0.985, \sum a^2=5$ | **$1.5725 \pm 0.0000$** | **$393.1$** | **$100.0\%$** |
| **Theoretical Maximum** | $v=v^{\text{cmd}}, u_t=1.0, \sum a^2=0$ | **$1.6000 \pm 0.0000$** | **$400.0$** | **$101.8\%$** |
| **Leaning / Lunge-Walk** | $v=v^{\text{cmd}}, u_t=0.30, \sum a^2=8$ | **$0.5420 \pm 0.0000$** | **$135.5$** | **$34.5\%$** |

### Key Behavioral Gradient
Under the old reward, standing still earned $67.9\%$ of ideal walking, creating a strong standing attractor trap. Under Formulation 1:
- Standing still earns only **$30.2\%$** of ideal walking reward.
- Lunging forward while tilted ($u_t \approx 0.30$) earns only **$34.5\%$**, eliminating the runaway forward lunge incentive.
- Walking upright earns **$100.0\%$**, creating a steep reward gradient that demands both forward progress and upright posture.

---

## 5. Reproducible Evaluation Protocol

To ensure 100% fair comparisons across Baseline, Exp A, Exp B, and Exp C:
1. **RNG Isolation**:
   - `EVAL_SEED = 1000` is explicitly set via `np.random.seed(EVAL_SEED)` immediately prior to running evaluation.
   - Training RNG and JAX PRNG states are unaffected.
2. **Fixed Command Sequence Benchmark (Seed 1000)**:
   - Episode 1: $v_x^{\text{cmd}} = +0.5858\text{ m/s}, v_y^{\text{cmd}} = -0.1726\text{ m/s}, \omega_z^{\text{cmd}} = +0.3725\text{ rad/s}$
   - Episode 2: $v_x^{\text{cmd}} = +0.8734\text{ m/s}, v_y^{\text{cmd}} = +0.1455\text{ m/s}, \omega_z^{\text{cmd}} = -0.2929\text{ rad/s}$
   - Episode 3: $v_x^{\text{cmd}} = +0.2557\text{ m/s}, v_y^{\text{cmd}} = +0.2716\text{ m/s}, \omega_z^{\text{cmd}} = +0.3853\text{ rad/s}$
   - Episode 4: $v_x^{\text{cmd}} = +0.9856\text{ m/s}, v_y^{\text{cmd}} = +0.1240\text{ m/s}, \omega_z^{\text{cmd}} = -0.1604\text{ rad/s}$
   - Episode 5: $v_x^{\text{cmd}} = +0.7258\text{ m/s}, v_y^{\text{cmd}} = +0.0325\text{ m/s}, \omega_z^{\text{cmd}} = +0.2657\text{ rad/s}$
3. **Standardized Existing Checkpoint Benchmark**:
   - Baseline: Return $363.63$, Length $250.0$, $v_x = -0.0059\text{ m/s}$, Survival $100\%$.
   - Experiment A: Return $207.84$, Length $131.2$, $v_x = +0.2634\text{ m/s}$, Survival $0\%$.
   - Experiment B: Return $158.73$, Length $97.2$, $v_x = +0.3890\text{ m/s}$, Survival $0\%$.

---

## 6. Experiment C Execution Configuration

| Parameter | Value | Status / Isolation Role |
| :--- | :---: | :--- |
| **Experiment Name** | `experiment_c_16k` | New dedicated directory |
| **Reward Function** | **Formulation 1 (F1)** | **Sole Independent Variable** |
| **Initial Action Std ($\sigma_{\text{init}}$)** | `0.35` | Held constant (from Exp A/B) |
| **Nominal Lower Pose** | **Bent** ($-0.10 / +0.30 / -0.20$) | Held constant (from Exp B) |
| **Spawn Height ($z$)** | $0.785\text{ m}$ | Held constant (from Exp B) |
| **Total Transitions** | $16,384$ ($64$ iterations) | Held constant |
| **Parallel Envs ($N$)** | $8$ | Held constant |
| **Rollout Horizon ($T$)** | $32\text{ steps}$ | Held constant |
| **Master Seed** | $42$ | Held constant |
| **Learning Rate** | $3 \times 10^{-4}$ | Held constant |
| **PPO Epochs / Minibatches** | $4$ / $4$ | Held constant |
| **Clip Epsilon ($\epsilon$)** | $0.20$ | Held constant |
| **Max Gradient Norm** | $0.50$ | Held constant |
| **Discount ($\gamma$) / GAE ($\lambda$)** | $0.99$ / $0.95$ | Held constant |
| **Entropy Coefficient** | $0.01$ | Held constant |

---

## 7. Explicit List of Unchanged Components

To preserve system integrity, the following remain strictly unmodified:
1. **Physics Adapter Core**: Real MuJoCo G1 CPU physics (`physics_dt=0.002s`, `control_dt=0.02s`, 10 substeps).
2. **PD Gains & Actuator Limits**: Unmodified Unitree G1 factory gains and torque bounds.
3. **Observation Space**: Exact 58-dimensional proprioceptive vector (angular velocity, projected gravity, command, linear velocity, joint position error, joint velocity).
4. **Action Space & Scaling**: Exact 23 continuous actions with `action_scale = 0.25 rad`.
5. **Model Architecture**: M4 Actor-Critic with shared MLP history encoder (`embedding_dim = 64`, history length $5$, Convention B).
6. **Training RNG & Environment Reset**: Identical seed 42 training initialization.

---

## 8. Expected Outcomes & Explicit Success/Failure Criteria

### Quantitative Success Criteria (GO)
Experiment C is judged an empirical success if and only if:
1. **Deterministic Survival Rate**: $\ge 80\%$ (at least 4 out of 5 evaluation episodes reach the full 250-step horizon).
2. **Mean Episode Length**: $\ge 200\text{ steps}$ (out of 250).
3. **Mean Forward Velocity ($\bar{v}_x$)**: $\ge +0.15\text{ m/s}$ (active locomotion maintained).
4. **Linear Velocity Tracking Error**: $\le 0.40\text{ m/s}$.
5. **Actuator Saturation**: $\le 1.0\%$ across all joints.

### Failure Criteria (NO-GO)
1. **Standing Attractor Relapse**: If $\bar{v}_x < 0.05\text{ m/s}$, the policy has relapsed into stationary standing.
2. **Unmitigated Fall Collapse**: If survival remains $0\%$ and mean length $< 120\text{ steps}$, F1 upright gating alone is insufficient without explicit foot contact or swing-phase curriculum.
