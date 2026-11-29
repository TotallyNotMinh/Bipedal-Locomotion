# Phase 4.3 — Task 4: Locomotion Learning Signal Diagnosis

**Date**: 2026-11-22  
**Branch**: `feature/m4-setup`  
**Platform**: macOS CPU (Darwin), Python 3.10.4, JAX 0.6.2, Flax 0.10.2, MuJoCo 3.4.0  
**Test Suite**: 188/188 passing unit tests  
**Subject**: Analysis of why PPO did not learn forward locomotion in the 1,280-transition experiment.

---

## 1. Executive Diagnostic Summary

In the controlled 1,280-transition experiment (`controlled_experiment_g1`), the Unitree G1 policy maintained 100% standing survival ($0\%$ fall rate in deterministic evaluation), but forward velocity remained effectively zero ($-9.17 \times 10^{-5}\text{ m/s} \to +0.00014\text{ m/s}$), and linear velocity tracking error did not improve ($0.45\text{ m/s} \to 0.50\text{ m/s}$).

Our empirical and architectural audit reveals that **the primary bottleneck is not code correctness or optimization breakdown**, but rather a combination of **reward landscape local optimum (standing domination)**, **high-frequency exploration noise causing kinematic joint saturation**, and **severe data regime starvation** (1,280 transitions vs. $10^6$ steps needed for bipedal gait discovery).

---

## 2. Velocity Command Audit

### Implementation Inspection
- **Source**: `UnifiedG1TerrainEnv.sample_velocity_command()` in `src/envs/g1_terrain_env.py` and `MuJoCoG1PhysicsAdapter.reset()` in `src/envs/physics_adapter.py`.
- **Command Ranges** (`G1EnvConfig`):
  - $v_x^{\text{cmd}} \in [0.2, 1.0]\text{ m/s}$ (uniform distribution)
  - $v_y^{\text{cmd}} \in [-0.3, 0.3]\text{ m/s}$ (uniform distribution)
  - $\omega_z^{\text{cmd}} \in [-0.5, 0.5]\text{ rad/s}$ (uniform distribution)

### Statistical Profile ($N = 10,000$ empirical samples on flat terrain)
- $v_x^{\text{cmd}}$: $\min = 0.200\text{ m/s}$, $\max = 1.000\text{ m/s}$, $\text{mean} = 0.598\text{ m/s}$, $\text{std} = 0.231\text{ m/s}$.
- $v_y^{\text{cmd}}$: $\min = -0.300\text{ m/s}$, $\max = +0.300\text{ m/s}$, $\text{mean} = -0.002\text{ m/s}$, $\text{std} = 0.173\text{ m/s}$.
- $\omega_z^{\text{cmd}}$: $\min = -0.499\text{ rad/s}$, $\max = +0.500\text{ rad/s}$, $\text{mean} = +0.007\text{ rad/s}$, $\text{std} = 0.289\text{ rad/s}$.
- **Zero Forward Command Probability**: Exactly **$0.0000$** ($0\%$). Every single command demands forward locomotion of at least $0.20\text{ m/s}$ and up to $1.00\text{ m/s}$.
- **Command Resampling Frequency**: Commands are sampled **only during environment reset** (initial reset and post-termination reset). There is zero in-episode command resampling; once assigned, a command persists for the entire episode.
- **Training vs. Evaluation Parity**: Verified identical. Both training (`RolloutCollector` via `UnifiedG1EnvAdapter`) and evaluation (`evaluate_policy` via `eval_env.reset()`) invoke `physics_adapter.reset(..., env_instance=self.env)`, which samples from the exact same uniform command distribution.
- **Verification Result**: The robot **is unequivocally being commanded to walk forward** at an average velocity of $0.60\text{ m/s}$ in both training and evaluation.

---

## 3. Reward Decomposition & Landscape Analysis

### Mathematical Formulation
The reward per control timestep ($dt = 0.02\text{s}$) in `MuJoCoG1PhysicsAdapter.step()` is:
$$r = r_{\text{track}} + r_{\text{alive}} + r_{\text{upright}} + r_{\text{act}}$$
where:
1. **Velocity Tracking**:
   $$r_{\text{track}} = \exp\left(-\frac{(v_{x} - v_{x}^{\text{cmd}})^2 + (v_{y} - v_{y}^{\text{cmd}})^2}{0.25}\right) + 0.5 \exp\left(-\frac{(\omega_{z} - \omega_{z}^{\text{cmd}})^2}{0.25}\right)$$
2. **Alive Bonus**:
   $$r_{\text{alive}} = \begin{cases} 0.5 & \text{if not done} \\ 0.0 & \text{if done} \end{cases}$$
3. **Upright Posture**:
   $$r_{\text{upright}} = 0.5 \max(0.0, g_{z}^{\text{proj}})$$
4. **Action Penalty**:
   $$r_{\text{act}} = -0.01 \sum_{i=1}^{23} a_i^2$$

### Quantitative Component Comparison

| State Scenario | $r_{\text{track}}$ | $r_{\text{alive}}$ | $r_{\text{upright}}$ | $r_{\text{act}}$ | Total $r / \text{step}$ | Episode Reward ($H=250$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standing Still ($v=0, \omega=0, a=0$)** | **0.7369** | **0.5000** | **0.5000** | **0.0000** | **1.7369** | **434.23** |
| **Perfect Walking ($v=v^{\text{cmd}}, a \ne 0$)** | 1.5000 | 0.5000 | 0.5000 | -0.0575 | 2.4425 | 610.63 |
| **Early Fall at Step 20** | 0.74 | 0.50 | 0.00 | -0.05 | 0.00 (terminal) | **~48.85** |

### Critical Reward Landscape Findings
1. **Standing Still Yields 71.1% of Optimal Walking Reward**:
   - Because the tracking metric uses an exponential kernel $\exp(-e^2 / 0.25)$, at $v=0$ and $v^{\text{cmd}} = 0.60\text{ m/s}$, the error is $e^2 = 0.36$, giving $\exp(-0.36/0.25) = 0.237$.
   - The angular tracking error is zero ($\omega = 0, \omega^{\text{cmd}} = 0$), giving $0.5 \times \exp(0) = 0.500$.
   - Alive and upright bonuses contribute $0.5 + 0.5 = 1.000$.
   - Total standing reward is **$1.737$ per step**, yielding **$434.23$ episode reward** for doing absolutely nothing.
2. **Action Penalty Actively Discourages Movement**:
   - The action penalty $-0.01 \sum a_i^2$ penalizes non-zero joint action targets.
   - Standing still has $a_i \equiv 0$, so action penalty is **$0.0000$**.
   - Attempting to step or oscillate joints incurs an immediate penalty.
3. **Severe Local Optimum Trap**:
   - Any exploratory stepping motion that causes the robot to lose balance and fall at step 20 cuts episode reward from $434$ down to $48$ (an $89\%$ loss).
   - In PPO advantage estimation, the policy gradient strongly penalizes any action distribution that increases fall probability.
4. **Missing Locomotion Incentives**:
   - No contact scheduling or foot air-time bonus.
   - No foot clearance reward.
   - No forward displacement progress bonus ($\Delta x$).
   - The reward function rewards **survival and stability** above all else, creating a massive attractor at the zero-action standing posture.

---

## 4. Action Exploration Audit

### Parameter & Distribution Inspection
- **Actor Output**: `M4ActorHead` uses `orthogonal(0.01)` initialization on the final linear layer, initializing the deterministic mean $a_{\mu} \approx 0.0$.
  - Iter 0: mean norm $= 0.023$, max joint offset $= 0.0032\text{ rad } (0.18^\circ)$.
  - Iter 5: mean norm $= 0.495$, max joint offset $= 0.0272\text{ rad } (1.56^\circ)$.
  - Iter 10: mean norm $= 0.804$, max joint offset $= 0.0809\text{ rad } (4.64^\circ)$.
- **Log Std & Std**: Initialized to `log_std = 0.0` ($\sigma = 1.0$).
  - At Iter 10, `log_std` shifted by at most $\pm 0.008$ ($\sigma \in [0.991, 1.008]$).
  - Standard deviation remained essentially unchanged at $1.0$ across all 23 joints.
- **Action Target Scaling**: Joint target is computed as $q_{\text{target}} = q_{\text{default}} + 0.25 \times a$.
  - At $\sigma = 1.0$, a $1\sigma$ perturbation produces a $\pm 0.25\text{ rad } (\pm 14.3^\circ)$ offset on every joint simultaneously.

### Kinematic Limit Saturation Under Gaussian Exploration ($\sigma = 1.0$)
Evaluating 1,000 action samples from $\mathcal{N}(0, 1)$ against the physical joint limits reveals severe saturation:

| Joint Name | Default Pose ($q_0$) | Physical Limits | Allowable Negative Span | Allowable Positive Span | Target Saturation Freq |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`left_knee_joint`** | $0.000\text{ rad}$ | $[-0.09, +2.88]$ | $-0.09\text{ rad } (-0.36\sigma)$ | $+2.88\text{ rad } (+11.5\sigma)$ | **36.5%** |
| **`right_knee_joint`** | $0.000\text{ rad}$ | $[-0.09, +2.88]$ | $-0.09\text{ rad } (-0.36\sigma)$ | $+2.88\text{ rad } (+11.5\sigma)$ | **39.3%** |
| **`left_ankle_roll_joint`** | $0.000\text{ rad}$ | $[-0.26, +0.26]$ | $-0.26\text{ rad } (-1.04\sigma)$ | $+0.26\text{ rad } (+1.04\sigma)$ | **31.8%** |
| **`right_ankle_roll_joint`**| $0.000\text{ rad}$ | $[-0.26, +0.26]$ | $-0.26\text{ rad } (-1.04\sigma)$ | $+0.26\text{ rad } (+1.04\sigma)$ | **29.6%** |
| `waist_roll_joint` | $0.000\text{ rad}$ | $[-0.52, +0.52]$ | $-0.52\text{ rad } (-2.08\sigma)$ | $+0.52\text{ rad } (+2.08\sigma)$ | 3.8% |
| `waist_pitch_joint`| $0.000\text{ rad}$ | $[-0.52, +0.52]$ | $-0.52\text{ rad } (-2.08\sigma)$ | $+0.52\text{ rad } (+2.08\sigma)$ | 3.3% |
| **Overall (across all 23 joints)** | — | — | — | — | **6.61%** |

### Exploration Impact
1. Because the nominal standing pose has straight knees ($q_0 = 0.0$) and the physical limit prevents hyperextension beyond $-0.09\text{ rad}$, any negative exploratory action $<-0.36\sigma$ violently slams against the hard joint limit.
2. Uncoordinated 50 Hz white noise across 23 degrees of freedom creates violent shaking rather than coordinated limb swinging, destabilizing foot contact and inducing stochastic falls.
3. The policy learns that reducing exploratory variance or staying at zero mean avoids this knee clipping and prevents falls.

---

## 5. PPO Optimization Diagnostics

### Metric Distributions Across 10 Iterations (1,280 Transitions, 160 Minibatches)

| Metric | Minimum | Maximum | Mean | Final (Iter 10) | Evaluation / Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Approximate KL** | $0.0160$ | $0.0607$ | $0.0408$ | $0.0163$ | Well-controlled ($\le 0.06$), within trust region |
| **Clip Fraction** | $0.1973$ | $0.4727$ | $0.3656$ | $0.1973$ | Active clipping, healthy constraint |
| **Gradient Norm (pre-clip)**| $24.94$ | $120.87$ | $49.60$ | $74.15$ | Large raw gradients driven by value loss |
| **Max Grad Norm (config)** | $0.50$ | $0.50$ | $0.50$ | $0.50$ | `optax.clip_by_global_norm(0.5)` applied |
| **Policy Loss** | $-0.1065$ | $-0.0735$ | $-0.0949$ | $-0.0735$ | Smooth, negative surrogate objective |
| **Value Loss** | $30.72$ | $90.37$ | $60.03$ | $90.37$ | High MSE on returns due to stochastic fall variance |
| **Entropy** | $32.623$ | $32.638$ | $32.630$ | $32.628$ | Flat ($23 \times \text{dim}$ differential Gaussian entropy) |
| **Explained Variance** | $-0.0640$ | $0.0860$ | **$0.0279$** | $0.0262$ | **Very low (~2.8%)**: Critic unable to predict returns |

### Gradient Clipping & Optimizer Analysis
1. In `src/training/ppo.py`, the optimizer chain is:
   ```python
   self.optimizer = optax.chain(
       optax.clip_by_global_norm(self.config.max_grad_norm),
       optax.adam(learning_rate=self.config.learning_rate, eps=1e-5),
   )
   ```
2. The logged metric `gradient_norm` records `optax.tree.norm(grads)` **before** clipping (mean $49.60$).
3. The optimizer then scales all gradients down by $\frac{0.50}{\|\mathbf{g}\|} \approx \frac{0.50}{50} = 0.01$ (a $100\times$ downscaling).
4. With learning rate $3 \times 10^{-4}$ and only 160 Adam update steps across 10 iterations, the total effective parameter change was small ($\sim 0.38$ weight norm change on the final policy layer).
5. **Parameter Movement**: Policy parameters did change (e.g. output layer kernel moved by $\Delta W = 0.389$ and biases shifted), but the magnitude was constrained to small policy shifts.

---

## 6. Evaluation Protocol Verification

1. **Command Parity**: Verified that evaluation and training sample from the exact same command distribution ($v_x \in [0.2, 1.0]\text{ m/s}$).
2. **Episode Length & Timeouts**: Evaluation runs for up to $250$ steps ($5.0$ seconds). In all evaluations (Iter 0, 5, 10), the robot survived all 250 steps with zero falls (`termination_reasons: {'horizon_reached': 5}`).
3. **Coordinate Frame Alignment**:
   - Forward velocity is measured as `lin_vel[0]` from observation vector indices `[9:12]`.
   - In `MuJoCoG1PhysicsAdapter.get_single_observation()`, `v_local = R_mat.T @ v_world` is the pelvis body-frame velocity.
   - Command velocity `cmd` is also in the pelvis body frame (`[vx_cmd, vy_cmd, wz_cmd]`).
   - Tracking error is computed as $\|v_{xy}^{\text{local}} - v_{xy}^{\text{cmd}}\|_2$.
   - **Verification**: There is zero coordinate frame discrepancy. The forward velocity and commands are strictly body-frame aligned.
4. **Checkpoint Integrity**: Checkpoints store model parameters, optimizer state, iteration counter, total steps, configuration, and PRNG key. Verified that `load_checkpoint` restores all variables identically.

---

## 7. Likely Bottlenecks Ranked by Importance

### Rank 1: Reward Landscape Local Optimum (Standing Domination)
- **Importance**: **Critical (Primary Bottleneck)**
- **Evidence**:
  - Standing still yields $71.1\%$ of the maximum possible reward ($434$ out of $610$ over 250 steps).
  - Attempting to step and falling at step 20 yields only $48$ points ($89\%$ drop).
  - Action penalty $-0.01 \sum a_i^2$ penalizes non-zero actions; standing still has zero penalty.
  - No shaping rewards exist for foot contact, foot air-time, or forward progression.
- **Impact**: PPO quickly learns that standing still is a safe, high-reward policy that avoids the severe penalty of falling.

### Rank 2: Exploration Noise Characteristics & Kinematic Limit Saturation
- **Importance**: **High**
- **Evidence**:
  - Initial $\sigma = 1.0$ at 50 Hz control rate produces high-frequency chattering.
  - Knee limits are $[-0.09, +2.88]$ relative to straight-knee default $0.0$; negative actions saturate the knee limit **$36.5\%\text{--}39.3\%$** of the time.
  - Ankle roll saturates **$29.6\%\text{--}31.8\%$** of the time.
- **Impact**: Uncoordinated joint chattering causes stochastic falls during training rollouts, reinforcing the policy's tendency to minimize action magnitude.

### Rank 3: Severe Data Regime Starvation (1,280 Steps)
- **Importance**: **High**
- **Evidence**:
  - 1,280 transitions equals only $25.6\text{ seconds}$ of simulated physics experience across 4 environments.
  - Standard bipedal locomotion policies (Cassie, Digit, Unitree H1/G1) in literature require $10^6$ to $10^7$ environment steps to learn alternating contact phases and balance recovery.
  - Critic explained variance was only $2.8\%$, indicating the value function has barely begun learning the state value landscape.

### Rank 4: Gradient Clipping & Step Size Limitation
- **Importance**: **Moderate**
- **Evidence**:
  - Raw gradient norm (mean $\sim 50$) was clipped to $0.50$ ($100\times$ downscaling).
  - Over 160 minibatch updates at $\text{lr} = 3 \times 10^{-4}$, the maximum possible displacement of weights is fundamentally bounded.

---

## 8. Recommended Minimal Changes for the Next Experiment

To break the standing local optimum and enable progressive locomotion learning, we recommend the following minimal, targeted adjustments:

1. **Reward Reshaping (Locomotion Incentive)**:
   - **Reduce Standing Alive/Upright Reward**: Lower $r_{\text{alive}}$ from $0.5 \to 0.1$ and $r_{\text{upright}}$ from $0.5 \to 0.1$. This reduces standing baseline reward from $71\%$ to $< 35\%$ of total reward.
   - **Add Forward Progress Reward**: Add linear forward velocity term $r_{\text{vel}} = \min(v_x, v_x^{\text{cmd}})$ or progress displacement $\Delta x / dt$.
   - **Scale Action Penalty Appropriately**: Reduce action penalty coefficient from $-0.01$ to $-0.001$, or penalize joint velocity / torque instead of action target offset.
2. **Exploration Noise & Initial Pose Tuning**:
   - **Reduce Exploration Standard Deviation**: Initialize `init_std = 0.3` to $0.5$ (instead of $1.0$) to avoid violent joint chattering.
   - **Slight Knee Flexion in Nominal Pose**: Shift knee reference pose from straight ($0.0\text{ rad}$) to slight flexion ($q_{\text{knee}} \approx 0.15\text{ rad}$) to eliminate the $36.5\%$ knee hyperextension saturation.
3. **Training Budget Scaling**:
   - Increase parallel environments from $N=4$ to $N=16$ or $32$.
   - Scale training budget from $1,280$ to at least $50,000\text{--}100,000$ steps ($5\text{--}10$ minutes on CPU) to give the value function and policy sufficient data to discover dynamic stepping.

---

## 9. Exact Recommended Configuration for Next Experiment

```yaml
training:
  exp_name: "g1_locomotion_step1"
  output_dir: "results/experiments"
  seed: 42
  num_envs: 16
  total_timesteps: 50000
  rollout_length: 32
  checkpoint_interval: 25
  eval_interval: 25
  eval_episodes: 5
  eval_max_steps: 250

model:
  encoder_architecture: "mlp"
  embedding_dim: 64
  share_feature_extractor: true
  init_std: 0.4                  # Reduced from 1.0 to prevent joint saturation

ppo:
  learning_rate: 3.0e-4
  clip_epsilon: 0.2
  value_coef: 0.5
  entropy_coef: 0.005
  update_epochs: 4
  num_minibatches: 4
  max_grad_norm: 1.0             # Increased from 0.5 to allow larger policy progress
  normalize_advantages: true
  gamma: 0.99
  gae_lambda: 0.95

reward:
  alive_bonus: 0.10              # Reduced from 0.50
  upright_bonus: 0.10            # Reduced from 0.50
  tracking_sigma: 0.25
  action_penalty_coef: 0.002     # Reduced from 0.01
  forward_progress_coef: 1.0     # Direct forward displacement incentive

environment:
  model_id: "M4"
  history_length: 5
  obs_dim: 58
  action_dim: 23
  action_scale: 0.25
  command_vx_range: [0.3, 0.8]
  terrain_config_path: "configs/terrain.yaml"
```
