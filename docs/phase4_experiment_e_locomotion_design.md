# Phase 4.4 — Experiment E: Genuine Bipedal Walking on Flat Terrain
## Technical Design, Periodic Gait Clock, and Mathematical Reward Formulation

**Date:** 2026-11-24  
**Target Environment:** Unitree G1 Humanoid in MuJoCo MJX (JAX vectorized GPU pipeline)  
**Experiment Identifier:** `experiment_e_gpu`

---

## 1. Executive Summary & Design Principles

Experiment D demonstrated that survival-focused PPO training in bipedal robotics can easily converge to a degenerate stationary equilibrium: maintaining continuous double support, flexing knees into a static squat, and collecting base survival/tracking rewards without ever lifting the feet.

Experiment E breaks this degenerate equilibrium through three core architectural innovations:
1. **Canonical 2D Periodic Gait Clock:** Explicitly models alternating bipedal locomotion phases $\phi(t) \in [0, 1)$ at stepping cadence $f = 1.25$ Hz ($T = 0.8$s, 40 steps/cycle @ 50 Hz). The policy observes $[\sin(2\pi \phi), \cos(2\pi \phi)]$, giving it phase awareness.
2. **Phase-Conditioned Swing & Stance Schedule:** At each timestep, the gait clock dictates which foot is the *stance* foot (must support weight with near-zero horizontal slip) and which is the *swing* foot (must lift off the ground and travel forward).
3. **Anti-Stationary Stepping Rewards:** Replaces generic differential clearance with phase-directed clearance, forward swing velocity, and an explicit double-support penalty during mid-swing phases. Under this formulation, standing still incurs continuous penalties and yields $< 30\%$ of the reward of an alternating stepping gait.

---

## 2. Periodic Gait Clock Specification

### 2.1 Kinematic Parameters
- Simulation control frequency: $50$ Hz ($dt = 0.02$ s).
- Natural stepping cadence for Unitree G1 (leg length $L \approx 0.65$ m): $f = 1.25$ Hz (stride period $T = 0.80$ s, corresponding to exactly $N_{\text{cycle}} = 40$ environment steps).
- Phase definition:
  $$\phi(t) = \frac{(t \cdot f) \pmod 1}{1.0} \in [0, 1)$$

### 2.2 Phase Schedule
A full gait cycle consists of two symmetric half-cycles:
- **Phase I — Left Stance / Right Swing ($\phi \in [0.0, 0.50)$):**
  - Left leg is stance leg: supports robot weight, ground contact expected, horizontal slip penalized.
  - Right leg is swing leg: must lift above ground ($z_{\text{right}} > z_{\text{ground}}$) and advance forward ($v_{x, \text{right}} > 0$).
  - Sub-phases:
    - $\phi \in [0.00, 0.05)$: Left touchdown / weight transfer transition.
    - $\phi \in [0.05, 0.45)$: Pure single support (Left). Right foot must be airborne.
    - $\phi \in [0.45, 0.50)$: Right touchdown transition (double support allowed).
- **Phase II — Right Stance / Left Swing ($\phi \in [0.50, 1.00)$):**
  - Right leg is stance leg: supports robot weight, ground contact expected, horizontal slip penalized.
  - Left leg is swing leg: must lift above ground ($z_{\text{left}} > z_{\text{ground}}$) and advance forward ($v_{x, \text{left}} > 0$).
  - Sub-phases:
    - $\phi \in [0.50, 0.55)$: Right touchdown / weight transfer transition.
    - $\phi \in [0.55, 0.95)$: Pure single support (Right). Left foot must be airborne.
    - $\phi \in [0.95, 1.00)$: Left touchdown transition (double support allowed).

### 2.3 Policy Observation Vector (60 Dimensions)
The observation vector is expanded from 58 to 60 dimensions:
$$o_t = \left[ \omega_{\text{local}} \, (3), \, g_{\text{local}} \, (3), \, v_{\text{cmd}} \, (3), \, v_{\text{local}} \, (3), \, \Delta q \, (23), \, \dot{q} \, (23), \, \sin(2\pi \phi_t) \, (1), \, \cos(2\pi \phi_t) \, (1) \right] \in \mathbb{R}^{60}$$
Under History Convention B, observation history becomes $(5 \times 60)$.

---

## 3. Mathematical Reward Formulation

The step reward $r_t$ is computed as:
$$r_t = \left( r_{\text{track\_lin}} + r_{\text{track\_ang}} + r_{\text{swing\_clear}} + r_{\text{swing\_fwd}} + r_{\text{gait\_schedule}} + r_{\text{stance\_slip}} \right) \cdot u_t + r_{\text{height}} + r_{\text{roll\_pen}} + r_{\text{lat\_pen}} + r_{\text{alive}} + r_{\text{action}} + r_{\text{action\_rate}}$$

### 3.1 Velocity Tracking
Sharpened kernel ($\sigma^2 = 0.05$) to strongly penalize stationary hovering:
$$r_{\text{track\_lin}} = 1.0 \cdot \exp\left( - \frac{(v_{x, \text{local}} - v_{\text{cmd}, x})^2 + v_{y, \text{local}}^2}{0.05} \right)$$
$$r_{\text{track\_ang}} = 0.5 \cdot \exp\left( - \frac{(\omega_{z, \text{local}} - \omega_{\text{cmd}, z})^2}{0.05} \right)$$

### 3.2 Swing-Foot Clearance Reward ($r_{\text{swing\_clear}}$)
Let $z_{\text{ground}} = 0.036$ m (calibrated resting foot height). Let target swing clearance $h_{\text{target}} = 0.06$ m (6 cm).
- If $\phi \in [0, 0.5)$: Right foot is swing:
  $$r_{\text{swing\_clear}} = 0.25 \cdot \text{clip}\left( \frac{z_{\text{right}} - z_{\text{ground}}}{h_{\text{target}}}, 0, 1 \right)$$
- If $\phi \in [0.5, 1.0)$: Left foot is swing:
  $$r_{\text{swing\_clear}} = 0.25 \cdot \text{clip}\left( \frac{z_{\text{left}} - z_{\text{ground}}}{h_{\text{target}}}, 0, 1 \right)$$

### 3.3 Forward Foot Swing Velocity ($r_{\text{swing\_fwd}}$)
The swing foot must actively propel forward during its flight:
- If $\phi \in [0, 0.5)$: $v_{\text{swing}, x} = \dot{x}_{\text{right}}$
- If $\phi \in [0.5, 1.0)$: $v_{\text{swing}, x} = \dot{x}_{\text{left}}$
$$r_{\text{swing\_fwd}} = 0.20 \cdot \text{clip}\left( \frac{v_{\text{swing}, x}}{v_{\text{cmd}, x}}, 0, 1.5 \right)$$

### 3.4 Contact Schedule & Anti-Double-Support Penalty ($r_{\text{gait\_schedule}}$)
Foot contact is determined by $z_{\text{foot}} \le z_{\text{ground}} + 0.015$ m ($z \le 0.051$ m):
- During mid-swing ($\phi \in [0.10, 0.40]$ for Right, $\phi \in [0.60, 0.90]$ for Left):
  If the designated swing foot is in ground contact, apply a penalty:
  $$p_{\text{double\_support}} = -0.30$$
- If both feet are airborne simultaneously ($z_L > 0.055$ m and $z_R > 0.055$ m):
  $$p_{\text{flight}} = -0.40$$
$$r_{\text{gait\_schedule}} = p_{\text{double\_support}} + p_{\text{flight}}$$

### 3.5 Stance Foot Slip Penalty ($r_{\text{stance\_slip}}$)
The designated stance foot must grip the floor without dragging:
- If $\phi \in [0, 0.5)$: Stance foot is Left foot $\implies v_{\text{stance}, xy}^2 = \dot{x}_L^2 + \dot{y}_L^2$.
- If $\phi \in [0.5, 1.0)$: Stance foot is Right foot $\implies v_{\text{stance}, xy}^2 = \dot{x}_R^2 + \dot{y}_R^2$.
$$r_{\text{stance\_slip}} = -0.20 \cdot \text{clip}\left( v_{\text{stance}, xy}^2, 0, 1.0 \right)$$

### 3.6 Upright Gating & Postural Stability
- Continuous upright gate: $u_t = \text{clip}\left( \frac{R_{22} - 0.65}{1.0 - 0.65}, 0, 1 \right)$.
- Pelvis height: $r_{\text{height}} = 0.15 \cdot \exp\left( - \frac{(z_{\text{pelvis}} - 0.785)^2}{0.04} \right)$.
- Torso angular rate penalties: $r_{\text{roll\_pen}} = -0.05 \omega_{x, \text{local}}^2$, $r_{\text{lat\_pen}} = -0.10 v_{y, \text{local}}^2$.
- Action regularization: $r_{\text{action}} = -0.001 \sum a_i^2$, $r_{\text{action\_rate}} = -0.002 \sum (a_{t, i} - a_{t-1, i})^2$.
- Survival bonus: $r_{\text{alive}} = 0.05$.

---

## 4. Standing vs. Walking Return Comparison

| State / Behavior | $r_{\text{track}}$ | $r_{\text{swing\_clear}}$ | $r_{\text{swing\_fwd}}$ | $p_{\text{double\_support}}$ | $r_{\text{height}}$ | $r_{\text{alive}}$ | Step Total | 250-Step Cumulative |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Standing Still ($v=0$)** | 0.28 | 0.00 | 0.00 | -0.30 | 0.15 | 0.05 | **+0.18** | **~45** |
| **Stationary Swaying (Exp D)** | 0.55 | 0.00 | 0.00 | -0.30 | 0.15 | 0.05 | **+0.45** | **~112** |
| **True Alternating Walking** | 1.45 | 0.25 | 0.20 | 0.00 | 0.15 | 0.05 | **+2.10** | **~525** |

Under Experiment E, alternating walking achieves **$> 4.6\times$ higher return** than standing still, creating an unambiguous gradient favoring active stepping and foot lifting.
