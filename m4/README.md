# M4 – best results (Unitree G1, M4 history-encoder policy, MJX PPO)

This folder collects the best results of the M4 work (Experiments F, G, I, J and the zero-shot terrain test),
copied from `results/kaggle_experiment_{f,g,i,j,j_eval}/` and `results/terrain_eval_zero_shot/`. The originals are unchanged.
Technical write-up: `docs/phase4_experiment_f_fixes.md` (sections 1–14).

**Status (2026-11-29).** Experiments F–J are done. Experiment K (code, configs and notebook are in this repo) was still
running on Kaggle when this was written, so it has **no results yet**. Older reports that list
Experiment I as waiting to run are superseded by the numbers below.

**Recommended policies:** terrain 1–4: `policies/terrain/j_scan_best.pkl` (one policy for all four);
flat ground: `policies/i_flat_gait_final.pkl`. The flat policy has the most symmetric gait so far
(its fall rate was not measured; see below).

## Headline numbers

| Policy | Flat distance in 10 s (target 3.75 m) | Falls | Left / right step | Step asymmetry |
|---|---|---|---|---|
| F walk (first walking policy) | 4.21 m | 0/8 | – | 112 % |
| G seed 42 (upper-body + gait-style rewards) | 3.94 m | 0/8 | – | – |
| G seed 1 | 4.03 m | 0/8 | 0.120 / 0.216 m | 56 % |
| I flat best (symmetry loss + heading command) | 4.50 m | 0/8 | 0.223 / 0.152 m | 38 % |
| I flat final | – | – | 0.211 / 0.159 m | 28 % |

The I flat best checkpoint is the one picked by eval distance (render: 3/3 episodes, 4.50 m, 0 falls). The final
checkpoint was not run through the 8-episode eval, so it has no distance or fall figure here; it is recommended
because its gait is the most symmetric.

Terrain (episodes out of 3 surviving 20 s on the policy's own terrain, d = 0 / 0.5 / 1):

| Terrain | G seed 1 zero-shot | Experiment I (one policy per terrain) |
|---|---|---|
| gentle_slopes | 3 · 0 · 0 | 3 · 0 · 0 |
| rolling_hills | 3 · 0 · 0 | 3 · 1 · 0 |
| rough_terrain | 1 · 0 · 0 | 3 · 0 · 0 |
| steep_slopes_obstacles | 0 · 0 · 0 | 0 · 3 · 0 |

The Experiment I terrain policies (superseded by J below) are **not** good walkers yet. The curriculum collapsed to the
easiest level, and on slopes the robot learned to mostly stand still (steep d = 0.5 survives but advances only
1.4 m in 20 s). See docs §12 for the diagnosis and next steps.

### Experiment J: one policy for terrains 1–4

Survival out of 9 (3 unseen terrain seeds x 3 spawns, 20 s, CPU MuJoCo), shown as d = 0.5 / d = 1:

| Terrain | scan, MuJoCo 4.0.1 | blind, 4.0.1 | scan, MuJoCo 3.4.0 | blind, 3.4.0 |
|---|---|---|---|---|
| gentle_slopes | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 |
| rolling_hills | 9 / 9 | 9 / 9 | 9 / 8 | 9 / 9 |
| rough_terrain | 9 / 9 | 9 / 9 | 9 / **0** | 9 / **0** |
| steep_slopes_obstacles | 9 / **4** | 7 / **1** | 6 / **0** | 5 / **0** |

Open problems: steep at d = 1 still falls, and the result depends on the library stack (rough d = 1: 9/9 vs 0/9; MuJoCo
version is the likely, unproven cause). gentle_slopes has no random component, so its seeds are one terrain. One training
seed per variant. The `j_*_eval.json` files and J videos use the training terrain seed 42 and are not held-out evidence;
the table comes from `metrics/terrain/j_eval_unseen_seeds/` (`A_` = MuJoCo 4.0.1, `B_` = 3.4.0). `j_*_final.pkl` was not evaluated.

## Contents

| Folder | What | Files |
|---|---|---|
| `policies/` | flat-ground checkpoints (params + `env_config`) | `i_flat_gait_final.pkl` (recommended), `i_flat_gait_best.pkl`, `g_style_s1_best.pkl`, `g_style_s42_best.pkl`, `f_walk_best.pkl` |
| `policies/terrain/` | best checkpoint per README terrain (Experiment I) | `i_<terrain>_best.pkl` × 4; Experiment J: `j_scan_best.pkl` (recommended), `j_blind_best.pkl`, `j_*_final.pkl` |
| `videos/` | flat-ground rollouts (MuJoCo render, 10 s episodes) | `i_flat_gait_best.mp4`, `g_style_s1_best.mp4`, `g_style_s42_best.mp4`, `f_walk_best.mp4`, `f_noref_ablation.mp4` (no kinematic reference: shuffles) |
| `videos/terrain/` | terrain rollouts at d = 0.5 and 1 | `i_<terrain>.mp4` × 4, `g_s1_zero_shot_all_terrains_d05.mp4`, `j_{scan,blind}_<terrain>.mp4` × 8, `j_scan_4_terrains.mp4` (montage) |
| `plots/` | summary and learning curves | `flat_gait_summary.png`, `terrain_survival_before_after.png`, `f_learning_curves.png`, `g_learning_curves.png`, `i_learning_curves.png`, `j_learning_curves.png` |
| `metrics/` | train summaries, per-iteration metrics (`*_metrics.jsonl`), render metrics, `gait_symmetry_G_vs_I.json` | |
| `metrics/terrain/` | CPU-MuJoCo terrain evaluations (Experiment I and zero-shot F / G) | |
| `configs/` | exact YAML configs of these runs | |
| `logs/` | Kaggle training / evaluation logs | |

## Reproduce from the project root

```bash
# flat-ground video + metrics
python scripts/render_experiment_e.py --checkpoint m4/policies/i_flat_gait_final.pkl \
    --output-video results/demo/i_flat_final.mp4 --output-metrics results/demo/i_flat_final.json --episodes 3
# left/right gait symmetry
python scripts/analyze_gait_symmetry.py m4/policies/g_style_s1_best.pkl m4/policies/i_flat_gait_final.pkl
# one terrain policy on its own terrain (CPU MuJoCo)
python scripts/eval_terrain_cpu.py --checkpoint m4/policies/terrain/i_rough_terrain_best.pkl \
    --categories rough_terrain --difficulties 0.0 0.5 1.0 --video results/demo/rough.mp4
```

Training: `scripts/build_experiment_i_notebook.py` builds the Kaggle notebook (GPU T4 x2). The warm start is the
Experiment G seed-1 checkpoint, read from the Kaggle notebook output *Unitree G1 M4 Experiment G Style*.
