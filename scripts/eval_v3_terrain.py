#!/usr/bin/env python3
"""Evaluate a periodic_v3 checkpoint on every category of the repository terrain.

For each terrain category x test case: 100 trials of 20 s with a fixed command,
scored with the same rules as the curriculum gate (scripts/run_v3_curriculum.py):
survival >= 90 %, error of the 1 s-averaged velocity <= max(0.08, 0.2 |v|), plus the
gait requirements for run / single-leg cases. The terrain is the existing one from
configs/terrain.yaml (not regenerated). Writes <out>/results.json and <out>/summary.md.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

# name: (command, fixed_mode, label)
CASES = {
    'stand': ((0., 0., 0.), None, 'stand'),
    'fwd0p5': ((0.5, 0., 0.), None, 'walk 0.5'),
    'fwd1p0': ((1.0, 0., 0.), None, 'walk 1.0'),
    'back0p4': ((-0.4, 0., 0.), None, 'back 0.4'),
    'left0p3': ((0., 0.3, 0.), None, 'side 0.3'),
    'turn': ((0.3, 0., 0.5), None, 'turn'),
    'run2p0': ((2.0, 0., 0.), None, 'run 2.0'),
    'stand_l': ((0., 0., 0.), 'stand_left', 'stand L'),
    'stand_r': ((0., 0., 0.), 'stand_right', 'stand R'),
    'hop_l': ((0., 0., 0.), 'hop_left', 'hop L'),
    'hop_r': ((0., 0., 0.), 'hop_right', 'hop R'),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--stage', type=Path, default=ROOT / 'configs/stages/periodic_v3_S4.json')
    p.add_argument('--terrain-config', type=Path, default=ROOT / 'configs/terrain.yaml')
    p.add_argument('--difficulty', type=float, default=0.5)
    p.add_argument('--no-shin-termination', action='store_true',
                   help='Disable shin-strike instant termination (keep torso/tilt/pelvis/lane checks)')
    p.add_argument('--categories', nargs='*', help='Default: all categories in the terrain config')
    p.add_argument('--cases', nargs='*', default=list(CASES))
    p.add_argument('--trials', type=int, default=100)
    p.add_argument('--batch', type=int, default=50, help='Trials run in parallel')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()

    import jax
    import numpy as np
    import yaml
    from src.envs.g1_m1 import EPISODE_LENGTH, evaluate_trial
    from src.envs.g1_v3 import V3Stage
    from src.envs.g1_v3_terrain import G1PeriodicV3Terrain
    from src.envs.m4_network import checkpoint_history, load_policy
    from run_v3_curriculum import GAIT_REQ, gait_ok, gate_threshold

    terrain_config = yaml.safe_load(a.terrain_config.read_text())
    stage = V3Stage.from_dict(json.loads(a.stage.read_text()))
    categories = a.categories or list(terrain_config['terrain']['stages'])
    policy = load_policy(a.checkpoint.resolve())
    history = checkpoint_history(a.checkpoint.resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    results_path = a.out / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    keys = jax.random.split(jax.random.PRNGKey(76123), a.trials)

    for category in categories:
        for name in a.cases:
            key = f'{category}/{name}'
            if key in results:
                continue
            cmd, mode, _ = CASES[name]
            if category == 'steep_slopes_obstacles' and cmd[0] < 0:
                pass  # backward on the steep lane walks downhill; kept as a test
            t0 = time.time()
            env = G1PeriodicV3Terrain(stage, terrain_config, a.difficulty, fixed_command=cmd,
                                      fixed_mode=mode, eval_category=category, history=history,
                                      shin_termination=not a.no_shin_termination)
            window = int(round(1.0 / env.dt))
            fn = jax.jit(jax.vmap(lambda k: evaluate_trial(env, policy, k, EPISODE_LENGTH, window_steps=window)))
            outs = [jax.device_get(fn(keys[i:i + a.batch])) for i in range(0, a.trials, a.batch)]
            length = np.concatenate([o[0] for o in outs])
            err1s = np.concatenate([o[2] for o in outs])
            g = np.concatenate([o[3] for o in outs]).reshape(-1, 5).sum(0)
            alive = max(int(length.sum()), 1)
            survival = float(np.mean(length == EPISODE_LENGTH))
            error = float(np.mean(err1s))
            flight, double = float(g[0]) / alive, float(g[1]) / alive
            touch = float(g[2]) / alive
            apex = float(g[3] / g[4]) if g[4] > 0 else 0.
            limit = gate_threshold(*cmd)
            req = GAIT_REQ.get(name, {})
            ok_gait = gait_ok(req, flight, double, touch, apex)
            results[key] = dict(category=category, case=name, command=list(cmd), mode=mode,
                                survival=survival, err1s=error, error_limit=limit, flight=flight,
                                double_support=double, lift_touch=touch, apex=apex,
                                gait_ok=ok_gait,
                                passed=survival >= 0.9 and error <= limit and ok_gait,
                                median_steps=int(np.median(length)), seconds=round(time.time() - t0, 1))
            results_path.write_text(json.dumps(results, indent=2))
            r = results[key]
            print(f'{key:38s} surv={survival:.2f} err1s={error:.3f} (<= {limit:.3f}) flight={flight:.3f} '
                  f'DS={double:.3f} touch={touch:.3f} apex={apex:.3f} passed={r["passed"]} '
                  f'[{r["seconds"]}s]', flush=True)

    # Summary table: one row per category, one column per case (survival %, pass mark).
    lines = [f'# Terrain evaluation — difficulty {a.difficulty}', '',
             f'Checkpoint: `{a.checkpoint}`', '',
             'Each cell: survival % / 1 s velocity error (m/s), ✅ = passes the gate rules.', '',
             '| Terrain | ' + ' | '.join(CASES[c][2] for c in a.cases) + ' | Passed |',
             '|---|' + '---|' * (len(a.cases) + 1)]
    for category in categories:
        cells, passed = [], 0
        for name in a.cases:
            r = results.get(f'{category}/{name}')
            if r is None:
                cells.append('—')
                continue
            passed += r['passed']
            cells.append(f"{'✅' if r['passed'] else '❌'} {100 * r['survival']:.0f}% / {r['err1s']:.2f}")
        lines.append(f'| {category} | ' + ' | '.join(cells) + f' | {passed}/{len(a.cases)} |')
    (a.out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
