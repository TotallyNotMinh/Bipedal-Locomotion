#!/usr/bin/env python3
"""Model comparison study: flat ground (friction changes, pushes) or terrain.

Models, all fine-tuned from the same base checkpoint with the same seeds, steps and stage:
  M1        current actor input (106)
  M2        + K x 93 inputs of fresh N(0, 1) noise (same parameter count as M3, no information)
  M3        + K x 93 history inputs (frames t-1 .. t-K of gyro, gravity, joint pos/vel, last action)
  M_oracle  + the 35-point terrain height scan (terrain stages only)
New inputs start as zero-weight expansions of the base checkpoint
(scripts/expand_obs_checkpoint.py), so all models start with identical behaviour;
a sanity evaluation checks this before any training.

Flat ground (stage without ``terrain``, e.g. T_robust): every (model, seed) job is evaluated
on the scenario x command matrix (src.envs.g1_v3.EVAL_SCENARIOS) plus the S1-S3 gate cases
at nominal friction (retention).

Terrain (stage with ``terrain``, e.g. T_terrain, docs/PLAN.md section 5): the critic also gets
the height scan (every model's init is expanded with it), and every job is evaluated walking
straight at ``--terrain-speed`` on one 48 m tile per case: flat plus every other terrain type
at each of ``--terrain-difficulties`` (default 0.5, 1 = hardest training level, 4/3 = harder
than training): 19 cases, nominal friction, no pushes. Results also record the distance walked.

The base checkpoint is evaluated too ("before fine-tuning"). Results go to <run>/summary.json;
scripts/analyze_temporal_study.py makes the flat-ground tables and plots.

Restartable: progress is kept in <run>/state.json; a file named STOP in the run
directory halts the study after the current training block or evaluation.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from run_v3_curriculum import CASES, PY, evaluate, latest_checkpoint, log, save_state  # noqa: E402

# Model -> history source (None: no history inputs).
MODELS = {'M1': None, 'M2': 'noise', 'M3': 'real', 'M_oracle': None}
SCAN_MODELS = {'M_oracle'}  # actor also gets the height scan
FLAT_MODELS = ['M1', 'M2', 'M3']
# (name, vx, vy, yaw, eval_mode): commands evaluated under every scenario.
STUDY_CASES = [('walk0p5', 0.5, 0, 0, None), ('walk1p0', 1.0, 0, 0, None), ('run2p0', 2.0, 0, 0, None)]
SCENARIOS = ('nominal', 'low_friction', 'friction_switch', 'push')
RETENTION = [c for s in ('S1', 'S2', 'S3') for c in CASES[s]]
SANITY_TOL = dict(survival=0.05, error=0.02)
TERRAIN_EVAL_TYPES = ('slope_up', 'slope_down', 'rough', 'rough_slope', 'stairs_up', 'stairs_down')
TERRAIN_DIFFICULTIES = (0.5, 1.0, 4 / 3)


def stopped(run):
    if (run / 'STOP').exists():
        log(run, 'STOP file found; halting (restart the same command to resume).')
        return True
    return False


def terrain_cases(difficulties):
    """(name, type, difficulty): flat once, then every other type at every difficulty."""
    cases = [('flat', 'flat', 0.)]
    for kind in TERRAIN_EVAL_TYPES:
        for d in difficulties:
            cases.append((f'{kind}_d{d:.2f}'.replace('.', 'p'), kind, float(d)))
    return cases


def eval_sets(a, retention):
    """(result key, cases, train.py args, prefix) of one evaluation pass, in order."""
    if a.terrain:
        for name, kind, d in terrain_cases(a.terrain_difficulties):
            if a.cases and name not in a.cases:
                continue
            yield 'terrain', [(name, a.terrain_speed, 0, 0, None)], \
                ('--eval-scenario', 'nominal', '--eval-terrain', kind, repr(d)), 'terrain__'
        return
    for scenario in a.scenarios:
        cases = list(STUDY_CASES)
        if retention and scenario == 'nominal' and not a.skip_retention:
            cases += [c for c in RETENTION if c[0] not in {s[0] for s in STUDY_CASES}]
        cases = [c for c in cases if not a.cases or c[0] in a.cases]
        yield scenario, cases, ('--eval-scenario', scenario), f'{scenario}__'


def missing_results(a, results, retention=True):
    return [c[0] for key, cases, _, _ in eval_sets(a, retention) for c in cases if c[0] not in results.get(key, {})]


def run_evals(run, a, eval_dir, checkpoint, results, state, label, retention=True):
    eval_dir.mkdir(parents=True, exist_ok=True)
    for key, cases, extra, prefix in eval_sets(a, retention):
        if stopped(run):
            return False
        if all(c[0] in results.get(key, {}) for c in cases):
            continue
        log(run, f'{label}: evaluating {key} ({", ".join(c[0] for c in cases)})')
        results.setdefault(key, {}).update(evaluate(run, eval_dir, Path(checkpoint), a.stage, cases,
                                                    extra_args=extra, prefix=prefix, skip_done=True))
        save_state(run, state)
    return True


def expand_command(a, model, base, dst):
    """expand_obs_checkpoint.py call for ``model``'s init, or None if it is the base itself."""
    source, scan = MODELS[model], model in SCAN_MODELS
    if source is None and not scan and not a.terrain:
        return None
    cmd = [PY, str(ROOT / 'scripts/expand_obs_checkpoint.py'), '--src', str(base), '--dst', str(dst)]
    if source is not None:
        cmd += ['--insert-at', '106', '--history-steps', str(a.history_steps)]
        if source == 'real':
            cmd.append('--stats-from-source')
    if scan:
        cmd.append('--actor-scan')
    if a.terrain:
        cmd += ['--critic-scan', '--terrain-stage', str(a.stage)]
    return cmd


def model_history(a, model):
    source = MODELS[model]
    return dict(steps=a.history_steps if source else 0, source=source or 'real', scan=model in SCAN_MODELS)


def prepare_inits(run, a, state):
    """Init checkpoint per model; zero-weight expansions of the base where inputs are added."""
    base = a.base_checkpoint.resolve()
    inits = {}
    base_config = base.parent.parent / 'm1_config.json'
    for model in dict.fromkeys(['M1', *a.models]):
        root = run / 'inits' / model
        dst = root / 'checkpoints' / base.name
        cmd = expand_command(a, model, base, dst)
        if cmd is None:
            inits[model] = str(base)
            continue
        if not dst.is_dir():
            subprocess.run(cmd, check=True, cwd=ROOT)
            # Record the inputs so train.py evaluates / warm-starts with matching observations.
            config = json.loads(base_config.read_text()) if base_config.is_file() else {}
            config.update(history=model_history(a, model), reward_profile='periodic_v3', expanded_from=str(base))
            (root / 'm1_config.json').write_text(json.dumps(config, indent=2) + '\n')
            log(run, f'{model}: expanded {base} -> {dst} ({" ".join(cmd[6:])})')
        inits[model] = str(dst)
    state['inits'] = inits
    save_state(run, state)


def sanity_case(a):
    """(cases, train.py args) of the before-training equality check."""
    if a.terrain:
        return [('flat', a.terrain_speed, 0, 0, None)], ('--eval-scenario', 'nominal', '--eval-terrain', 'flat', '0')
    return [STUDY_CASES[0]], ('--eval-scenario', 'nominal')


def sanity_check(run, a, state):
    """Before fine-tuning, the expanded inits must behave like the base (zero-weight inputs).

    The networks are equal in exact arithmetic, but GPU matmuls (TF32) round differently
    for different input sizes (~1e-3 in the actions), and 20 s rollouts amplify that a
    little, so the check allows small differences (SANITY_TOL) instead of bitwise equality.
    """
    # Per model, so a later run with more models (pilot -> main study) checks the new ones.
    passed = state.setdefault('sanity_passed', list(a.models) if state.get('sanity_ok') else [])
    if all(m in passed for m in a.models):
        return True
    case, extra = sanity_case(a)
    out = {}
    for model in dict.fromkeys([a.models[0], *passed, *a.models]):
        d = run / 'sanity' / model
        d.mkdir(parents=True, exist_ok=True)
        out[model] = evaluate(run, d, Path(state['inits'][model]), a.stage, case,
                              extra_args=extra, skip_done=True)[case[0][0]]
    ref_model = next(iter(out))
    ref = out[ref_model]
    for model, r in out.items():
        if 'survival' not in r or abs(r['survival'] - ref['survival']) > SANITY_TOL['survival'] \
                or abs(r['error'] - ref['error']) > SANITY_TOL['error']:
            log(run, f'SANITY FAILED: {model} {r} differs from {ref_model} {ref}. Halting.')
            return False
    log(run, f'Sanity OK on {case[0][0]}: ' + ', '.join(
        f'{m} survival {r["survival"]:.2f} err {r["error"]:.3f}' for m, r in out.items()))
    state['sanity_passed'] = list(out)
    state['sanity_ok'] = True
    save_state(run, state)
    return True


def train_command(a, model, seed, block, checkpoint, out):
    source = MODELS[model]
    cmd = [PY, '-u', str(ROOT / 'scripts/train.py'), '--require-gpu', '--v3-stage', str(a.stage),
           '--policy-hidden', '512', '256', '128', '--value-hidden', '512', '256', '128', '--privileged-critic',
           '--num-envs', str(a.num_envs), '--num-minibatches', str(a.num_minibatches), '--checkpoints', '10',
           # Same seed per (seed, block) for every model: the models differ only in their inputs.
           '--seed', str(a.seed + 1000 * seed + block), '--gamma', str(a.gamma), '--log-training-metrics',
           '--steps', str(a.block_steps), '--restore', str(checkpoint),
           '--history-steps', str(a.history_steps if source else 0),
           '--history-source', source or 'real', '--output-dir', str(out)]
    if model in SCAN_MODELS:
        cmd.append('--terrain-scan')
    return cmd


def train_job(run, a, state, job):
    info = state['jobs'][job]
    model, seed = info['model'], info['seed']
    while info['blocks'] < a.blocks:
        if stopped(run):
            return False
        block = info['blocks'] + 1
        block_dir = run / job / f'block{block:02d}'
        if block_dir.exists():
            block_dir.rename(block_dir.with_name(block_dir.name + f'_failed_{int(time.time())}'))
        block_dir.mkdir(parents=True)
        cmd = train_command(a, model, seed, block, info['checkpoint'], block_dir / 'train')
        log(run, f'{job} block {block}/{a.blocks}: training {a.block_steps:,} steps from {info["checkpoint"]}')
        with (block_dir / 'train.log').open('w') as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        if code:
            log(run, f'{job}: training failed (exit {code}); see {block_dir / "train.log"}. Halting.')
            return False
        info.update(blocks=block, checkpoint=str(latest_checkpoint(block_dir / 'train')))
        save_state(run, state)
    return True


def evaluate_job(run, a, state, job):
    info = state['jobs'][job]
    if not run_evals(run, a, run / job / 'eval', info['checkpoint'], info.setdefault('results', {}), state, job):
        return False
    info['evaluated'] = True
    save_state(run, state)
    return True


def intermediate_evals(run, a, state, job):
    """--eval-blocks: evaluate the checkpoints of earlier blocks too (results_by_block)."""
    info = state['jobs'][job]
    if job == 'base':
        return True
    by_block = info.setdefault('results_by_block', {})
    for block in a.eval_blocks:
        if block >= info['blocks']:
            continue  # the final block is the main evaluation
        ckpt = latest_checkpoint(run / job / f'block{block:02d}' / 'train')
        if not run_evals(run, a, run / job / f'eval_block{block:02d}', ckpt, by_block.setdefault(str(block), {}),
                         state, f'{job} block {block}', retention=False):
            return False
    return True


def write_summary(run, a, state):
    summary = dict(models={m: model_history(a, m) for m in a.models}, history_steps=a.history_steps,
                   base_checkpoint=str(a.base_checkpoint.resolve()), stage=str(a.stage), blocks=a.blocks,
                   block_steps=a.block_steps, scenarios=['terrain'] if a.terrain else list(a.scenarios),
                   terrain=dict(speed=a.terrain_speed, difficulties=list(a.terrain_difficulties),
                                cases=[dict(name=n, type=k, difficulty=d)
                                       for n, k, d in terrain_cases(a.terrain_difficulties)]) if a.terrain else None,
                   jobs={job: dict(model=i['model'], seed=i['seed'], blocks=i['blocks'], checkpoint=i['checkpoint'],
                                   results=i.get('results', {}),
                                   results_by_block=i.get('results_by_block', {}))
                         for job, i in state['jobs'].items()})
    (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    log(run, f'Wrote {run / "summary.json"}')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--base-checkpoint', type=Path, required=True,
                   help='Checkpoint step directory with a 106-dim actor input (e.g. the S3 checkpoint)')
    p.add_argument('--stage', type=Path, default=ROOT / 'configs/stages/periodic_v3_T_robust.json')
    p.add_argument('--models', nargs='+', choices=list(MODELS),
                   help='Default: M1 M2 M3 (flat stage) or all four (terrain stage)')
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--history-steps', type=int, default=5)
    p.add_argument('--blocks', type=int, default=2, help='Fine-tuning blocks per job')
    p.add_argument('--eval-blocks', type=int, nargs='*', default=[],
                   help='Also evaluate the checkpoints after these blocks (e.g. 2 4), for a training-length curve')
    p.add_argument('--block-steps', type=int, default=49_152_000)
    p.add_argument('--num-envs', type=int, default=8192)
    p.add_argument('--num-minibatches', type=int, default=32)
    p.add_argument('--gamma', type=float,
                   help="Discount; default: the base checkpoint's (m1_config ppo.discounting), else 0.99")
    p.add_argument('--seed', type=int, default=7000)
    p.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS),
                   help='Flat stages: evaluation scenarios')
    p.add_argument('--terrain-speed', type=float, default=0.6, help='Terrain stages: forward command (m/s)')
    p.add_argument('--terrain-difficulties', type=float, nargs='+', default=list(TERRAIN_DIFFICULTIES),
                   help='Terrain stages: evaluation difficulties of every non-flat type')
    p.add_argument('--cases', nargs='*', help='Only these case names (quick runs), e.g. walk0p5 or flat')
    p.add_argument('--skip-retention', action='store_true', help='No S1-S3 gate cases at nominal friction')
    p.add_argument('--no-base-eval', action='store_true', help='Do not evaluate the base checkpoint')
    a = p.parse_args(argv)
    if a.seeds < 1 or a.blocks < 1 or not 1 <= a.history_steps <= 64:
        p.error('--seeds and --blocks must be positive, --history-steps in [1, 64]')
    a.stage = a.stage.resolve()
    try:
        a.terrain = json.loads(a.stage.read_text()).get('terrain') is not None
    except (OSError, ValueError) as exc:
        p.error(f'cannot read --stage: {exc}')
    a.models = a.models or (list(MODELS) if a.terrain else FLAT_MODELS)
    if not a.terrain and SCAN_MODELS & set(a.models):
        p.error('M_oracle needs a terrain stage')
    if not 0 < a.terrain_speed <= 2 or not all(0 <= d <= 2 for d in a.terrain_difficulties):
        p.error('--terrain-speed must be in (0, 2], --terrain-difficulties in [0, 2]')
    return a


def main():
    a = parse_args()
    if a.gamma is None:
        # Fine-tune with the base's discount so the critic's value scale stays the same.
        base_config = a.base_checkpoint.resolve().parent.parent / 'm1_config.json'
        recorded = json.loads(base_config.read_text()).get('ppo', {}) if base_config.is_file() else {}
        a.gamma = float(recorded.get('discounting', 0.99))
    run = a.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / 'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        old = state['args']
        if old['history_steps'] != a.history_steps or old['base_checkpoint'] != str(a.base_checkpoint.resolve()) \
                or old.get('terrain', False) != a.terrain:
            raise SystemExit('state.json was made with another base checkpoint, history length or stage type')
        log(run, 'Resuming study')
    else:
        state = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
                     | {'base_checkpoint': str(a.base_checkpoint.resolve())}, jobs={})
        save_state(run, state)

    prepare_inits(run, a, state)
    if not sanity_check(run, a, state):
        return 2
    # Interleave models within a seed so a partial study is still a balanced comparison.
    jobs = [] if a.no_base_eval else ['base']
    # The base is evaluated unexpanded: evaluation never feeds the critic.
    state['jobs'].setdefault('base', dict(model='M1', seed=-1, blocks=0, checkpoint=str(a.base_checkpoint.resolve())))
    for seed in range(a.seeds):
        for model in a.models:
            job = f'{model}_s{seed}'
            state['jobs'].setdefault(job, dict(model=model, seed=seed, blocks=0, checkpoint=state['inits'][model]))
            jobs.append(job)
    save_state(run, state)
    for job in jobs:
        info = state['jobs'][job]
        if job != 'base' and not train_job(run, a, state, job):
            return 1
        if (not info.get('evaluated') or missing_results(a, info.get('results', {}))) \
                and not evaluate_job(run, a, state, job):
            return 1
        if not intermediate_evals(run, a, state, job):
            return 1
        write_summary(run, a, state)
    log(run, 'Study DONE.')
    return 0


if __name__ == '__main__':
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path.home() / '.cache/jax'))
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false')
    sys.exit(main())
