#!/usr/bin/env python3
"""Temporal-context study: does a short observation history help under friction changes and pushes?

Models, all fine-tuned from the same base checkpoint with the same seeds, steps and stage:
  M1  current actor input (106)
  M2  + K x 93 inputs of fresh N(0, 1) noise (same parameter count as M3, no information)
  M3  + K x 93 history inputs (frames t-1 .. t-K of gyro, gravity, joint pos/vel, last action)
M2 / M3 start from the base checkpoint expanded with zero-weight inputs
(scripts/expand_obs_checkpoint.py), so all three start with identical behaviour;
a sanity evaluation checks this before any training.

Then every (model, seed) job is evaluated on the scenario x command matrix
(src.envs.g1_v3.EVAL_SCENARIOS) plus the S1-S3 gate cases at nominal friction
(retention). The base checkpoint is evaluated too ("before fine-tuning").
Results go to <run>/summary.json; scripts/analyze_temporal_study.py makes the
tables and plots.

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

MODELS = {'M1': None, 'M2': 'noise', 'M3': 'real'}
# (name, vx, vy, yaw, eval_mode): commands evaluated under every scenario.
STUDY_CASES = [('walk0p5', 0.5, 0, 0, None), ('walk1p0', 1.0, 0, 0, None), ('run2p0', 2.0, 0, 0, None)]
SCENARIOS = ('nominal', 'low_friction', 'friction_switch', 'push')
RETENTION = [c for s in ('S1', 'S2', 'S3') for c in CASES[s]]
SANITY_TOL = dict(survival=0.05, error=0.02)


def stopped(run):
    if (run / 'STOP').exists():
        log(run, 'STOP file found; halting (restart the same command to resume).')
        return True
    return False


def prepare_inits(run, a, state):
    """Init checkpoint per model; M2 / M3 are zero-weight expansions of the base."""
    base = a.base_checkpoint.resolve()
    inits = {'M1': str(base)}
    base_config = base.parent.parent / 'm1_config.json'
    for model, source in MODELS.items():
        if source is None or model not in a.models:
            continue
        root = run / 'inits' / model
        dst = root / 'checkpoints' / base.name
        if not dst.is_dir():
            cmd = [PY, str(ROOT / 'scripts/expand_obs_checkpoint.py'), '--src', str(base), '--dst', str(dst),
                   '--insert-at', '106', '--history-steps', str(a.history_steps)]
            if source == 'real':
                cmd.append('--stats-from-source')
            subprocess.run(cmd, check=True, cwd=ROOT)
            # Record the history so train.py evaluates / warm-starts with matching inputs.
            config = json.loads(base_config.read_text()) if base_config.is_file() else {}
            config.update(history=dict(steps=a.history_steps, source=source), reward_profile='periodic_v3',
                          expanded_from=str(base))
            (root / 'm1_config.json').write_text(json.dumps(config, indent=2) + '\n')
            log(run, f'{model}: expanded {base} -> {dst} ({source} history, K={a.history_steps})')
        inits[model] = str(dst)
    state['inits'] = inits
    save_state(run, state)


def sanity_check(run, a, state):
    """Before fine-tuning, M2 / M3 inits must behave like the base (zero-weight inputs).

    The networks are equal in exact arithmetic, but GPU matmuls (TF32) round differently
    for different input sizes (~1e-3 in the actions), and 20 s rollouts amplify that a
    little, so the check allows small differences (SANITY_TOL) instead of bitwise equality.
    """
    if state.get('sanity_ok'):
        return True
    case = [STUDY_CASES[0]]
    out = {}
    for model in a.models:
        d = run / 'sanity' / model
        d.mkdir(parents=True, exist_ok=True)
        out[model] = evaluate(run, d, Path(state['inits'][model]), a.stage, case,
                              extra_args=('--eval-scenario', 'nominal'), skip_done=True)[case[0][0]]
    ref = out[a.models[0]]
    for model, r in out.items():
        if 'survival' not in r or abs(r['survival'] - ref['survival']) > SANITY_TOL['survival'] \
                or abs(r['error'] - ref['error']) > SANITY_TOL['error']:
            log(run, f'SANITY FAILED: {model} {r} differs from {a.models[0]} {ref}. Halting.')
            return False
    log(run, f'Sanity OK on {case[0][0]}: ' + ', '.join(
        f'{m} survival {r["survival"]:.2f} err {r["error"]:.3f}' for m, r in out.items()))
    state['sanity_ok'] = True
    save_state(run, state)
    return True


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
        cmd = [PY, '-u', str(ROOT / 'scripts/train.py'), '--require-gpu', '--v3-stage', str(a.stage),
               '--policy-hidden', '512', '256', '128', '--value-hidden', '512', '256', '128', '--privileged-critic',
               '--num-envs', str(a.num_envs), '--num-minibatches', str(a.num_minibatches), '--checkpoints', '10',
               # Same seed per (seed, block) for every model: the models differ only in their inputs.
               '--seed', str(a.seed + 1000 * seed + block), '--gamma', str(a.gamma), '--log-training-metrics',
               '--steps', str(a.block_steps), '--restore', info['checkpoint'],
               '--history-steps', str(a.history_steps if MODELS[model] else 0),
               '--history-source', MODELS[model] or 'real', '--output-dir', str(block_dir / 'train')]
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
    eval_dir = run / job / 'eval'
    eval_dir.mkdir(parents=True, exist_ok=True)
    results = info.setdefault('results', {})
    for scenario in a.scenarios:
        if stopped(run):
            return False
        cases = list(STUDY_CASES)
        if scenario == 'nominal' and not a.skip_retention:
            cases += [c for c in RETENTION if c[0] not in {s[0] for s in STUDY_CASES}]
        cases = [c for c in cases if not a.cases or c[0] in a.cases]
        log(run, f'{job}: evaluating {scenario} ({len(cases)} cases)')
        results[scenario] = evaluate(run, eval_dir, Path(info['checkpoint']), a.stage, cases,
                                     extra_args=('--eval-scenario', scenario), prefix=f'{scenario}__',
                                     skip_done=True)
        save_state(run, state)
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
        eval_dir = run / job / f'eval_block{block:02d}'
        eval_dir.mkdir(parents=True, exist_ok=True)
        results = by_block.setdefault(str(block), {})
        for scenario in a.scenarios:
            if stopped(run):
                return False
            if scenario in results:
                continue
            cases = [c for c in STUDY_CASES if not a.cases or c[0] in a.cases]
            log(run, f'{job}: evaluating block {block} checkpoint, {scenario}')
            results[scenario] = evaluate(run, eval_dir, Path(ckpt), a.stage, cases,
                                         extra_args=('--eval-scenario', scenario), prefix=f'{scenario}__',
                                         skip_done=True)
            save_state(run, state)
    return True


def write_summary(run, a, state):
    summary = dict(models={m: MODELS[m] for m in a.models}, history_steps=a.history_steps,
                   base_checkpoint=str(a.base_checkpoint.resolve()), stage=str(a.stage), blocks=a.blocks,
                   block_steps=a.block_steps, scenarios=list(a.scenarios),
                   jobs={job: dict(model=i['model'], seed=i['seed'], blocks=i['blocks'], checkpoint=i['checkpoint'],
                                   results=i.get('results', {}),
                                   results_by_block=i.get('results_by_block', {}))
                         for job, i in state['jobs'].items()})
    (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    log(run, f'Wrote {run / "summary.json"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--base-checkpoint', type=Path, required=True,
                   help='Checkpoint step directory with a 106-dim actor input (e.g. the S3 checkpoint)')
    p.add_argument('--stage', type=Path, default=ROOT / 'configs/stages/periodic_v3_T_robust.json')
    p.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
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
    p.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument('--cases', nargs='*', help='Only these case names (quick runs), e.g. walk0p5')
    p.add_argument('--skip-retention', action='store_true', help='No S1-S3 gate cases at nominal friction')
    p.add_argument('--no-base-eval', action='store_true', help='Do not evaluate the base checkpoint')
    a = p.parse_args()
    if a.seeds < 1 or a.blocks < 1 or not 1 <= a.history_steps <= 64:
        p.error('--seeds and --blocks must be positive, --history-steps in [1, 64]')
    a.stage = a.stage.resolve()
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
        if state['args']['history_steps'] != a.history_steps or state['args']['base_checkpoint'] != \
                str(a.base_checkpoint.resolve()):
            raise SystemExit('state.json was made with another base checkpoint or history length')
        log(run, 'Resuming temporal study')
    else:
        state = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
                     | {'base_checkpoint': str(a.base_checkpoint.resolve())}, jobs={})
        save_state(run, state)

    prepare_inits(run, a, state)
    if not sanity_check(run, a, state):
        return 2
    # Interleave models within a seed so a partial study is still a balanced comparison.
    jobs = [] if a.no_base_eval else ['base']
    state['jobs'].setdefault('base', dict(model='M1', seed=-1, blocks=0, checkpoint=state['inits']['M1']))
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
        missing = [s for s in a.scenarios if s not in info.get('results', {})]
        if (not info.get('evaluated') or missing) and not evaluate_job(run, a, state, job):
            return 1
        if not intermediate_evals(run, a, state, job):
            return 1
        write_summary(run, a, state)
    log(run, 'Temporal study DONE.')
    return 0


if __name__ == '__main__':
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path.home() / '.cache/jax'))
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false')
    sys.exit(main())
