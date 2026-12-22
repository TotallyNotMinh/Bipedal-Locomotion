#!/usr/bin/env python3
"""Gate-driven periodic_v3 curriculum S1 -> S4 (plan section 6; S5 removed 2026-12-16).

Each stage trains in fixed blocks warm-started from the previous checkpoint,
then evaluates the stage's gate cases plus all earlier cases (retention).
A stage is promoted only when every case passes; it stops early when
``--patience`` blocks bring no improvement, or after ``--max-blocks``.

Gate v2 (since 2026-12-05) uses the error of the ~1 s gait-averaged velocity
(instantaneous error is still logged). Gate v1 (simpler than plan 7.1, which also needs signed progress/drift):
  survival >= 90/100 trials of 20 s, and mean velocity error (falls count as
  1.5 m/s) <= max(0.08, 0.2 * |command|).

State is kept in <run>/state.json so the supervisor can be restarted; a file
named STOP in the run directory halts it after the current block.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# (name, vx, vy, yaw, eval_mode)
CASES = {
    'S1': [('stand', 0, 0, 0, None), ('fwd0p2', 0.2, 0, 0, None), ('fwd0p5', 0.5, 0, 0, None)],
    'S2': [('fwd1p0', 1.0, 0, 0, None), ('back0p4', -0.4, 0, 0, None), ('left0p3', 0, 0.3, 0, None),
           ('turn', 0.3, 0, 0.5, None)],
    'S3': [('run2p0', 2.0, 0, 0, None)],
    # v3.7 (2026-12-06): S4 = single-leg stand and single-leg hop on each foot.
    'S4': [('stand_l', 0, 0, 0, 'stand_left'), ('stand_r', 0, 0, 0, 'stand_right'),
           ('hop_l', 0, 0, 0, 'hop_left'), ('hop_r', 0, 0, 0, 'hop_right')],
}
ORDER = ['S1', 'S2', 'S3', 'S4']
# Gait-shape requirements (2026-12-05): a run must be a run, not a fast walk.
# At 2.0 m/s the reward clock asks duty ~0.38, i.e. ~0.24 flight per cycle.
# A hop (duty 0.45, feet together) needs real flight and almost no single support;
# without this, standing still would pass hop0.
GAIT_REQ = {'run2p0': dict(min_flight=0.10, max_double_support=0.05),
            'hop0': dict(min_flight=0.20, max_single_support=0.15),
            'hop0p4': dict(min_flight=0.20, max_single_support=0.15),
            # Single-leg: the lifted foot must stay up; hops need flight and stair-like height.
            'stand_l': dict(max_lift_touch=0.02), 'stand_r': dict(max_lift_touch=0.02),
            'hop_l': dict(max_lift_touch=0.05, min_flight=0.25, min_apex=0.10),
            'hop_r': dict(max_lift_touch=0.05, min_flight=0.25, min_apex=0.10)}


def gait_ok(req, flight, double, lift_touch=None, apex=None):
    if not req:
        return True
    if flight is None or double is None:
        return False
    if ('max_lift_touch' in req and (lift_touch is None or lift_touch > req['max_lift_touch'])) or \
            ('min_apex' in req and (apex is None or apex < req['min_apex'])):
        return False
    single = 1. - flight - double
    return (flight >= req.get('min_flight', 0.) and double <= req.get('max_double_support', 1.)
            and single <= req.get('max_single_support', 1.))


def gate_threshold(vx, vy, yaw):
    return max(0.08, 0.2 * math.hypot(vx, vy))


def log(run, msg):
    line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
    print(line, flush=True)
    with (run / 'curriculum.log').open('a') as f:
        f.write(line + '\n')


def save_state(run, state):
    tmp = run / 'state.json.tmp'
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(run / 'state.json')


def latest_checkpoint(train_dir):
    cks = sorted((train_dir / 'checkpoints').glob('[0-9]*'))
    if not cks:
        raise RuntimeError(f'No checkpoint in {train_dir}')
    return cks[-1].resolve()


def evaluate(run, block_dir, checkpoint, stage_file, cases, extra_args=(), prefix='eval_', skip_done=False):
    """Gate evaluation of ``cases``; ``extra_args`` go to train.py (e.g. --eval-scenario).

    With ``skip_done`` a case whose tracking.json already exists is read, not re-run."""
    results = {}
    for name, vx, vy, yaw, mode in cases:
        out = block_dir / f'{prefix}{name}'
        cmd = [PY, '-u', str(ROOT / 'scripts/train.py'), '--eval-only', '--require-gpu',
               '--restore', str(checkpoint), '--v3-stage', str(stage_file),
               '--eval-command', str(vx), str(vy), str(yaw), '--output-dir', str(out), *extra_args]
        if mode:
            cmd += ['--eval-mode', mode]
        if skip_done and (out / 'tracking.json').is_file():
            code = 0
        else:
            if skip_done and out.exists():
                out.rename(out.with_name(out.name + f'_partial_{int(time.time())}'))
            with (block_dir / f'{prefix}{name}.log').open('w') as f:
                code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        if code:
            results[name] = dict(error=f'exit {code}', passed=False)
            continue
        report = json.loads((out / 'tracking.json').read_text())
        lengths = sorted(t['survived_steps'] for t in report['per_trial'])
        survival, inst = report['survival_rate'], report['mean_tracking_error_mps']
        # Gate v2 (2026-12-05, user-approved): error of the ~1 s gait-averaged velocity,
        # so intra-stride sway of a human-like gait does not count as tracking error.
        error = report.get('mean_avg1s_tracking_error_mps', inst)
        limit = gate_threshold(vx, vy, yaw)
        flight, double = report.get('flight_fraction'), report.get('double_support_fraction')
        req = GAIT_REQ.get(name, {})
        touch, apex = report.get('lift_touch_fraction'), report.get('mean_swing_apex_m')
        gait_ok_ = gait_ok(req, flight, double, touch, apex)
        results[name] = dict(survival=survival, error=error, inst_error=inst, error_limit=limit,
                             flight=flight, double_support=double, lift_touch=touch, apex=apex,
                             gait_ok=gait_ok_,
                             distance=report.get('mean_distance_m'),
                             recovered_fraction=report.get('recovered_fraction'),
                             mean_recovery_s=report.get('mean_recovery_s'),
                             median_steps=lengths[len(lengths) // 2],
                             passed=report['trials'] == 100 and survival >= 0.9 and error <= limit and gait_ok_)
        log(run, f'  eval {name}: survival={survival:.2f} median={results[name]["median_steps"]} '
                 f'err1s={error:.3f} (<= {limit:.3f}) inst={inst:.3f} '
                 f'flight={flight if flight is None else round(flight, 3)} '
                 f'DS={double if double is None else round(double, 3)} '
                 f'touch={touch if touch is None else round(touch, 3)} '
                 f'apex={apex if apex is None else round(apex, 3)}{"" if gait_ok_ else " GAIT-FAIL"} passed={results[name]["passed"]}'
                 + (f' dist={results[name]["distance"]:.2f}m' if results[name]['distance'] is not None else ''))
    return results


def score(results):
    ok = [r for r in results.values() if 'survival' in r]
    if not ok:
        return (-1, 0., -9.)
    return (sum(r['passed'] for r in ok), sum(r['survival'] for r in ok) / len(ok),
            -sum(min(r['error'], 1.5) for r in ok) / len(ok))


def improved(new, best):
    if best is None:
        return True
    return new[0] > best[0] or new[1] > best[1] + 0.02 or new[2] > best[2] + 0.01


def train_block(run, a, state, stage, stage_file):
    """Trains the next block; returns its final checkpoint, or None on failure."""
    state['block'] += 1
    block_dir = run / f'{stage}_block{state["block"]:02d}'
    if block_dir.exists():
        # A crashed block: keep it for inspection, retry in a fresh directory.
        block_dir.rename(block_dir.with_name(block_dir.name + f'_failed_{int(time.time())}'))
    block_dir.mkdir()
    cmd = [PY, '-u', str(ROOT / 'scripts/train.py'), '--require-gpu',
           '--v3-stage', str(stage_file), '--policy-hidden', '512', '256', '128',
           '--value-hidden', '512', '256', '128', '--privileged-critic',
           '--num-envs', str(a.num_envs), '--num-minibatches', str(a.num_minibatches),
           '--checkpoints', '10', '--seed', str(a.seed + state['block']), '--gamma', str(a.gamma),
           '--log-training-metrics', '--steps', str(a.block_steps), '--output-dir', str(block_dir / 'train')]
    if state['checkpoint']:
        cmd += ['--restore', state['checkpoint']]
    log(run, f'{stage} block {state["block"]}: training {a.block_steps:,} steps from {state["checkpoint"]}')
    with (block_dir / 'train.log').open('w') as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if code:
        log(run, f'Training failed (exit {code}); see {block_dir / "train.log"}. Halting.')
        state['block'] -= 1
        save_state(run, state)
        return None
    checkpoint = latest_checkpoint(block_dir / 'train')
    state.update(checkpoint=str(checkpoint), pending_eval=True)
    save_state(run, state)
    return checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--init-checkpoint', type=Path, help='Optional warm start for the first block')
    p.add_argument('--block-steps', type=int, default=49_152_000)
    p.add_argument('--max-blocks', type=int, default=6, help='Per stage')
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--num-envs', type=int, default=8192)
    p.add_argument('--num-minibatches', type=int, default=32)
    p.add_argument('--start-stage', choices=ORDER, default='S1')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--stop-after', choices=ORDER,
                   help='Halt once this stage passes (e.g. S3: base checkpoint for the temporal study)')
    p.add_argument('--stage-file', action='append', default=[], metavar='STAGE=PATH',
                   help='Train and evaluate STAGE with this config instead of configs/stages/periodic_v3_STAGE.json '
                        '(e.g. S3=configs/stages/periodic_v3_T_robust.json); repeatable')
    p.add_argument('--min-blocks', type=int, default=1,
                   help='A stage cannot pass before this many blocks (style fine-tunes that already pass the gates)')
    a = p.parse_args()
    stage_files = {}
    for item in a.stage_file:
        stage_id, sep, path = item.partition('=')
        if not sep or stage_id not in ORDER or not Path(path).is_file():
            p.error(f'--stage-file needs STAGE=PATH with STAGE in {ORDER} and an existing file: {item}')
        stage_files[stage_id] = Path(path).resolve()
    if a.min_blocks < 1:
        p.error('--min-blocks must be >= 1')
    run = a.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    state_path = run / 'state.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        log(run, f'Resuming: {state["stage"]} block {state["block"]}')
    else:
        state = dict(stage=a.start_stage, block=0, checkpoint=str(a.init_checkpoint.resolve())
                     if a.init_checkpoint else None, best=None, stale=0, history=[], args=vars(a) | {
                         'run_dir': str(run), 'init_checkpoint': str(a.init_checkpoint) if a.init_checkpoint else None})
        save_state(run, state)

    while state['stage'] != 'DONE':
        if (run / 'STOP').exists():
            log(run, 'STOP file found; halting.')
            return 0
        stage = state['stage']
        stage_file = stage_files.get(stage, ROOT / f'configs/stages/periodic_v3_{stage}.json')
        cases = [c for s in ORDER[:ORDER.index(stage) + 1] for c in CASES[s]]
        if state.get('pending_eval'):
            # Interrupted after training (e.g. power loss during evals): evaluate
            # the finished block instead of training a new one.
            block_dir = run / f'{stage}_block{state["block"]:02d}'
            checkpoint = Path(state['checkpoint'])
            log(run, f'{stage} block {state["block"]}: resuming evaluation of {checkpoint}')
            for old in block_dir.glob('eval_*'):
                if old.is_dir():
                    old.rename(old.with_name(old.name + f'_partial_{int(time.time())}'))
        else:
            checkpoint = train_block(run, a, state, stage, stage_file)
            if checkpoint is None:
                return 1
            block_dir = run / f'{stage}_block{state["block"]:02d}'
        results = evaluate(run, block_dir, checkpoint, stage_file, cases)
        state['pending_eval'] = False
        new = score(results)
        state['history'].append(dict(stage=stage, block=state['block'], checkpoint=str(checkpoint),
                                     results=results, score=list(new)))
        all_passed = all(r['passed'] for r in results.values())
        if all_passed and state['block'] < a.min_blocks:
            log(run, f'{stage} block {state["block"]}: gates pass, but --min-blocks {a.min_blocks} not reached')
            all_passed = False
        if improved(new, state['best']):
            state['best'], state['stale'] = list(new), 0
        else:
            state['stale'] += 1
        if all_passed:
            log(run, f'{stage} PASSED at block {state["block"]}; checkpoint {checkpoint}')
            if a.stop_after == stage:
                state['passed_checkpoint'] = str(checkpoint)
            nxt = ORDER.index(stage) + 1
            state.update(stage=ORDER[nxt] if nxt < len(ORDER) else 'DONE', block=0, best=None, stale=0)
        elif state['stale'] >= a.patience or state['block'] >= a.max_blocks:
            reason = 'no improvement' if state['stale'] >= a.patience else 'block cap'
            log(run, f'{stage} stopped without passing ({reason}); needs diagnosis.')
            state['stopped'] = dict(stage=stage, reason=reason)
            save_state(run, state)
            return 2
        save_state(run, state)
        if all_passed and a.stop_after == stage:
            log(run, f'Stopping after {stage} (--stop-after); resume without it to continue.')
            return 0
    log(run, 'Curriculum DONE: all stages passed.')
    return 0


if __name__ == '__main__':
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path.home() / '.cache/jax'))
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false')
    sys.exit(main())
