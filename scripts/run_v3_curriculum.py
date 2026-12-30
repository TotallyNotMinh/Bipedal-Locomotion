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

``--promote`` decides what happens at the end of a stage's block budget:
  gate         stop unless the gate passed (default, with --patience);
  gate-or-cap  promote on a pass, or at the block cap (recorded in not_passed);
  fixed        always train exactly the cap, so every model gets the same steps.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import queue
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


def _visible_gpu_ids(devices):
    raw = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if raw:
        ids = [x.strip() for x in raw.split(',') if x.strip()]
        if len(ids) >= devices:
            return ids[:devices]
    return [str(i) for i in range(devices)]


def evaluate(run, block_dir, checkpoint, stage_file, cases, devices=1):
    def run_case(case, gpu_id=None):
        name, vx, vy, yaw, mode = case
        out = block_dir / f'eval_{name}'
        cmd = [PY, '-u', str(ROOT / 'scripts/train_kaggle.py'), '--eval-only', '--require-gpu',
               '--restore', str(checkpoint), '--v3-stage', str(stage_file),
               '--eval-command', str(vx), str(vy), str(yaw), '--output-dir', str(out)]
        if mode:
            cmd += ['--eval-mode', mode]
        env = dict(os.environ)
        if gpu_id is not None:
            env['CUDA_VISIBLE_DEVICES'] = gpu_id
        with (block_dir / f'eval_{name}.log').open('w') as f:
            code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        return name, vx, vy, yaw, out, code

    if devices > 1 and len(cases) > 1:
        gpu_pool = queue.Queue()
        for gid in _visible_gpu_ids(devices):
            gpu_pool.put(gid)

        def worker(case):
            gid = gpu_pool.get()
            try:
                return run_case(case, gpu_id=gid)
            finally:
                gpu_pool.put(gid)

        with ThreadPoolExecutor(max_workers=devices) as ex:
            completed = list(ex.map(worker, cases))
    else:
        completed = [run_case(c) for c in cases]

    results = {}
    for name, vx, vy, yaw, out, code in completed:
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
                             median_steps=lengths[len(lengths) // 2],
                             passed=report['trials'] == 100 and survival >= 0.9 and error <= limit and gait_ok_)
        log(run, f'  eval {name}: survival={survival:.2f} median={results[name]["median_steps"]} '
                 f'err1s={error:.3f} (<= {limit:.3f}) inst={inst:.3f} '
                 f'flight={flight if flight is None else round(flight, 3)} '
                 f'DS={double if double is None else round(double, 3)} '
                 f'touch={touch if touch is None else round(touch, 3)} '
                 f'apex={apex if apex is None else round(apex, 3)}{"" if gait_ok_ else " GAIT-FAIL"} passed={results[name]["passed"]}')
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


def next_action(promote, passed, stale, block, patience, cap):
    """What to do after a block's gate tests: 'advance', 'train' or 'stop'."""
    if promote == 'fixed':
        return 'advance' if block >= cap else 'train'
    if passed:
        return 'advance'
    if promote == 'gate-or-cap':
        return 'advance' if block >= cap else 'train'
    return 'stop' if stale >= patience or block >= cap else 'train'


def train_block(run, a, state, stage, stage_file):
    """Trains the next block; returns its final checkpoint, or None on failure."""
    state['block'] += 1
    block_dir = run / f'{stage}_block{state["block"]:02d}'
    if block_dir.exists():
        # A crashed block: keep it for inspection, retry in a fresh directory.
        block_dir.rename(block_dir.with_name(block_dir.name + f'_failed_{int(time.time())}'))
    block_dir.mkdir()
    policy_hidden = ['640', '320', '128'] if a.model == 'M2' else ['512', '256', '128']
    cmd = [PY, '-u', str(ROOT / 'scripts/train_kaggle.py'), '--require-gpu',
           '--v3-stage', str(stage_file), '--policy-hidden', *policy_hidden,
           '--value-hidden', '512', '256', '128', '--privileged-critic',
           '--devices', str(a.devices),
           '--num-envs', str(a.num_envs), '--num-minibatches', str(a.num_minibatches),
           '--checkpoints', '10', '--seed', str(a.seed + state['block']), '--gamma', str(a.gamma),
           '--log-training-metrics', '--steps', str(a.block_steps), '--output-dir', str(block_dir / 'train')]
    if a.model != 'M1':
        cmd += ['--model', a.model]
    if a.no_zero_history_init:
        cmd += ['--no-zero-history-init']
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
    p.add_argument('--stage-blocks', type=int, nargs='+', help='Block cap per stage from S1, instead of --max-blocks')
    p.add_argument('--promote', choices=['gate', 'gate-or-cap', 'fixed'], default='gate')
    p.add_argument('--last-stage', choices=ORDER, default=ORDER[-1])
    p.add_argument('--s2-loose-blocks', type=int, default=0,
                   help='Train the first N blocks of S2 with looser velocity tracking (the documented run used 5)')
    p.add_argument('--model', choices=['M1', 'M2', 'M3', 'M4'], default='M1')
    p.add_argument('--no-zero-history-init', action='store_true',
                   help='M3: disable zero-init of history weight columns [106:]')
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--num-envs', type=int, default=8192)
    p.add_argument('--num-minibatches', type=int, default=32)
    p.add_argument('--devices', type=int, choices=(1, 2), default=1,
                   help='Number of GPUs (2 shards PPO via pmap and runs 2 gate evals in parallel)')
    p.add_argument('--start-stage', choices=ORDER, default='S1')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    order = ORDER[:ORDER.index(a.last_stage) + 1]
    if a.start_stage not in order:
        p.error('--start-stage comes after --last-stage')
    if a.stage_blocks and (len(a.stage_blocks) != len(order) or min(a.stage_blocks) < 1):
        p.error(f'--stage-blocks needs one positive number for each of {order}')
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

    state.setdefault('not_passed', [])
    while state['stage'] != 'DONE':
        if (run / 'STOP').exists():
            log(run, 'STOP file found; halting.')
            return 0
        stage = state['stage']
        cap = a.stage_blocks[order.index(stage)] if a.stage_blocks else a.max_blocks
        block = state['block'] + (not state.get('pending_eval'))
        loose = '_loose' if stage == 'S2' and block <= a.s2_loose_blocks else ''
        stage_file = ROOT / f'configs/stages/periodic_v3_{stage}{loose}.json'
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
        results = evaluate(run, block_dir, checkpoint, stage_file, cases, devices=a.devices)
        state['pending_eval'] = False
        new = score(results)
        state['history'].append(dict(stage=stage, block=state['block'], checkpoint=str(checkpoint),
                                     results=results, score=list(new)))
        all_passed = all(r['passed'] for r in results.values())
        if improved(new, state['best']):
            state['best'], state['stale'] = list(new), 0
        else:
            state['stale'] += 1
        action = next_action(a.promote, all_passed, state['stale'], state['block'], a.patience, cap)
        if action == 'advance':
            log(run, f'{stage} {"PASSED" if all_passed else "NOT PASSED, moving on"} at block {state["block"]}; '
                     f'checkpoint {checkpoint}')
            if not all_passed:
                state['not_passed'].append(stage)
            nxt = order.index(stage) + 1
            state.update(stage=order[nxt] if nxt < len(order) else 'DONE', block=0, best=None, stale=0)
        elif action == 'stop':
            reason = 'no improvement' if state['stale'] >= a.patience else 'block cap'
            log(run, f'{stage} stopped without passing ({reason}); needs diagnosis.')
            state['stopped'] = dict(stage=stage, reason=reason)
            save_state(run, state)
            return 2
        save_state(run, state)
    log(run, f'Curriculum DONE; stages not passed: {state["not_passed"] or "none"}.')
    return 0


if __name__ == '__main__':
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(Path.home() / '.cache/jax'))
    os.environ.setdefault('XLA_FLAGS', '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false')
    sys.exit(main())
