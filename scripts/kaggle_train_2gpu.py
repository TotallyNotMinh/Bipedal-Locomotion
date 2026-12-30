#!/usr/bin/env python3
"""Dual-GPU Kaggle launcher aligned with docs/PLAN.md (M1 / M3 / M4, flat S1-S3 -> terrain 0.25).

Designed for Kaggle GPU T4 x2 (2x 16 GB VRAM, 12-hour session limit):
  * Flat curriculum (S1 -> S3, stage-blocks 8 16 7, s2-loose-blocks 5):
    Brax PPO pmap across both GPUs (--devices 2) + 2 parallel gate evals (1 per GPU).
  * Zero-shot & fine-tuned terrain evaluation (d = 0.25, 5 categories x 7 cases):
    splits terrain categories across GPU 0 and GPU 1 concurrently, then merges results.json + summary.md.
  * Terrain fine-tune (d = 0.25, periodic_v3_S3.json, 102.4 M steps, seed 1949594168):
    Brax PPO pmap across both GPUs (10,240 envs/GPU = 20,480 total).
  * Session chaining: --resume-from copies state.json + active checkpoint from a read-only
    /kaggle/input dataset into /kaggle/working and rewrites paths.
  * Wall-clock guard: --max-hours writes <run-dir>/STOP before Kaggle's 12h timeout.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (Path('/kaggle/working/runs/m3')
                   if Path('/kaggle/working').is_dir() else ROOT / 'runs/m3')
DEFAULT_VENV = Path('/tmp/m1-venv')
DEFAULT_CACHE = Path('/tmp/jax-cache')

TERRAIN_CASES = ['stand', 'fwd0p5', 'fwd1p0', 'back0p4', 'left0p3', 'turn', 'run2p0']
TERRAIN_SPLITS = (
    ['flat', 'gentle_slopes', 'rolling_hills'],
    ['rough_terrain', 'steep_slopes_obstacles'],
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=('M1', 'M2', 'M3', 'M4'), default='M3')
    p.add_argument('--no-zero-history-init', action='store_true',
                   help='M3: disable zero-init of history weight columns [106:]')
    p.add_argument('--phase', choices=('curriculum', 'zeroshot', 'terrain', 'eval', 'all'), default='all',
                   help='Pipeline phase (default: all = S1->S3 -> zeroshot eval -> terrain ft -> finetuned eval)')
    p.add_argument('--smoke', action='store_true',
                   help='Run a fast 2-GPU flat -> terrain warm-start smoke check and exit')
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument('--resume-from', type=Path, default=None,
                   help='Read-only previous run dir (e.g. /kaggle/input/.../runs/m3) to resume')
    p.add_argument('--venv', type=Path, default=DEFAULT_VENV)
    p.add_argument('--skip-setup', action='store_true')
    p.add_argument('--devices', type=int, choices=(1, 2), default=2)
    p.add_argument('--promote', choices=('gate', 'gate-or-cap', 'fixed'), default='fixed')
    p.add_argument('--stage-blocks', type=int, nargs=3, default=[8, 16, 7], metavar=('S1', 'S2', 'S3'))
    p.add_argument('--s2-loose-blocks', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--terrain-seed', type=int, default=1949594168)
    p.add_argument('--gamma', type=float, default=0.97)
    p.add_argument('--block-steps', type=int, default=49_152_000)
    p.add_argument('--flat-num-envs', type=int, default=8192)
    p.add_argument('--terrain-num-envs', type=int, default=20480)
    p.add_argument('--num-minibatches', type=int, default=32)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--terrain-steps', type=int, default=102_400_000)
    p.add_argument('--difficulty', type=float, default=0.25)
    p.add_argument('--terrain-stage', type=Path, default=ROOT / 'configs/stages/periodic_v3_S3_terrain_v2.json')
    p.add_argument('--no-shin-termination', action='store_true',
                   help='Terrain: disable shin-strike instant termination (keep torso/tilt/pelvis/lane)')
    p.add_argument('--friction-range', type=float, nargs=2, metavar=('MIN', 'MAX'), default=None,
                   help='Per-env foot-floor friction randomization range [MIN, MAX], e.g. 0.4 1.2')
    p.add_argument('--terrain-ramp', type=str, default=None,
                   help='Optional multi-stage difficulty:steps ramp, e.g. 0.10:51200000,0.25:102400000')
    p.add_argument('--restore', type=Path, default=None,
                   help='Explicit checkpoint for --phase zeroshot, terrain, or eval')
    p.add_argument('--max-hours', type=float, default=10.5,
                   help='Write <run-dir>/STOP after this many hours so Kaggle saves cleanly (0 disables)')
    a = p.parse_args(argv)
    if a.flat_num_envs % (a.num_minibatches * a.devices):
        p.error('--flat-num-envs must be divisible by num-minibatches * devices')
    if a.terrain_num_envs % (a.num_minibatches * a.devices):
        p.error('--terrain-num-envs must be divisible by num-minibatches * devices')
    if not 0. <= a.difficulty <= 1.:
        p.error('--difficulty must be in [0, 1]')
    if a.max_hours < 0:
        p.error('--max-hours must be >= 0')
    if a.friction_range is not None and not (0 < a.friction_range[0] <= a.friction_range[1]):
        p.error('--friction-range requires 0 < MIN <= MAX')
    if a.terrain_ramp is not None:
        try:
            stages = parse_terrain_ramp(a.terrain_ramp)
        except ValueError as exc:
            p.error(str(exc))
        a.difficulty = stages[-1][0]
    return a


def parse_terrain_ramp(spec):
    stages = []
    for item in spec.split(','):
        parts = item.strip().split(':')
        if len(parts) != 2:
            raise ValueError(f'Invalid --terrain-ramp entry {item!r}; expected DIFFICULTY:STEPS')
        d, steps = float(parts[0]), int(parts[1])
        if not (0. <= d <= 1.) or steps <= 0:
            raise ValueError(f'Invalid --terrain-ramp values: difficulty={d}, steps={steps}')
        stages.append((d, steps))
    if not stages:
        raise ValueError('--terrain-ramp must not be empty')
    return stages


def base_env():
    env = dict(os.environ)
    env.pop('JAX_PLATFORMS', None)
    env.setdefault('MUJOCO_GL', 'egl')
    env.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    env.setdefault('JAX_COMPILATION_CACHE_DIR', str(DEFAULT_CACHE))
    env.setdefault('XLA_FLAGS', '--xla_gpu_enable_split_k_autotuning=false --xla_gpu_enable_triton_gemm=false')
    return env


def ensure_venv(venv, skip_setup, env):
    py = venv / 'bin/python'
    if skip_setup:
        return str(py) if py.is_file() else sys.executable
    if not py.is_file():
        print(f'Setting up environment in {venv} via setup_m1_kaggle.sh ...', flush=True)
        subprocess.run(['bash', str(ROOT / 'setup_m1_kaggle.sh')], cwd=ROOT,
                       env={**env, 'M1_VENV': str(venv)}, check=True)
    if not py.is_file():
        raise SystemExit(f'Expected venv python at {py}')
    return str(py)


def verify_gpus(py, devices, env):
    code = (
        'import jax; ds = jax.local_devices(); '
        'print("JAX devices:", ds, flush=True); '
        f'assert len(ds) >= {devices} and all(d.platform == "gpu" for d in ds[:{devices}]), '
        f'f"Need {devices} GPUs, found {{ds}}"'
    )
    subprocess.run([py, '-c', code], cwd=ROOT, env=env, check=True)


def seed_run_dir_from_previous(prev_dir, run_dir):
    """Copy state.json, curriculum.log, and active checkpoint(s) from a read-only Kaggle input dir."""
    prev_dir = prev_dir.resolve(strict=True)
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / 'state.json').is_file():
        print(f'{run_dir / "state.json"} already exists; skipping --resume-from copy.', flush=True)
        return

    src_state = prev_dir / 'state.json'
    if not src_state.is_file():
        raise SystemExit(f'--resume-from dir has no state.json: {prev_dir}')
    state = json.loads(src_state.read_text())
    old_root = state.get('args', {}).get('run_dir')

    def relocate(path_str):
        if not path_str:
            return path_str
        p = Path(path_str)
        rel = None
        if old_root:
            try:
                rel = p.relative_to(Path(old_root))
            except ValueError:
                rel = None
        if rel is None:
            for i, part in enumerate(p.parts):
                if part.startswith(('S1_', 'S2_', 'S3_', 'S4_')):
                    rel = Path(*p.parts[i:])
                    break
        if rel is None:
            return path_str
        src_ckpt = prev_dir / rel
        dst_ckpt = run_dir / rel
        if src_ckpt.is_dir() and not dst_ckpt.exists():
            src_train, dst_train = src_ckpt.parent.parent, dst_ckpt.parent.parent
            dst_train.mkdir(parents=True, exist_ok=True)
            if (src_train / 'm1_config.json').is_file() and not (dst_train / 'm1_config.json').exists():
                shutil.copy2(src_train / 'm1_config.json', dst_train / 'm1_config.json')
            shutil.copytree(src_ckpt, dst_ckpt)
        return str(dst_ckpt)

    state['checkpoint'] = relocate(state.get('checkpoint'))
    state.pop('stopped', None)
    if isinstance(state.get('args'), dict):
        state['args']['run_dir'] = str(run_dir)
    (run_dir / 'state.json').write_text(json.dumps(state, indent=2) + '\n')
    if (prev_dir / 'curriculum.log').is_file():
        shutil.copy2(prev_dir / 'curriculum.log', run_dir / 'curriculum.log')
    print(f'Seeded {run_dir} from {prev_dir} (stage={state["stage"]}, block={state["block"]})', flush=True)


def start_time_guard(run_dir, max_hours, stop_event):
    if max_hours <= 0:
        return None
    deadline = time.monotonic() + max_hours * 3600.0

    def watch():
        while not stop_event.wait(timeout=30.0):
            if time.monotonic() >= deadline:
                stop_file = run_dir / 'STOP'
                stop_file.write_text(f'Auto-STOP triggered after {max_hours:.2f} hours.\n')
                print(f'[watchdog] Wrote {stop_file} after {max_hours:.2f}h budget.', flush=True)
                return

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    return t


def merge_eval_shards(shard_dirs, out_dir, difficulty, checkpoint_path):
    """Merge per-GPU eval_v3_terrain.py shard directories into one results.json + summary.md."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    from eval_v3_terrain import CASES

    merged = {}
    for d in shard_dirs:
        res_file = d / 'results.json'
        if res_file.is_file():
            merged.update(json.loads(res_file.read_text()))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'results.json').write_text(json.dumps(merged, indent=2) + '\n')

    categories = [c for group in TERRAIN_SPLITS for c in group]
    lines = [
        f'# Terrain evaluation — difficulty {difficulty}',
        '',
        f'Checkpoint: `{checkpoint_path}`',
        '',
        'Each cell: survival % / 1 s velocity error (m/s), ✅ = passes the gate rules.',
        '',
        '| Terrain | ' + ' | '.join(CASES[c][2] for c in TERRAIN_CASES) + ' | Passed |',
        '|---|' + '---|' * (len(TERRAIN_CASES) + 1),
    ]
    total_pass, total_cells = 0, 0
    for cat in categories:
        cells, passed = [], 0
        for name in TERRAIN_CASES:
            r = merged.get(f'{cat}/{name}')
            if r is None:
                cells.append('—')
                continue
            total_cells += 1
            passed += int(bool(r['passed']))
            total_pass += int(bool(r['passed']))
            cells.append(f"{'✅' if r['passed'] else '❌'} {100 * r['survival']:.0f}% / {r['err1s']:.2f}")
        lines.append(f'| {cat} | ' + ' | '.join(cells) + f' | {passed}/{len(TERRAIN_CASES)} |')
    lines.extend(['', f'**Overall:** {total_pass}/{total_cells} passed.'])
    summary = '\n'.join(lines) + '\n'
    (out_dir / 'summary.md').write_text(summary, encoding='utf-8')
    return merged, summary


def resolve_s3_checkpoint(run_dir, explicit_restore):
    if explicit_restore is not None:
        return explicit_restore.resolve(strict=True)
    state_path = run_dir / 'state.json'
    if state_path.is_file():
        ckpt = json.loads(state_path.read_text()).get('checkpoint')
        if ckpt and Path(ckpt).is_dir():
            return Path(ckpt).resolve()
    raise SystemExit('Could not find S3 checkpoint in state.json; pass --restore explicitly.')


def _model_flags(args):
    flags = ['--model', args.model]
    if args.model == 'M1':
        flags += ['--policy-hidden', '512', '256', '128', '--value-hidden', '512', '256', '128', '--privileged-critic']
    elif args.model == 'M2':
        flags += ['--policy-hidden', '640', '320', '128', '--value-hidden', '512', '256', '128', '--privileged-critic']
    if args.no_zero_history_init:
        flags += ['--no-zero-history-init']
    return flags


def _terrain_extra_flags(args, include_friction=True):
    flags = []
    if args.no_shin_termination:
        flags.append('--no-shin-termination')
    if include_friction and args.friction_range is not None:
        flags += ['--friction-range', str(args.friction_range[0]), str(args.friction_range[1])]
    return flags


def run_smoke(py, args, env):
    smoke_root = args.run_dir / 'smoke_2gpu'
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    print(f'=== 2-GPU Smoke 1/2: Flat {args.model} ===', flush=True)
    subprocess.run([
        py, '-u', str(ROOT / 'scripts/train_kaggle.py'), '--require-gpu', '--smoke',
        '--devices', str(args.devices), '--v3-stage', str(ROOT / 'configs/stages/periodic_v3_S1.json'),
        *_model_flags(args), '--gamma', str(args.gamma), '--seed', str(args.seed),
        '--output-dir', str(smoke_root / 'flat'),
    ], cwd=ROOT, env=env, check=True)
    flat_ckpt = smoke_root / 'flat/checkpoints/000000000032'
    print(f'=== 2-GPU Smoke 2/2: Terrain {args.model} (d={args.difficulty}, warm-started) ===', flush=True)
    subprocess.run([
        py, '-u', str(ROOT / 'scripts/train_kaggle.py'), '--require-gpu', '--smoke',
        '--devices', str(args.devices), '--terrain', 'mixed', '--difficulty', str(args.difficulty),
        '--v3-stage', str(args.terrain_stage), *_model_flags(args),
        '--gamma', str(args.gamma), '--seed', str(args.terrain_seed),
        '--restore', str(flat_ckpt), '--output-dir', str(smoke_root / 'terrain'),
    ], cwd=ROOT, env=env, check=True)
    print('2-GPU smoke checks PASSED.', flush=True)


def run_curriculum(py, args, env):
    stop_file = args.run_dir / 'STOP'
    if stop_file.exists():
        stop_file.unlink()
    cmd = [
        py, '-u', str(ROOT / 'scripts/run_v3_curriculum.py'),
        '--model', args.model,
        '--run-dir', str(args.run_dir),
        '--start-stage', 'S1', '--last-stage', 'S3',
        '--stage-blocks', *map(str, args.stage_blocks),
        '--s2-loose-blocks', str(args.s2_loose_blocks),
        '--promote', args.promote,
        '--devices', str(args.devices),
        '--num-envs', str(args.flat_num_envs),
        '--num-minibatches', str(args.num_minibatches),
        '--block-steps', str(args.block_steps),
        '--gamma', str(args.gamma),
        '--seed', str(args.seed),
        '--patience', str(args.patience),
    ]
    if args.no_zero_history_init:
        cmd.append('--no-zero-history-init')
    print('Running flat curriculum:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_terrain_finetune(py, args, env, s3_ckpt):
    stages = parse_terrain_ramp(args.terrain_ramp) if args.terrain_ramp else [(args.difficulty, args.terrain_steps)]
    cur_ckpt = s3_ckpt
    for idx, (diff, steps) in enumerate(stages):
        suffix = f'train_stage{idx + 1}_d{str(diff).replace(".", "p")}' if len(stages) > 1 else 'train'
        train_dir = args.run_dir / 'terrain' / suffix
        final_ckpt = train_dir / f'checkpoints/{steps:012d}'
        if final_ckpt.is_dir():
            print(f'Terrain fine-tune checkpoint already exists: {final_ckpt}', flush=True)
            cur_ckpt = final_ckpt
            continue
        if train_dir.exists() and any(train_dir.iterdir()):
            cks = sorted((train_dir / 'checkpoints').glob('[0-9]*')) if (train_dir / 'checkpoints').is_dir() else []
            if cks:
                cur_ckpt = cks[-1].resolve()
            train_dir = args.run_dir / 'terrain' / f'{suffix}_resume_{int(time.time())}'
        cmd = [
            py, '-u', str(ROOT / 'scripts/train_kaggle.py'), '--require-gpu',
            '--devices', str(args.devices),
            '--terrain', 'mixed', '--difficulty', str(diff),
            '--v3-stage', str(args.terrain_stage),
            *_model_flags(args),
            *_terrain_extra_flags(args, include_friction=True),
            '--num-envs', str(args.terrain_num_envs),
            '--num-minibatches', str(args.num_minibatches),
            '--checkpoints', '10', '--seed', str(args.terrain_seed + idx), '--gamma', str(args.gamma),
            '--log-training-metrics', '--steps', str(steps),
            '--restore', str(cur_ckpt),
            '--output-dir', str(train_dir),
        ]
        print(f'Running terrain fine-tune ({idx + 1}/{len(stages)}, d={diff}, steps={steps:,}):', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        cks = sorted((train_dir / 'checkpoints').glob('[0-9]*'))
        if not cks:
            raise RuntimeError(f'No terrain checkpoint found in {train_dir}')
        cur_ckpt = cks[-1].resolve()
    return cur_ckpt


def run_terrain_eval(py, args, env, ckpt, out_dir):
    if args.devices == 2:
        shard_dirs = [out_dir / 'gpu0', out_dir / 'gpu1']

        def worker(gpu_idx):
            sub_env = {**env, 'CUDA_VISIBLE_DEVICES': str(gpu_idx)}
            cmd = [
                py, '-u', str(ROOT / 'scripts/eval_v3_terrain.py'),
                '--checkpoint', str(ckpt),
                '--stage', str(args.terrain_stage),
                '--difficulty', str(args.difficulty),
                '--categories', *TERRAIN_SPLITS[gpu_idx],
                '--cases', *TERRAIN_CASES,
                *_terrain_extra_flags(args, include_friction=False),
                '--out', str(shard_dirs[gpu_idx]),
            ]
            subprocess.run(cmd, cwd=ROOT, env=sub_env, check=True)

        with ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(worker, (0, 1)))
        _, summary = merge_eval_shards(shard_dirs, out_dir, args.difficulty, ckpt)
        print(summary, flush=True)
    else:
        cmd = [
            py, '-u', str(ROOT / 'scripts/eval_v3_terrain.py'),
            '--checkpoint', str(ckpt),
            '--stage', str(args.terrain_stage),
            '--difficulty', str(args.difficulty),
            '--cases', *TERRAIN_CASES,
            *_terrain_extra_flags(args, include_friction=False),
            '--out', str(out_dir),
        ]
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main(argv=None):
    args = parse_args(argv)
    env = base_env()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_from is not None:
        seed_run_dir_from_previous(args.resume_from, args.run_dir)

    py = ensure_venv(args.venv, args.skip_setup, env)
    verify_gpus(py, args.devices, env)

    if args.smoke:
        run_smoke(py, args, env)
        return 0

    stop_event = threading.Event()
    start_time_guard(args.run_dir, args.max_hours, stop_event)
    try:
        if args.phase in ('curriculum', 'all'):
            run_curriculum(py, args, env)
            if (args.run_dir / 'STOP').exists():
                print('Halted cleanly via STOP file (time budget reached); resume in next Kaggle session.', flush=True)
                return 0
        s3_ckpt = args.restore
        if args.phase in ('zeroshot', 'all'):
            s3_ckpt = resolve_s3_checkpoint(args.run_dir, s3_ckpt)
            run_terrain_eval(py, args, env, s3_ckpt, args.run_dir / 'terrain/eval_zeroshot')
        ft_ckpt = args.restore
        if args.phase in ('terrain', 'all'):
            s3_ckpt = resolve_s3_checkpoint(args.run_dir, s3_ckpt)
            ft_ckpt = run_terrain_finetune(py, args, env, s3_ckpt)
        if args.phase in ('eval', 'all'):
            if ft_ckpt is None:
                cks = sorted((args.run_dir / 'terrain/train/checkpoints').glob('[0-9]*'))
                ft_ckpt = cks[-1].resolve() if cks else resolve_s3_checkpoint(args.run_dir, None)
            run_terrain_eval(py, args, env, ft_ckpt, args.run_dir / 'terrain/eval_finetuned')
    finally:
        stop_event.set()
    return 0


if __name__ == '__main__':
    sys.exit(main())
