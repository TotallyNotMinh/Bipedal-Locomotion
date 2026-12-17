#!/usr/bin/env python3
"""Train and evaluate Unitree G1 M1 with Brax PPO."""

import argparse
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
NETWORK = dict(policy_hidden_layer_sizes=(256, 256), value_hidden_layer_sizes=(256, 256),
               policy_obs_key='state', value_obs_key='state')
PROFILES = ('reference', 'humanlike', 'periodic_v3')
V3_DEFAULT_STAGE = ROOT / 'configs/stages/periodic_v3_S1.json'


def network_spec(policy_hidden=None, value_hidden=None, value_obs_key=None):
    spec = dict(NETWORK)
    if value_obs_key is not None:
        spec['value_obs_key'] = value_obs_key
    if policy_hidden is not None:
        spec['policy_hidden_layer_sizes'] = tuple(int(x) for x in policy_hidden)
    if value_hidden is not None:
        spec['value_hidden_layer_sizes'] = tuple(int(x) for x in value_hidden)
    for key in ('policy_hidden_layer_sizes', 'value_hidden_layer_sizes'):
        if not spec[key] or min(spec[key]) <= 0:
            raise ValueError(f'{key} must be nonempty positive integers')
    return spec


def m1_network_factory(spec=None):
    from brax.training.agents.ppo import networks
    from jax.nn.initializers import lecun_uniform

    # Brax 0.14.2's config loader rejects the default null initializer.
    # The tanh-normal network doesn't use this separate mean initializer.
    # The policy head has 2 x action_size outputs (tanh-normal loc and scale).
    return functools.partial(networks.make_ppo_networks, **(spec or NETWORK), mean_kernel_init_fn=lecun_uniform)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['M1'], default='M1')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true', help='Two real PPO updates and short checkpoint evaluation')
    mode.add_argument('--eval-only', action='store_true', help='Run fixed-command evaluation on --restore')
    p.add_argument('--steps', type=int, help='Exact new policy decisions')
    p.add_argument('--terrain', choices=['flat', 'mixed'], default='flat')
    p.add_argument('--stage-config', type=Path, help='Campaign stage JSON: real command/terrain curriculum')
    p.add_argument('--reward-profile', choices=PROFILES, default=None,
                   help='Default reference, or inherit recorded profile from --restore')
    p.add_argument('--v3-stage', type=Path, help='periodic_v3 stage JSON (sampler, curriculum, reset noise)')
    p.add_argument('--eval-mode', choices=['stand', 'walk', 'run', 'hop', 'stand_left', 'stand_right',
                                           'hop_left', 'hop_right'],
                   help='periodic_v3 evaluation gait mode; default inferred from --eval-command')
    p.add_argument('--policy-hidden', type=int, nargs='+', help='Actor hidden sizes, e.g. 512 256 128')
    p.add_argument('--value-hidden', type=int, nargs='+', help='Critic hidden sizes, e.g. 512 256 128')
    p.add_argument('--history-steps', type=int,
                   help='periodic_v3: append K past proprioceptive frames to the actor input (default 0, '
                        'or the value recorded with --restore)')
    p.add_argument('--history-source', choices=['real', 'noise'],
                   help="History content: 'real' frames or uninformative N(0,1) noise (capacity control)")
    p.add_argument('--eval-scenario', choices=['nominal', 'low_friction', 'friction_switch', 'push'],
                   help='periodic_v3 evaluation perturbation (temporal-context study)')
    p.add_argument('--eval-push-vel', type=float, nargs=2, metavar=('VX', 'VY'),
                   help='Override the push scenario velocity kick (m/s, pelvis heading frame)')
    p.add_argument('--privileged-critic', action='store_true',
                   help='periodic_v3: critic reads privileged_state (actor keeps the 103-dim state)')
    p.add_argument('--gamma', type=float, help='Discount; default 0.99 for periodic_v3, else 0.97')
    p.add_argument('--entropy-cost', type=float, default=0.005)
    p.add_argument('--unroll-length', type=int, default=20)
    p.add_argument('--update-epochs', type=int, default=4)
    p.add_argument('--log-training-metrics', action='store_true',
                   help='Log Brax episode metrics (returns, reward terms) to metrics.jsonl')
    p.add_argument('--terrain-config', type=Path, default=ROOT / 'configs/terrain.yaml')
    p.add_argument('--difficulty', type=float, default=0.25, help='Fixed mixed-terrain difficulty [0,1]')
    p.add_argument('--eval-category', help='Evaluate one category; defaults to all in mixed eval')
    p.add_argument('--eval-command', nargs=3, type=float, metavar=('VX', 'VY', 'YAW'),
                   help='Evaluation velocity command; default 0.5 0 0')
    p.add_argument('--eval-world', action='store_true', help='Interpret VX,VY in world coordinates (mixed eval, zero yaw)')
    p.add_argument('--num-envs', type=int, default=512)
    p.add_argument('--num-minibatches', type=int, default=8)
    p.add_argument('--checkpoints', type=int, default=10)
    p.add_argument('--devices', type=int, choices=(1, 2), default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--require-gpu', action='store_true')
    p.add_argument('--restore', type=Path, help='Checkpoint directory; warm start, not full optimizer resume')
    p.add_argument('--output-dir', type=Path, required=True, help='New or empty directory')
    a = p.parse_args()
    if a.stage_config is not None:
        try:
            stage = json.loads(a.stage_config.read_text())
            if not isinstance(stage, dict) or not isinstance(stage.get('id'), str) or \
                    stage.get('terrain') not in ('flat', 'mixed') or not isinstance(stage.get('command'), dict):
                raise ValueError('stage config requires id, flat|mixed terrain and command object')
        except (OSError, ValueError) as exc:
            p.error(f'Invalid --stage-config: {exc}')
        if a.reward_profile not in (None, 'humanlike'):
            p.error('--stage-config requires the humanlike reward profile')
        a.terrain = stage['terrain']
        a.reward_profile = 'humanlike'
        if stage.get('terrain_config_path'):
            a.terrain_config = Path(stage['terrain_config_path'])
    if a.v3_stage is not None and a.reward_profile not in (None, 'periodic_v3'):
        p.error('--v3-stage requires --reward-profile periodic_v3')
    if a.v3_stage is not None:
        a.reward_profile = 'periodic_v3'
    if a.privileged_critic and a.reward_profile != 'periodic_v3':
        p.error('--privileged-critic requires periodic_v3')
    if a.eval_mode and not a.eval_only:
        p.error('--eval-mode requires --eval-only')
    if (a.history_steps is not None or a.history_source) and a.reward_profile != 'periodic_v3':
        p.error('--history-steps/--history-source require periodic_v3')
    if a.history_steps is not None and not 0 <= a.history_steps <= 64:
        p.error('--history-steps must be in [0, 64]')
    if (a.eval_scenario or a.eval_push_vel) and (not a.eval_only or a.reward_profile != 'periodic_v3'):
        p.error('--eval-scenario/--eval-push-vel require --eval-only with periodic_v3')
    if a.eval_push_vel and a.eval_scenario != 'push':
        p.error('--eval-push-vel requires --eval-scenario push')
    if a.gamma is not None and not 0 < a.gamma < 1:
        p.error('--gamma must be in (0, 1)')
    if a.unroll_length <= 0 or a.update_epochs <= 0 or not a.entropy_cost >= 0:
        p.error('--unroll-length/--update-epochs must be positive, --entropy-cost nonnegative')
    if a.eval_only and a.restore is None:
        p.error('--eval-only requires --restore')
    if not (a.eval_only or a.smoke or a.steps):
        p.error('provide --steps, --smoke, or --eval-only')
    if (a.smoke or a.eval_only) and a.steps is not None:
        p.error('--steps is for regular training only')
    if not 0 <= a.seed < 2**32:
        p.error('--seed must be an unsigned 32-bit integer')
    if not 0 <= a.difficulty <= 1:
        p.error('--difficulty must be in [0,1]')
    if a.eval_category and not (a.eval_only and a.terrain == 'mixed'):
        p.error('--eval-category requires --eval-only --terrain mixed')
    if a.eval_command and (not a.eval_only or not all(math.isfinite(x) for x in a.eval_command)):
        p.error('--eval-command requires --eval-only and three finite values')
    if a.eval_world and (not a.eval_only or a.terrain != 'mixed' or (a.eval_command and a.eval_command[2] != 0)):
        p.error('--eval-world requires mixed evaluation with zero yaw')
    return a


def gate_report(lengths, errors, horizon):
    trials = len(lengths)
    if not trials or len(errors) != trials:
        raise ValueError('Need matching nonempty trial results')
    survivors = int(sum(int(x) == horizon for x in lengths))
    error = math.fsum(float(x) for x in errors) / trials
    return {'trials': trials, 'horizon_steps': horizon, 'survivals': survivors,
            'survival_rate': survivors / trials, 'mean_tracking_error_mps': error,
            'passed': trials == 100 and horizon == 1000 and survivors >= 90 and error < 0.25}


def resolve_history(steps, source, recorded, *, eval_only):
    """History settings for this run; evaluation must match the checkpoint's recorded ones."""
    rec = recorded.get('history') or {}
    if eval_only and rec:
        for name, value in (('steps', steps), ('source', source)):
            if value is not None and value != rec.get(name):
                raise ValueError(f'--history-{name} {value!r} differs from the checkpoint ({rec.get(name)!r})')
    return dict(steps=int(steps if steps is not None else rec.get('steps', 0)),
                source=source or rec.get('source', 'real'))


def checkpoint_obs_dims(restore):
    """Observation sizes recorded in a Brax checkpoint, e.g. {'state': 106, ...}."""
    path = restore / 'ppo_network_config.json'
    if not path.is_file():
        return {}
    sizes = json.loads(path.read_text()).get('observation_size', {})
    return {k: int(v['shape'][0] if isinstance(v, dict) else v[0]) for k, v in sizes.items()}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    for file in sorted(path.rglob('*')):
        if file.is_file():
            with file.open('rb') as f:
                digest.update(file.relative_to(path).as_posix().encode() + b'\0')
                digest.update(hashlib.file_digest(f, 'sha256').digest())
    return digest.hexdigest()


def resolve_reward_profile(requested, restore, *, eval_only):
    """Preserve recorded environment semantics when reloading our checkpoints."""
    recorded = None
    if restore is not None:
        metadata = restore.parent.parent / 'm1_config.json'
        if metadata.is_file():
            recorded = json.loads(metadata.read_text()).get('reward_profile', 'reference')
            if recorded not in PROFILES:
                raise ValueError(f'Unknown recorded reward profile: {recorded!r}')
    if eval_only and requested is not None and recorded is not None and requested != recorded:
        raise ValueError(f'Evaluation reward profile {requested!r} differs from checkpoint profile {recorded!r}')
    return requested or recorded or 'reference'


def main():
    args = parse_args()
    run = args.output_dir.resolve()
    restore = args.restore.resolve(strict=True) if args.restore else None
    if restore is not None and not restore.is_dir():
        raise SystemExit('--restore must be a Brax checkpoint directory')
    try:
        args.reward_profile = resolve_reward_profile(args.reward_profile, restore, eval_only=args.eval_only)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if run.exists() and any(run.iterdir()):
        raise SystemExit(f'Refusing to overwrite a nonempty directory: {run}')
    recorded = {}
    if restore is not None and (restore.parent.parent / 'm1_config.json').is_file():
        recorded = json.loads((restore.parent.parent / 'm1_config.json').read_text())
    if args.reward_profile == 'periodic_v3':
        if args.terrain != 'flat' or args.stage_config is not None:
            raise SystemExit('periodic_v3 is a flat-terrain profile without --stage-config')
        if args.v3_stage is None:
            stage_path = recorded.get('v3_stage_path')
            args.v3_stage = Path(stage_path) if stage_path and args.eval_only else V3_DEFAULT_STAGE
    rec_net = recorded.get('network', {})
    try:
        network = network_spec(args.policy_hidden or rec_net.get('policy_hidden_layer_sizes'),
                               args.value_hidden or rec_net.get('value_hidden_layer_sizes'),
                               'privileged_state' if args.privileged_critic else rec_net.get('value_obs_key'))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    gamma = args.gamma if args.gamma is not None else (0.99 if args.reward_profile == 'periodic_v3' else 0.97)
    history = None
    if args.reward_profile == 'periodic_v3':
        try:
            history = resolve_history(args.history_steps, args.history_source, recorded, eval_only=args.eval_only)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    import jax
    import numpy as np
    from brax.training.agents.ppo import checkpoint, losses, train
    from mujoco_playground._src import mjx_env
    from src.envs.g1_m1 import (EPISODE_LENGTH, FALL_ERROR_MPS, G1M1, evaluate_trial,
                                training_wrapper, with_timeout_targets)

    logging.basicConfig(level=logging.INFO)
    devices = jax.local_devices()
    print('JAX devices:', devices, flush=True)
    if args.require_gpu and devices[0].platform != 'gpu':
        raise SystemExit('No GPU visible to JAX')
    if len(devices) < args.devices:
        raise SystemExit(f'Requested {args.devices} devices, found {len(devices)}')
    mjx_env.ensure_menagerie_exists()
    terrain_metadata = {'mode': args.terrain}
    categories = [None]
    stage = json.loads(args.stage_config.read_text()) if args.stage_config is not None else None
    v3_stage = None
    if args.reward_profile == 'periodic_v3':
        from src.envs.g1_v3 import EVAL_SCENARIOS, G1PeriodicV3, HistoryConfig, V3Stage
        try:
            v3_stage = V3Stage.from_dict(json.loads(args.v3_stage.read_text()))
        except (OSError, ValueError, TypeError) as exc:
            raise SystemExit(f'Invalid --v3-stage: {exc}') from exc
        terrain_metadata['v3_stage'] = v3_stage.to_dict()
        perturbation = EVAL_SCENARIOS[args.eval_scenario] if args.eval_scenario else None
        if args.eval_push_vel:
            perturbation = dataclasses.replace(perturbation, push_vel=tuple(args.eval_push_vel))

        def make_env(command=None):
            return G1PeriodicV3(v3_stage, fixed_command=command, fixed_mode=args.eval_mode,
                                history=HistoryConfig(**history), perturbation=perturbation)
    elif stage is not None:
        from src.envs.g1_campaign import make_campaign_env
        terrain_config = None
        if args.terrain == 'mixed':
            import yaml
            terrain_config = yaml.safe_load(args.terrain_config.read_text())
            categories = stage['categories']
            terrain_metadata.update(difficulty=stage.get('difficulty', 0.25), config=terrain_config)

        def make_env(command=None):
            return make_campaign_env(stage, terrain_config, fixed_command=command,
                                     eval_category=args.eval_category)
    elif args.terrain == 'mixed':
        import yaml
        from src.envs.g1_m1_terrain import G1TerrainM1

        terrain_config = yaml.safe_load(args.terrain_config.read_text())
        categories = terrain_config['terrain']['stages']
        if args.eval_category and args.eval_category not in categories:
            raise SystemExit(f'Unknown category: {args.eval_category}; choose from {categories}')
        terrain_metadata.update(difficulty=args.difficulty, config=terrain_config)

        def make_env(command=None):
            return G1TerrainM1(terrain_config, args.difficulty, fixed_command=command,
                               world_eval=args.eval_world, eval_category=args.eval_category,
                               reward_profile=args.reward_profile)
    else:
        def make_env(command=None):
            return G1M1(fixed_command=command, reward_profile=args.reward_profile)

    if history is not None and restore is not None:
        # A warm start or evaluation must see the input size the checkpoint was built for.
        want = make_env((0., 0., 0.) if args.eval_only else None)
        dims = checkpoint_obs_dims(restore)
        if dims.get('state', want.state_dim) != want.state_dim:
            raise SystemExit(f"Checkpoint actor input is {dims['state']} but history {history} gives "
                             f'{want.state_dim}; expand the checkpoint (scripts/expand_obs_checkpoint.py) '
                             'or pass matching --history-steps')
        del want

    if not args.eval_only:
        env = make_env()
        n, mb, unroll, saves, epochs = (4, 2, 4, 2, 1) if args.smoke else (
            args.num_envs, args.num_minibatches, args.unroll_length, args.checkpoints, args.update_epochs)
        if min(n, mb, saves) <= 0 or n % (mb * args.devices):
            raise SystemExit('num-envs must be positive and divisible by num-minibatches × devices')
        steps = 2 * n * unroll if args.smoke else args.steps
        quantum = n * unroll * saves
        if steps <= 0 or steps % quantum:
            raise SystemExit(f'--steps must be a positive multiple of {quantum:,}')
        ppo = dict(num_timesteps=steps, num_envs=n, episode_length=EPISODE_LENGTH,
                   action_repeat=1, batch_size=n // mb, unroll_length=unroll, num_minibatches=mb,
                   num_updates_per_batch=epochs, num_evals=saves + 1, run_evals=False,
                   num_resets_per_eval=0, seed=args.seed, learning_rate=3e-4, entropy_cost=args.entropy_cost,
                   discounting=gamma, gae_lambda=0.95, clipping_epsilon=0.2, max_grad_norm=1.0,
                   normalize_observations=True, normalize_observations_std_eps=1e-6,
                   learning_rate_schedule='ADAPTIVE_KL', desired_kl=0.01,
                   learning_rate_schedule_max_lr=3e-4,
                   max_devices_per_host=args.devices, log_training_metrics=args.log_training_metrics)
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / 'm1_config.json', {
            'model': 'M1' if network == NETWORK else 'M1-capability', 'smoke': args.smoke, 'ppo': ppo,
            'network': network, 'policy_output_dim': 2 * env.action_size,
            'v3_stage_path': str(args.v3_stage.resolve()) if args.v3_stage is not None else None,
            'v3_stage_sha256': hashlib.sha256(args.v3_stage.read_bytes()).hexdigest()
                if args.v3_stage is not None else None,
            'environment': env._config.to_dict(), 'foot_pair_friction': 1.0,
            'actor_observation_dim': getattr(env, 'state_dim', 103), 'action_dim': env.action_size,
            'history': history,
            'playground_commit': '124a73fa3303f75a62f8fe04d329b829ed0ebdfb',
            'menagerie_commit': mjx_env.MENAGERIE_COMMIT_SHA,
            'warm_start': str(restore) if restore else None,
            'reward_profile': args.reward_profile,
            'campaign_stage': stage,
            'stage_config_sha256': hashlib.sha256(args.stage_config.read_bytes()).hexdigest()
                if args.stage_config is not None else None,
            'terrain': terrain_metadata,
            'devices': [str(x) for x in devices[:args.devices]],
            'dependencies': {name: importlib.metadata.version(name) for name in (
                'playground', 'jax', 'brax', 'mujoco', 'mujoco-mjx', 'flax', 'orbax-checkpoint')},
        })
        start = time.monotonic()

        def progress(step, metrics):
            scalars = {k: float(np.asarray(v)) for k, v in metrics.items() if np.asarray(v).ndim == 0}
            if not all(math.isfinite(x) for x in scalars.values()):
                raise FloatingPointError(f'Non-finite PPO metrics at step {step}: {scalars}')
            record = {'steps': int(step), 'elapsed_seconds': time.monotonic() - start, **scalars}
            with (run / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record, allow_nan=False) + '\n')
            print(json.dumps(record), flush=True)

        save_dir = run / 'checkpoints'
        # Scope the adapter to this invocation; no site-packages edits.
        with patch.object(losses, 'compute_ppo_loss', with_timeout_targets(losses.compute_ppo_loss)):
            train.train(env, **ppo, network_factory=m1_network_factory(network),
                        wrap_env_fn=training_wrapper, progress_fn=progress,
                        save_checkpoint_path=str(save_dir), restore_checkpoint_path=str(restore) if restore else None)
        restore = save_dir / f'{steps:012d}'
        if not restore.is_dir():
            raise RuntimeError(f'Final checkpoint missing: {restore}')
        print(f'Checkpoint: {restore}', flush=True)
        if not args.smoke:
            return

    policy = checkpoint.load_policy(str(restore), deterministic=True)
    horizon, trials = (8, 2) if args.smoke else (EPISODE_LENGTH, 100)
    command = tuple(args.eval_command or (0.5, 0.0, 0.0))
    selected = [args.eval_category] if args.eval_category else categories

    eval_seed = 76123
    keys = jax.random.split(jax.random.PRNGKey(eval_seed), trials)
    batch = 4 if args.terrain == 'mixed' else 10
    try:
        env = make_env(command)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    # periodic_v3 also reports the error of the ~1 s (one gait cycle) averaged velocity.
    window = int(round(1.0 / env.dt)) if args.reward_profile == 'periodic_v3' else None
    recovery = {}
    perturb = getattr(env, 'perturbation', None)
    if perturb is not None and perturb.push_s is not None and not args.smoke:
        recovery = dict(recovery_from_step=int(round(perturb.push_s / env.dt)),
                        recovery_threshold=max(0.08, 0.2 * math.hypot(command[0], command[1])))
    elif perturb is not None and perturb.friction_after is not None and not args.smoke:
        recovery = dict(recovery_from_step=int(round(perturb.switch_s / env.dt)),
                        recovery_threshold=max(0.08, 0.2 * math.hypot(command[0], command[1])))
    if args.terrain == 'mixed':
        def trial(key, lane):
            return evaluate_trial(env, policy, key, horizon, reset=lambda rng: env.reset_on_lane(rng, lane),
                                  window_steps=window)
    else:
        def trial(key, lane):
            return evaluate_trial(env, policy, key, horizon, window_steps=window, **recovery)
    evaluate = jax.jit(jax.vmap(trial, in_axes=(0, None)))
    digest = checkpoint_sha256(restore)
    run.mkdir(parents=True, exist_ok=True)
    for category in selected:
        lane = categories.index(category)
        results = [jax.device_get(evaluate(keys[i:i + batch], lane)) for i in range(0, trials, batch)]
        groups = [np.concatenate(group) for group in zip(*results)]
        lengths, errors = groups[0], groups[1]
        avg_errors = groups[2] if len(groups) > 2 else None
        report = gate_report(lengths, errors, horizon)
        if avg_errors is not None:
            report['mean_avg1s_tracking_error_mps'] = math.fsum(float(x) for x in avg_errors) / len(avg_errors)
            report['avg_window_steps'] = window
        if len(groups) > 3:
            alive_steps = max(int(lengths.sum()), 1)
            g = groups[3].reshape(-1, 5).sum(axis=0)
            report['flight_fraction'] = float(g[0]) / alive_steps
            report['double_support_fraction'] = float(g[1]) / alive_steps
            report['lift_touch_fraction'] = float(g[2]) / alive_steps
            report['mean_swing_apex_m'] = float(g[3] / g[4]) if g[4] > 0 else 0.
            report['swings_counted'] = int(g[4])
        if recovery:
            start = recovery['recovery_from_step']
            rec_steps = groups[4]
            ok = rec_steps < horizon - start
            report['recovery_from_s'] = start * env.dt
            report['recovery_threshold_mps'] = recovery['recovery_threshold']
            report['recovered_fraction'] = float(ok.mean())
            report['mean_recovery_s'] = float(rec_steps[ok].mean() * env.dt) if ok.any() else None
        gate_a = stage is None and category is None and command == (0.5, 0.0, 0.0) and args.reward_profile == 'reference'
        if not gate_a:
            report.pop('passed')
        report.update(smoke=args.smoke, checkpoint=str(restore), checkpoint_sha256=digest,
                      reward_profile=args.reward_profile,
                      stage_config_sha256=hashlib.sha256(args.stage_config.read_bytes()).hexdigest()
                          if args.stage_config is not None else None,
                      humanlike_reward=env._config.get('humanlike_reward', None).to_dict()
                          if args.reward_profile == 'humanlike' else None,
                      periodic_v3=env._config.periodic_v3.to_dict()
                          if args.reward_profile == 'periodic_v3' else None,
                      eval_mode=args.eval_mode, eval_scenario=args.eval_scenario,
                      eval_perturbation=None if perturb is None else dataclasses.asdict(perturb),
                      history=history,
                      terrain=terrain_metadata, category=category, eval_seed=eval_seed, command=list(command),
                      command_frame='world_xy' if stage is not None or args.eval_world or category == 'steep_slopes_obstacles' else 'pelvis_xy',
                      error_cap_mps=FALL_ERROR_MPS,
                      per_trial=[{'survived_steps': int(n), 'mean_tracking_error_mps': float(e),
                                  **({'mean_avg1s_tracking_error_mps': float(avg_errors[i])}
                                     if avg_errors is not None else {})}
                                 for i, (n, e) in enumerate(zip(lengths, errors))])
        # Report indices rather than interpolate arbitrary YAML values into paths.
        name = 'gate_a.json' if gate_a else 'tracking.json' if category is None else f'terrain_{lane:02d}.json'
        write_json(run / name, report)
        print(json.dumps({k: v for k, v in report.items() if k not in ('per_trial', 'terrain')}), flush=True)


if __name__ == '__main__':
    main()
