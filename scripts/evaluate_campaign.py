#!/usr/bin/env python3
"""Deterministic, world-XY campaign evaluation with fail-closed promotion gates."""
import math
import numpy as np


def _command(value):
    if (not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3
            or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.number)) for x in value)):
        raise ValueError('command must contain three finite numbers with zero yaw')
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all() or array[2] != 0:
        raise ValueError('command must contain three finite numbers with zero yaw')
    return array


def case_segments(case, horizon, *, smoke=False, nominal_horizon=None):
    """Return explicit half-open command segments; smoke rescales all transitions."""
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
        raise ValueError('horizon must be positive')
    sequence = case.get('sequence', [[0, case.get('command')]])
    if not isinstance(sequence, list) or not sequence:
        raise ValueError('sequence must be nonempty')
    nominal = nominal_horizon or horizon
    entries = []
    for item in sequence:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError('sequence entries must be [step, command]')
        step, command = item
        if not isinstance(step, int) or isinstance(step, bool) or step < 0 or step >= nominal:
            raise ValueError('sequence step outside horizon')
        command = _command(command)
        if entries and step <= entries[-1][0]:
            raise ValueError('sequence steps must be strictly increasing')
        entries.append((step, command))
    if entries[0][0] != 0:
        raise ValueError('sequence must start at step zero')
    if 'command' in case and not np.array_equal(_command(case['command']), entries[0][1]):
        raise ValueError('command must match initial sequence command')
    starts = [int(step * horizon / nominal) if smoke else step for step, _ in entries]
    if len(set(starts)) != len(starts) or starts[-1] >= horizon:
        raise ValueError('sequence segments collapse or exceed evaluation horizon')
    return [(start, end, command) for start, end, (_, command) in
            zip(starts, starts[1:] + [horizon], entries)]


def command_schedule(case, horizon, *, smoke=False, nominal_horizon=None):
    schedule = np.empty((horizon, 3), dtype=np.float32)
    for start, end, command in case_segments(case, horizon, smoke=smoke, nominal_horizon=nominal_horizon):
        schedule[start:end] = command
    return schedule


def _segment_metrics(command, begin, end, start, position, velocity, yaw, contact, dt):
    speed = float(np.linalg.norm(command[:2]))
    error = float(np.linalg.norm(velocity[start:end] - command[:2], axis=1).mean())
    yaw_drift = float(np.rad2deg(np.max(np.abs(yaw[start:end + 1] - yaw[0]))))
    offset = position[start:end + 1] - position[start]
    drift = float(np.linalg.norm(offset, axis=1).max())
    coverage = None if contact is None else float(np.any(contact[start:end] > 0, axis=1).mean())
    segment = dict(kind='move' if speed > 0 else 'stand', command=command.tolist(),
                   start_step=begin, end_step=end, window_start_step=start,
                   mean_tracking_error_mps=error, max_yaw_drift_deg=yaw_drift,
                   drift_m=drift, contact_coverage=coverage)
    if speed > 0:
        direction = command[:2] / speed
        progress = float(np.dot(position[end] - position[begin], direction))
        settled_progress = float(np.dot(position[end] - position[start], direction))
        cross = float(np.max(np.abs(offset @ np.array([-direction[1], direction[0]]))))
        threshold = min(.15, max(.03, .2 * speed))
        segment.update(signed_progress_m=progress, required_progress_m=.7 * speed * (end - begin) * dt,
                       settled_signed_progress_m=settled_progress,
                       max_cross_track_drift_m=cross, tracking_threshold_mps=threshold)
        good = (progress >= .7 * speed * (end - begin) * dt and
                settled_progress >= .7 * speed * (end - start) * dt and
                error <= threshold and cross <= .3 and yaw_drift <= 10.)
    else:
        speeds = np.linalg.norm(velocity[begin:end], axis=1)
        mean_speed = float(np.linalg.norm(velocity[start:end], axis=1).mean())
        # First transition after which every remaining sample stays under the stop cap.
        bad = np.flatnonzero(speeds > .05)
        stop_step = int(bad[-1]) + 1 if len(bad) else 0
        stopped = stop_step < end - begin
        segment.update(mean_speed_mps=mean_speed, stopped=bool(stopped),
                       stop_latency_seconds=float(stop_step * dt) if stopped else None,
                       both_feet_contact_coverage=None if contact is None else
                           float(np.all(contact[start:end] > 0, axis=1).mean()))
        good = mean_speed <= .05 and drift <= .15 and yaw_drift <= 10. and (coverage is None or coverage >= .95)
    segment['passed'] = bool(good)
    return segment


def aggregate_trial(case, trace, *, dt, settling_seconds=2.0, smoke=False, nominal_horizon=None):
    """Aggregate an unreset trajectory: N transitions, N+1 world poses.

    Every segment must pass AND the first episode must survive the entire horizon.
    Nonfinite input is a hard failure, represented with finite JSON/null metrics.
    """
    position = np.asarray(trace['position'], dtype=float)
    velocity = np.asarray(trace['velocity'], dtype=float)
    yaw = np.asarray(trace['yaw'], dtype=float)
    done = np.asarray(trace['done'])
    horizon = len(velocity)
    if (not np.isfinite(dt) or dt <= 0 or not np.isfinite(settling_seconds) or settling_seconds < 0
            or horizon < 1 or position.shape != (horizon + 1, 2)
            or velocity.shape != (horizon, 2) or yaw.shape != (horizon + 1,)
            or done.shape != (horizon,)):
        raise ValueError('Invalid trajectory shape, dt, or settling window')
    segments = case_segments(case, horizon, smoke=smoke, nominal_horizon=nominal_horizon)
    contact = trace.get('contact')
    if contact is not None:
        contact = np.asarray(contact)
        if contact.shape != (horizon, 2):
            raise ValueError('contact must have shape (horizon, 2)')
    finite = bool(all(np.isfinite(x).all() for x in (position, velocity, yaw, done))
                  and np.asarray(trace.get('finite', True)).all()
                  and np.isfinite(np.asarray(trace.get('finite', True))).all()
                  and (contact is None or np.isfinite(contact).all()))
    first = np.flatnonzero(done.astype(bool))
    survived = int(first[0]) if len(first) else horizon
    result = dict(success=False, finite=finite, survived_steps=survived,
                  first_termination_step=int(first[0]) + 1 if len(first) else None,
                  segments=[])
    if not finite:
        result['failure_reasons'] = ['nonfinite_trajectory']
        return result
    yaw = np.unwrap(yaw)
    for begin, end, command in segments:
        settle = int(round(settling_seconds / dt))
        if smoke:
            settle = min(settle, max(0, (end - begin) // 4))
        if settle >= end - begin:
            raise ValueError('Segment has no post-settling evaluation window')
        result['segments'].append(_segment_metrics(command, begin, end, begin + settle,
                                                   position, velocity, yaw, contact, dt))
    result['finish_x_m'] = float(position[-1, 0])
    traversal = True
    if 'min_finish_x' in case:
        threshold = case['min_finish_x']
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise ValueError('min_finish_x must be finite')
        traversal = result['finish_x_m'] >= threshold
        result.update(min_finish_x=float(threshold), traversal_passed=bool(traversal))
    result['success'] = bool(traversal and survived == horizon and all(s['passed'] for s in result['segments']))
    return result


def _all_finite(value):
    if isinstance(value, dict):
        return all(_all_finite(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return all(_all_finite(x) for x in value)
    return not isinstance(value, (float, np.floating)) or math.isfinite(value)


def validate_stage(stage, *, horizon=1000, dt=.02, smoke=False, nominal_horizon=None):
    """Validate the exact declared suite, without inferring or dropping cases."""
    if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be positive and finite')
    if not isinstance(stage, dict) or not _all_finite(stage):
        raise ValueError('Stage must be an entirely finite JSON object')
    if not isinstance(stage.get('id'), str) or not stage['id']:
        raise ValueError('Stage needs a nonempty id')
    if stage.get('terrain') not in ('flat', 'mixed'):
        raise ValueError('terrain must be flat or mixed')
    difficulty = stage.get('difficulty')
    if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)) or not 0 <= difficulty <= 1:
        raise ValueError('difficulty must be in [0,1]')
    categories = stage.get('categories')
    supported = {'flat', 'gentle_slopes', 'rolling_hills', 'rough_terrain', 'steep_slopes_obstacles'}
    if (not isinstance(categories, list) or not categories or any(not isinstance(c, str) for c in categories)
            or len(set(categories)) != len(categories) or set(categories) - supported):
        raise ValueError('categories must be unique supported terrain categories')
    if stage['terrain'] == 'flat' and categories != ['flat']:
        raise ValueError('flat stage must use only the flat category')
    weights = stage.get('category_weights')
    if (not isinstance(weights, list) or len(weights) != len(categories)
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0 for x in weights)
            or sum(weights) <= 0):
        raise ValueError('category_weights must match categories and have positive sum')
    difficulties = stage.get('category_difficulties', {})
    if (not isinstance(difficulties, dict) or set(difficulties) - set(categories)
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1
                   for x in difficulties.values())):
        raise ValueError('category_difficulties must map configured categories to [0,1]')
    distribution = stage.get('command', {})
    try:
        if not 0 <= distribution['zero_probability'] <= 1:
            raise ValueError('zero_probability outside [0,1]')
        bins = distribution['speed_bins']
        if not bins or any(len(b) != 2 or not 0 < b[0] <= b[1] for b in bins):
            raise ValueError('Invalid speed_bins')
        if not distribution['headings_deg'] or not all(isinstance(x, (int, float)) for x in distribution['headings_deg']):
            raise ValueError('Invalid headings_deg')
        steps = distribution['resample_steps']
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError('Invalid resample_steps')
    except (KeyError, TypeError) as exc:
        raise ValueError('Incomplete command distribution') from exc
    cases = stage.get('eval_cases')
    if not isinstance(cases, list) or not cases:
        raise ValueError('eval_cases must be nonempty')
    ids = [c.get('id') for c in cases if isinstance(c, dict)]
    if (len(ids) != len(cases) or any(not isinstance(x, str) or not x for x in ids)
            or len(ids) != len(set(ids))):
        raise ValueError('eval_cases must have unique nonempty ids')
    for case in cases:
        category = case.get('category')
        if (category is not None and category not in categories) or (stage['terrain'] == 'mixed' and category is None):
            raise ValueError('Every mixed case must select an explicitly configured category')
        for begin, end, _ in case_segments(case, horizon, smoke=smoke, nominal_horizon=nominal_horizon):
            if not smoke and (end - begin) * dt <= 2.:
                raise ValueError('Every segment needs a post-settling evaluation window')
        if 'min_finish_x' in case and (isinstance(case['min_finish_x'], bool)
                or not isinstance(case['min_finish_x'], (int, float))):
            raise ValueError('min_finish_x must be finite')
    return stage


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def build_report(stage, results, *, checkpoint, checkpoint_sha256, stage_config_sha256,
                 trials, horizon, smoke, checkpoint_metadata, dt=.02, seed=76123, nominal_horizon=None):
    """Construct a promotion report; declarations/counts never override evidence."""
    validate_stage(stage, horizon=horizon, dt=dt, smoke=smoke, nominal_horizon=nominal_horizon)
    expected = [case['id'] for case in stage['eval_cases']]
    actual = [result['id'] for result in results]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError(f'Exact case coverage required: expected {expected}, received {actual}')
    errors = []
    if smoke:
        errors.append('smoke_not_promotable')
    if trials != 100:
        errors.append('promotion_requires_exactly_100_trials')
    if horizon < 1000 or horizon * dt < 20. - 1e-9:
        errors.append('promotion_requires_at_least_1000_steps_and_20_seconds')
    if checkpoint_metadata.get('smoke') is not False:
        errors.append('checkpoint_not_proven_non_smoke')
    if (checkpoint_metadata.get('actor_observation_dim') != 103 or checkpoint_metadata.get('action_dim') != 29):
        errors.append('checkpoint_dimensions_not_103_29')
    for name, digest in [('checkpoint_sha256', checkpoint_sha256), ('stage_config_sha256', stage_config_sha256)]:
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            errors.append(f'invalid_{name}')
    by_id = {result['id']: result for result in results}
    cases = []
    for spec in stage['eval_cases']:
        records = by_id[spec['id']]['per_trial']
        if len(records) != trials:
            raise ValueError(f'Trial coverage mismatch: {spec["id"]}')
        bad_numeric = any(record.get('finite') is not True or not _all_finite(record) for record in records)
        if bad_numeric:
            errors.append(f'nonfinite_trial:{spec["id"]}')
        successes = sum(record.get('success') is True and record.get('finite') is True
                        and record.get('survived_steps') == horizon and record.get('first_termination_step') is None
                        and bool(record.get('segments')) and all(segment.get('passed') is True for segment in record['segments'])
                        and _all_finite(record) for record in records)
        case = dict(id=spec['id'], category=spec.get('category'), passed=False,
                    successes=successes, trials=trials, per_trial=_json_safe(records))
        for key in ('command', 'sequence', 'min_finish_x'):
            if key in spec:
                case[key] = spec[key]
        cases.append(case)
    for case in cases:
        case['passed'] = bool(not errors and case['successes'] >= 90)
    return dict(stage_id=stage['id'], smoke=bool(smoke), checkpoint=str(checkpoint),
                checkpoint_sha256=checkpoint_sha256, stage_config_sha256=stage_config_sha256,
                trials=trials, horizon_steps=horizon, dt_seconds=dt, seed=seed,
                command_frame='world_xy', checkpoint_metadata=_json_safe(checkpoint_metadata),
                passed=bool(not errors and all(case['passed'] for case in cases)),
                gate_errors=errors, cases=cases)


def make_trial_rollout(env, policy, *, horizon):
    """Build a raw, no-autoreset rollout, reusable across commands and lanes."""
    import jax
    import jax.numpy as jnp

    sensor_ids = getattr(env, '_feet_floor_found_sensor', None)
    sensor_addresses = None if sensor_ids is None else jnp.asarray(
        [int(env.mj_model.sensor_adr[int(index)]) for index in sensor_ids])

    def state_finite(state):
        leaves = jax.tree.leaves((state.data.qpos, state.data.qvel, state.obs,
                                  state.reward, state.done, state.metrics))
        return jnp.all(jnp.stack([jnp.all(jnp.isfinite(leaf)) for leaf in leaves]))

    def measure(state):
        w, x, y, z = state.data.qpos[3:7]
        yaw = jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        data = dict(position=state.data.qpos[:2], yaw=yaw,
                    velocity=env.get_global_linvel(state.data, 'pelvis')[:2])
        if sensor_addresses is not None:
            data['contact'] = state.data.sensordata[sensor_addresses]
        return data

    def trial(key, commands, lane):
        reset_key, action_key = jax.random.split(key)
        state = env.reset_on_lane(reset_key, lane) if hasattr(env, 'reset_on_lane') else env.reset(reset_key)
        if set(state.obs) != {'state'} or state.obs['state'].shape != (103,):
            raise ValueError('Campaign policy requires precisely the 103-value state observation')
        initial = measure(state)
        initial_finite = state_finite(state)

        def step(carry, command):
            state, alive, finite = carry

            def advance(state):
                commanded = env.set_world_command(state, command)
                action, _ = policy(commanded.obs, action_key)
                if action.shape != (29,):
                    raise ValueError('Campaign policy must return 29 actions')
                candidate = env.step(commanded, action)
                good = jnp.all(jnp.isfinite(action)) & state_finite(commanded) & state_finite(candidate)
                return candidate, good

            candidate, good = jax.lax.cond(alive, advance, lambda state: (state, finite), state)
            values = measure(candidate)
            good = good & jnp.all(jnp.stack([jnp.all(jnp.isfinite(v)) for v in values.values()]))
            finite = finite & good
            alive = alive & finite & ~candidate.done.astype(bool)
            values.update(done=~alive, finite=finite)
            # Latched carry freezes the first terminal state, including when
            # vmap lowers cond into masked evaluation of both pure branches.
            return (candidate, alive, finite), values

        _, values = jax.lax.scan(step, (state, initial_finite & ~state.done.astype(bool), initial_finite),
                                 commands, length=horizon)
        values['position'] = jnp.concatenate([initial['position'][None], values['position']])
        values['yaw'] = jnp.concatenate([initial['yaw'][None], values['yaw']])
        return values

    return trial


def parse_args(argv=None):
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-config', type=Path, required=True)
    parser.add_argument('--restore', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='New output directory; never overwritten')
    parser.add_argument('--trials', type=int, default=100)
    parser.add_argument('--horizon', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=76123)
    parser.add_argument('--smoke', action='store_true', help='2 trials, 32 steps; NEVER a promotion gate')
    args = parser.parse_args(argv)
    if args.trials < 1 or args.horizon < 1:
        parser.error('--trials and --horizon must be positive')
    return args


def load_checkpoint_metadata(checkpoint):
    """Missing provenance is unknown, NEVER silently interpreted as non-smoke."""
    import json
    from pathlib import Path
    path = Path(checkpoint).parent.parent / 'm1_config.json'
    if not path.is_file():
        return {}
    metadata = json.loads(path.read_text())
    if not isinstance(metadata, dict):
        raise ValueError('Checkpoint m1_config.json must be a JSON object')
    return metadata


def load_terrain_config(stage):
    """Keep configured geometry unchanged; subset only the active lane list."""
    from pathlib import Path
    import yaml
    if stage['terrain'] == 'flat':
        return None
    path = Path(stage.get('terrain_config_path', Path(__file__).resolve().parents[1] / 'configs/terrain.yaml'))
    if not path.is_absolute():
        raise ValueError('terrain_config_path must be absolute')
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or not isinstance(config.get('terrain'), dict):
        raise ValueError('Invalid terrain YAML')
    if set(stage['categories']) - set(config['terrain'].get('categories', {})):
        raise ValueError('Stage requests unconfigured terrain geometry')
    config['terrain']['stages'] = list(stage['categories'])
    return config


def main(argv=None):
    import hashlib
    import json
    import os
    from pathlib import Path
    import sys

    args = parse_args(argv)
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f'Refusing to overwrite nonempty output: {output}')
    if not args.smoke and (args.trials != 100 or args.horizon < 1000):
        raise ValueError('Normal promotion requires exactly 100 trials and at least 1000 horizon steps')
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    stage_path = args.stage_config.resolve(strict=True)
    stage_bytes = stage_path.read_bytes()
    stage_digest = hashlib.sha256(stage_bytes).hexdigest()
    stage = json.loads(stage_bytes)
    nominal_horizon = args.horizon
    trials, horizon = (2, 32) if args.smoke else (args.trials, args.horizon)
    validate_stage(stage, horizon=horizon, smoke=args.smoke, nominal_horizon=nominal_horizon)
    restore = args.restore.resolve(strict=True)
    if not restore.is_dir() or not any(restore.rglob('*')):
        raise ValueError('--restore must be a nonempty Brax checkpoint directory')
    metadata = load_checkpoint_metadata(restore)
    terrain_config = load_terrain_config(stage)
    terrain_path = None if stage['terrain'] == 'flat' else Path(stage.get('terrain_config_path', root / 'configs/terrain.yaml'))
    terrain_bytes = None if terrain_path is None else terrain_path.read_bytes()

    import jax
    import jax.numpy as jnp
    from brax.training.agents.ppo import checkpoint as ppo_checkpoint
    from scripts.train_kaggle import checkpoint_sha256
    from src.envs.g1_campaign import make_campaign_env

    checkpoint_digest = checkpoint_sha256(restore)
    policy = ppo_checkpoint.load_policy(str(restore), deterministic=True)
    # One raw environment and compiled scan per stage. Commands and lanes are
    # dynamic arguments; never wrap with the PPO timeout/autoreset wrappers.
    env = make_campaign_env(stage, terrain_config=terrain_config)
    if stage['terrain'] == 'mixed' and (not hasattr(env, 'reset_on_lane')
            or tuple(getattr(env, 'categories', ())) != tuple(stage['categories'])):
        raise ValueError('Campaign mixed environment is not ready: exact category reset lanes required')
    if env.action_size != 29 or not math.isfinite(float(env.dt)) or float(env.dt) <= 0:
        raise ValueError('Invalid campaign action/dt contract')
    dt = float(env.dt)
    validate_stage(stage, horizon=horizon, dt=dt, smoke=args.smoke, nominal_horizon=nominal_horizon)
    if not args.smoke and dt * horizon < 20. - 1e-9:
        raise ValueError('Normal promotion requires at least 20 seconds')
    rollout = make_trial_rollout(env, policy, horizon=horizon)
    evaluate = jax.jit(jax.vmap(rollout, in_axes=(0, None, None)))
    results = []
    for case_index, case in enumerate(stage['eval_cases']):
        commands = jnp.asarray(command_schedule(case, horizon, smoke=args.smoke, nominal_horizon=nominal_horizon))
        category = case.get('category')
        lane = 0 if category is None else stage['categories'].index(category)
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(args.seed), case_index), trials)
        records = []
        for begin in range(0, trials, 4):
            traces = jax.device_get(evaluate(keys[begin:begin + 4], commands, jnp.int32(lane)))
            for index in range(len(traces['done'])):
                trace = {name: values[index] for name, values in traces.items()}
                record = aggregate_trial(case, trace, dt=dt, smoke=args.smoke, nominal_horizon=nominal_horizon)
                record['trial_index'] = begin + index
                records.append(record)
        results.append(dict(id=case['id'], per_trial=records))
        print(json.dumps(dict(case_id=case['id'], trials=len(records),
                              successes=sum(record['success'] for record in records)), allow_nan=False), flush=True)
    if (stage_path.read_bytes() != stage_bytes or checkpoint_sha256(restore) != checkpoint_digest
            or load_checkpoint_metadata(restore) != metadata
            or (terrain_path is not None and terrain_path.read_bytes() != terrain_bytes)):
        raise ValueError('Evaluation input changed during rollout; refusing a stale promotion report')
    report = build_report(stage, results, checkpoint=restore, checkpoint_sha256=checkpoint_digest,
                          stage_config_sha256=stage_digest, trials=trials, horizon=horizon, smoke=args.smoke,
                          checkpoint_metadata=metadata, dt=dt, seed=args.seed, nominal_horizon=nominal_horizon)
    if terrain_bytes is not None:
        report.update(terrain_config_path=str(terrain_path),
                      terrain_config_sha256=hashlib.sha256(terrain_bytes).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / 'report.json.tmp'
    with temporary.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output / 'report.json')
    print(json.dumps(dict(report=str(output / 'report.json'), passed=report['passed'], smoke=report['smoke'])), flush=True)
    return report


if __name__ == '__main__':
    main()
