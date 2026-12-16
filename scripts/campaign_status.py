#!/usr/bin/env python3
"""Read-only campaign heartbeat. No ML dependencies, scheduling, or process control."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time

TERMINAL_PHASES = {'complete', 'quality_failed', 'error', 'stopped'}


def campaign_directory(path):
    path = Path(path).resolve()
    if path.is_file():
        if path.name == 'state.json':
            return path.parent
        config = json.loads(path.read_text())
        return Path(config['output_dir'])
    return path


def metric_records(path, state):
    """Bounded tail; ignore partial/malformed/foreign records, never infer steps."""
    path = Path(path)
    if not path.is_file():
        return [], None
    with path.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        offset = max(0, size - 262144)
        stream.seek(offset)
        if offset:
            stream.readline()
        lines = stream.read().splitlines()
    records = []
    for line in lines:
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                continue
            if 'stage_id' in record and record['stage_id'] != state.get('stage_id'):
                continue
            if 'run' in record and record['run'] != state.get('current_run'):
                continue
            step = record.get('steps', record.get('step'))
            elapsed = record.get('elapsed_seconds')
            if type(step) is not int or step < 0:
                continue
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                continue
            records.append((step, float(elapsed), record))
        except (ValueError, TypeError):
            continue
    return records, path.stat().st_mtime


def build_status(campaign, *, now=None):
    now = time.time() if now is None else now
    output = campaign_directory(campaign)
    state_path = output / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {'phase': 'startup'}
    phase = state.get('phase', 'startup')
    terminal = bool(state.get('terminal')) or phase in TERMINAL_PHASES
    elapsed_end = state.get('ended_at', state.get('updated_at', now)) if terminal else now
    status = dict(timestamp=datetime.fromtimestamp(now).astimezone().isoformat(timespec='seconds'),
                  phase=phase, stage_id=state.get('stage_id'), block=state.get('block', 0),
                  pid=state.get('pid'), terminal=terminal,
                  needs_recovery=bool(state.get('needs_recovery')),
                  elapsed_seconds=max(0, elapsed_end - state.get('started_at', elapsed_end)),
                  completed_new_steps=state.get('global_new_steps', 0),
                  metric_steps=None, metric_elapsed_seconds=None, metric_age_seconds=None,
                  metric_age_source=None, metrics_path=state.get('metrics_path'), eta_seconds=None,
                  eta_scope='current_training_run', error=state.get('error'),
                  stop_reason=state.get('stop_reason'))
    if not state.get('metrics_path'):
        return status
    records, modified = metric_records(state['metrics_path'], state)
    if not records:
        return status
    step, elapsed, record = records[-1]
    recorded_at = record.get('timestamp')
    timestamp_valid = type(recorded_at) in (int, float) and math.isfinite(recorded_at)
    age = now - (recorded_at if timestamp_valid else modified)
    status.update(metric_steps=step, metric_elapsed_seconds=elapsed,
                  metric_age_seconds=max(0, age),
                  metric_age_source='record_timestamp' if timestamp_valid else 'file_mtime')
    if len(records) >= 2 and phase == 'training' and not status['terminal']:
        previous_step, previous_elapsed, _ = records[-2]
        target = state.get('current_target_steps')
        if isinstance(target, int) and elapsed > previous_elapsed and step > previous_step:
            status['eta_seconds'] = max(0, target - step) * (elapsed - previous_elapsed) / (step - previous_step)
    return status


def format_status(status):
    steps = '?' if status['metric_steps'] is None else f'{status["metric_steps"]:,}'
    age = '?' if status['metric_age_seconds'] is None else f'{status["metric_age_seconds"]:.0f}s'
    eta = 'chưa đủ dữ liệu' if status['eta_seconds'] is None else f'{status["eta_seconds"] / 60:.1f} phút (khối hiện tại)'
    text = (f'[{status["timestamp"]}] {status["phase"]} | chặng={status["stage_id"] or "-"}'
            f' khối={status["block"]} pid={status["pid"] or "-"} | bước thực={steps}'
            f' | đã chạy={status["elapsed_seconds"] / 3600:.2f} giờ'
            f' | ETA={eta} | tuổi bản ghi={age} ({status["metric_age_source"] or "-"})'
            f' | TERMINAL={int(status["terminal"])}')
    if status.get('needs_recovery'):
        text += ' | cần phục hồi thủ công'
    if status.get('stop_reason') or status.get('error'):
        text += ' | ' + str(status.get('stop_reason') or status['error'])
    return text


def gpu_status():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True,
                                timeout=3, check=False)
        return result.stdout.strip() if result.returncode == 0 else 'không có dữ liệu GPU'
    except (OSError, subprocess.TimeoutExpired):
        return 'không có dữ liệu GPU'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', required=True, type=Path, help='Campaign config, output directory, or state.json')
    parser.add_argument('--json', action='store_true', help='Machine-readable status with terminal boolean')
    parser.add_argument('--gpu', action='store_true', help='Optional read-only nvidia-smi query')
    args = parser.parse_args(argv)
    try:
        status = build_status(args.campaign)
        if args.gpu:
            status['gpu'] = gpu_status()
        print(json.dumps(status, ensure_ascii=False) if args.json else format_status(status))
        if args.gpu and not args.json:
            print('GPU: ' + status['gpu'])
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Lỗi đọc trạng thái: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
