#!/usr/bin/env python3
"""Send training progress to Telegram. Run it from cron every few minutes (stdlib only).

Each run:
  * forwards new lines of <run-dir>/curriculum.log (block started, gate tests, PASSED, ...);
  * sends a status summary every --heartbeat-hours, and when you send /status to the bot;
  * warns once when no tmux session is left (the job finished or crashed).

Credentials come from ~/.tg_notify.env (chmod 600):
    TG_TOKEN=123456:ABC...
    TG_CHAT_ID=123456789

Run as a service (answers /status within seconds, restarts on reboot):
    python3 scripts/notify_telegram.py --loop      # e.g. inside a tmux session
or from cron every 5 minutes (one pass per run):
    */5 * * * * /usr/bin/python3 $HOME/Bipedal-Locomotion/scripts/notify_telegram.py >> $HOME/tg_notify.log 2>&1
Test once by hand:
    python3 scripts/notify_telegram.py --test
"""

import argparse
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = HOME / '.tg_notify.env'
STATE_FILE = HOME / '.tg_notify_state.json'


def load_env():
    env = {}
    for line in ENV_FILE.read_text().splitlines():
        if '=' in line and not line.lstrip().startswith('#'):
            k, v = line.split('=', 1)
            env[k.strip()] = v.strip().strip('"\'')
    return env['TG_TOKEN'], env['TG_CHAT_ID']


def api(token, method, **params):
    data = urllib.parse.urlencode(params).encode()
    with urllib.request.urlopen(f'https://api.telegram.org/bot{token}/{method}', data, timeout=30) as r:
        return json.loads(r.read())


def send(token, chat_id, text):
    for i in range(0, len(text), 3900):  # Telegram's limit is 4096 characters
        api(token, 'sendMessage', chat_id=chat_id, text=text[i:i + 3900])


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f'({e})'


def tail_json(path):
    """Last JSON line of a (possibly large) .jsonl file."""
    try:
        with path.open('rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            lines = f.read().decode(errors='ignore').strip().splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def run_status(run):
    state_path = run / 'state.json'
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text())
    out = [f'📁 {run.name}']
    if 'stage' in state:  # curriculum supervisor
        out.append(f"Stage {state['stage']}, blocks without improvement: {state.get('stale')}")
        if state.get('history'):
            h = state['history'][-1]
            res = h.get('results') or {}
            ok = sum(1 for r in res.values() if r.get('passed'))
            out.append(f"Last tests: {h.get('stage')} block {h.get('block')}: {ok}/{len(res)} passed")
        if state.get('passed_checkpoint'):
            out.append(f"Passed checkpoint: {state['passed_checkpoint']}")
        if state.get('stopped'):
            out.append(f"STOPPED: {state['stopped']}")
    # Progress of the newest training block in this run.
    metrics = sorted(run.glob('*/train/metrics.jsonl'), key=lambda p: p.stat().st_mtime)
    if not metrics:
        metrics = sorted(run.glob('**/metrics.jsonl'), key=lambda p: p.stat().st_mtime)
    if metrics:
        m = tail_json(metrics[-1])
        if m:
            total = state.get('args', {}).get('block_steps') or 49_152_000
            sps = m.get('training/sps') or m.get('episode/sps') or 0
            left = (total - m['steps']) / sps / 60 if sps else float('nan')
            ep_len = m.get('episode/length')
            out.append(f"{metrics[-1].parent.parent.name}: {m['steps'] / 1e6:.1f}M/{total / 1e6:.0f}M steps"
                       f" ({100 * m['steps'] / total:.0f}%), {sps:,.0f} sps, ~{left:.0f} min left"
                       + (f", ep len {ep_len:.0f}" if ep_len else ''))
    return '\n'.join(out)


def status_text(runs):
    parts = [f"🖥 {sh('hostname')} · {time.strftime('%Y-%m-%d %H:%M %Z')}"]
    parts.append('tmux: ' + (sh('tmux ls 2>/dev/null') or 'none'))
    parts.append('GPU: ' + sh('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'))
    parts.append('RAM: ' + sh("free -h | awk '/Mem/{print $3\"/\"$2}'") + ' · disk free: '
                 + sh("df -h / | awk 'NR==2{print $4}'"))
    for run in runs:
        s = run_status(run)
        if s:
            parts.append(s)
    return '\n'.join(parts)


def tick(a, token, chat_id, st, poll_seconds):
    # 1. /status requests sent to the bot (long poll: replies within seconds).
    try:
        upd = api(token, 'getUpdates', offset=st.get('offset', 0), timeout=poll_seconds)
        wants_status = False
        for u in upd.get('result', []):
            st['offset'] = u['update_id'] + 1
            msg = u.get('message') or {}
            if str(msg.get('chat', {}).get('id')) == str(chat_id) and msg.get('text', '').startswith('/status'):
                wants_status = True
        if wants_status:
            send(token, chat_id, status_text(a.runs))
    except Exception as e:  # noqa: BLE001
        print('getUpdates failed:', e, flush=True)
        time.sleep(5)

    # 2. New supervisor log lines.
    new = []
    for run in a.runs:
        log = run / 'curriculum.log'
        if log.is_file():
            lines = log.read_text().splitlines()
            seen = st['lines'].get(str(log), 0)
            if len(lines) < seen:
                seen = 0
            new += [f'[{run.name}] {line}' for line in lines[seen:]]
            st['lines'][str(log)] = len(lines)
    if new:
        def flag(line):
            if 'PASSED' in line or 'DONE' in line:
                return '🎉 '
            if 'passed=True' in line:
                return '✅ '
            if 'passed=False' in line:  # a gate test not met yet: normal while a stage trains
                return '❌ '
            if any(w in line for w in ('failed', 'FAILED', 'Halting', 'STOP', 'stopped')):
                return '⚠️ '  # the supervisor itself stopped or crashed
            return ''
        flagged = [flag(l) + l for l in new]
        send(token, chat_id, '\n'.join(flagged))

    # 3. Periodic heartbeat.
    now = time.time()
    if now - st.get('last_heartbeat', 0) >= a.heartbeat_hours * 3600:
        send(token, chat_id, '⏱ Status\n' + status_text(a.runs))
        st['last_heartbeat'] = now

    # 4. Job ended: no tmux session left.
    running = bool(sh('tmux ls 2>/dev/null'))
    if st.get('was_running') and not running:
        tail = sh(f'tail -n 15 {ROOT}/logs/*.log 2>/dev/null')
        send(token, chat_id, '🛑 No tmux session is running any more (job finished or crashed). '
             'Remember to Stop the EC2 instance if nothing else is queued.\n' + tail)
    st['was_running'] = running

    STATE_FILE.write_text(json.dumps(st))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', type=Path,
                   default=[ROOT / 'runs/study_K25', ROOT / 'runs/study_long', ROOT / 'runs/terrain_study'])
    p.add_argument('--heartbeat-hours', type=float, default=3.0)
    p.add_argument('--test', action='store_true', help='Send one status message now')
    p.add_argument('--loop', action='store_true',
                   help='Run forever (systemd service); /status is answered within seconds')
    a = p.parse_args()
    token, chat_id = load_env()
    st = json.loads(STATE_FILE.read_text()) if STATE_FILE.is_file() else {}
    st.setdefault('lines', {})

    if a.test:
        send(token, chat_id, '✅ Telegram notifier works.\n' + status_text(a.runs))
        return
    if not a.loop:
        tick(a, token, chat_id, st, poll_seconds=0)
        return
    while True:
        try:
            tick(a, token, chat_id, st, poll_seconds=25)
        except Exception as e:  # noqa: BLE001  (network hiccups must not kill the service)
            print('tick failed:', e, flush=True)
            time.sleep(30)


if __name__ == '__main__':
    main()
