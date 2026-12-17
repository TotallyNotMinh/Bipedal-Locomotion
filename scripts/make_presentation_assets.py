#!/usr/bin/env python3
"""Slide-ready plots of a periodic_v3 curriculum run (scripts/run_v3_curriculum.py).

Reads <run>/state.json (gate results per block) and <run>/<stage>_blockNN/train/metrics.jsonl
(PPO training metrics) and writes to --out:
  learning_curve.png   mean episode return over environment steps, stages marked
  gates_per_block.png  gate tests passed after every block, stages marked
  s4_single_leg.png    S4 single-leg metrics per block with their gate limits
  curriculum.md        one line per evaluated block
"""

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_temporal_study import GRID, TEXT, TEXT2  # noqa: E402

BLUE, ORANGE = '#257de0', '#f47230'
BLOCK_RE = re.compile(r'^(S\d)_block(\d\d)$')
STAGE_NAMES = {'S1': 'S1 stand & walk', 'S2': 'S2 omni-walk & turn', 'S3': 'S3 run', 'S4': 'S4 single leg'}


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)


def mark_stages(ax, spans):
    """Alternating light bands with the stage name on top."""
    for i, (stage, x0, x1) in enumerate(spans):
        if i % 2:
            ax.axvspan(x0, x1, color='#f4f4f4', zorder=0, linewidth=0)
        ax.text((x0 + x1) / 2, 1.01, STAGE_NAMES.get(stage, stage), transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8, color=TEXT2)


def return_key(record):
    for key in ('episode/sum_reward', 'eval/episode_reward'):
        if key in record:
            return key
    return next((k for k in record if k.endswith('sum_reward')), None)


def learning_curve(run, plt, out):
    xs, ys, spans, offset = [], [], [], 0
    for d in sorted(p for p in run.iterdir() if BLOCK_RE.match(p.name)):
        path = d / 'train' / 'metrics.jsonl'
        if not path.is_file():
            continue
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        key = next((return_key(r) for r in records if return_key(r)), None)
        if not records or key is None:
            continue
        stage = BLOCK_RE.match(d.name).group(1)
        start = offset
        for r in records:
            if key in r:
                xs.append((offset + r['steps']) / 1e6)
                ys.append(r[key])
        offset += records[-1]['steps']
        if spans and spans[-1][0] == stage:
            spans[-1] = (stage, spans[-1][1], offset / 1e6)
        else:
            spans.append((stage, start / 1e6, offset / 1e6))
    if not xs:
        return None
    fig, ax = plt.subplots(figsize=(9, 3.6))
    mark_stages(ax, spans)
    ax.plot(xs, ys, color=BLUE, linewidth=2)
    ax.set_xlabel('Environment steps (millions)', color=TEXT)
    ax.set_ylabel('Mean episode return', color=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / 'learning_curve.png', dpi=200)
    plt.close(fig)
    return out / 'learning_curve.png'


def gates_per_block(history, plt, out):
    if not history:
        return None
    x = list(range(1, len(history) + 1))
    passed = [sum(bool(r.get('passed')) for r in h['results'].values()) for h in history]
    total = [len(h['results']) for h in history]
    spans = []
    for i, h in enumerate(history, start=1):
        if spans and spans[-1][0] == h['stage']:
            spans[-1] = (h['stage'], spans[-1][1], i + 0.5)
        else:
            spans.append((h['stage'], i - 0.5, i + 0.5))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    mark_stages(ax, spans)
    ax.bar(x, passed, 0.7, color=BLUE, label='Tests passed', zorder=2)
    ax.stairs(total, [i - 0.5 for i in x] + [x[-1] + 0.5], color=TEXT2, linewidth=1, linestyle='dashed',
              label='Tests in the gate (stage + all earlier)', zorder=3)
    ax.set_xlabel('Training block (49M steps each)', color=TEXT)
    ax.set_ylabel('Gate tests', color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    style(ax)
    fig.tight_layout()
    fig.savefig(out / 'gates_per_block.png', dpi=200)
    plt.close(fig)
    return out / 'gates_per_block.png'


def s4_single_leg(history, plt, out):
    s4 = [h for h in history if h['stage'] == 'S4']
    if not s4:
        return None
    blocks = [h['block'] for h in s4]
    panels = [('Raised foot touching (stand)', 'lift_touch', ('stand_l', 'stand_r'), 0.02, '{:.0%}', 'max'),
              ('Flight fraction (hop)', 'flight', ('hop_l', 'hop_r'), 0.25, '{:.0%}', 'min'),
              ('Hop height (m)', 'apex', ('hop_l', 'hop_r'), 0.10, '{:.2f}', 'min')]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (title, key, cases, limit, _, kind) in zip(axes, panels):
        for case, color, side in zip(cases, (BLUE, ORANGE), ('left foot', 'right foot')):
            ys = [h['results'].get(case, {}).get(key) for h in s4]
            pts = [(b, y) for b, y in zip(blocks, ys) if y is not None]
            if pts:
                ax.plot(*zip(*pts), color=color, linewidth=2, marker='o', markersize=4, label=f'on {side}')
        ax.axhline(limit, color=TEXT2, linestyle='dashed', linewidth=1, label=f'gate {kind} {limit:g}')
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlabel('S4 block', color=TEXT)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / 's4_single_leg.png', dpi=200)
    plt.close(fig)
    return out / 's4_single_leg.png'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True, help='Curriculum run directory')
    p.add_argument('--out', type=Path, help='Default <run>/presentation')
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    global MaxNLocator
    from matplotlib.ticker import MaxNLocator

    run = a.run_dir.resolve()
    out = (a.out or run / 'presentation').resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads((run / 'state.json').read_text()) if (run / 'state.json').is_file() else {}
    history = state.get('history', [])
    lines = ['| Stage | Block | Passed | Failed tests |', '|---|---|---|---|']
    for h in history:
        failed = [k for k, r in h['results'].items() if not r.get('passed')]
        lines.append(f'| {h["stage"]} | {h["block"]} | {len(h["results"]) - len(failed)}/{len(h["results"])} | '
                     f'{", ".join(failed) or "—"} |')
    (out / 'curriculum.md').write_text('\n'.join(lines) + '\n')
    for made in (learning_curve(run, plt, out), gates_per_block(history, plt, out), s4_single_leg(history, plt, out)):
        if made:
            print(f'wrote {made}')
    print(f'wrote {out / "curriculum.md"}')


if __name__ == '__main__':
    main()
