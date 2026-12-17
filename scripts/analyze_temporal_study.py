#!/usr/bin/env python3
"""Tables and slide-ready plots from a temporal-study summary.json.

Writes to --out (default <run>/analysis):
  results.csv       one row per (job, scenario, case)
  table.md          mean ± std over seeds per model, scenario and case
  retention.md      S1-S3 gate cases passed at nominal friction, per model
  <metric>.png      grouped bars per scenario (one panel per command), seed dots,
                    dashed line = base checkpoint before fine-tuning
"""

import argparse
import csv
import json
import math
from pathlib import Path

# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs for 3 series).
COLORS = {'M1': '#257de0', 'M2': '#f47230', 'M3': '#00b894'}
LABELS = {'M1': 'M1 no history', 'M2': 'M2 noise inputs (control)', 'M3': 'M3 5-step history'}
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
METRICS = {
    'survival': ('Survival rate', '{:.0%}', (0, 1.02)),
    'error': ('Velocity error, 1 s average (m/s)', '{:.3f}', None),
    'mean_recovery_s': ('Time to recover after push / switch (s)', '{:.2f}', None),
    'recovered_fraction': ('Episodes recovered', '{:.0%}', (0, 1.02)),
}
SCENARIO_LABELS = {'nominal': 'Nominal\nμ 1.0', 'low_friction': 'Slippery\nμ 0.25 (unseen)',
                   'friction_switch': 'Switch\nμ 1.0 → 0.3', 'push': 'Side push\n1 m/s'}
STUDY_CASES = ('walk0p5', 'walk1p0', 'run2p0')
CASE_LABELS = {'walk0p5': 'Walk 0.5 m/s', 'walk1p0': 'Walk 1.0 m/s', 'run2p0': 'Run 2.0 m/s'}


def rows_from(summary):
    for job, info in summary['jobs'].items():
        for scenario, cases in info.get('results', {}).items():
            for case, r in cases.items():
                yield dict(job=job, model='base' if job == 'base' else info['model'], seed=info['seed'],
                           scenario=scenario, case=case, passed=r.get('passed'),
                           **{m: r.get(m) for m in METRICS})


def stats(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    if not v:
        return None, None, 0
    mean = sum(v) / len(v)
    std = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.
    return mean, std, len(v)


def write_tables(rows, models, scenarios, out):
    with (out / 'results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ['# Temporal-context study: mean ± std over seeds (n = seeds)', '']
    for scenario in scenarios:
        lines += [f'## {scenario}', '', '| Case | Model | Survival | Error 1 s (m/s) | Recovered | Recovery (s) | n |',
                  '|---|---|---|---|---|---|---|']
        for case in STUDY_CASES:
            for model in ['base'] + models:
                sel = [r for r in rows if r['model'] == model and r['scenario'] == scenario and r['case'] == case]
                if not sel:
                    continue
                cells = []
                for metric in ('survival', 'error', 'recovered_fraction', 'mean_recovery_s'):
                    mean, std, n = stats(r[metric] for r in sel)
                    fmt = METRICS[metric][1]
                    cells.append('—' if mean is None else f'{fmt.format(mean)} ± {fmt.format(std)}')
                lines.append(f'| {case} | {model} | ' + ' | '.join(cells) + f' | {len(sel)} |')
        lines.append('')
    (out / 'table.md').write_text('\n'.join(lines))
    ret = ['# Retention: gate cases passed at nominal friction', '', '| Model | Seed | Passed | Failed cases |',
           '|---|---|---|---|']
    for job in sorted({r['job'] for r in rows}):
        sel = [r for r in rows if r['job'] == job and r['scenario'] == 'nominal']
        if sel:
            failed = [r['case'] for r in sel if not r['passed']]
            ret.append(f'| {sel[0]["model"]} | {sel[0]["seed"]} | {len(sel) - len(failed)}/{len(sel)} | '
                       f'{", ".join(failed) or "—"} |')
    (out / 'retention.md').write_text('\n'.join(ret) + '\n')


def plot_metric(rows, models, scenarios, metric, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if metric in ('mean_recovery_s', 'recovered_fraction'):
        scenarios = [s for s in scenarios if s in ('push', 'friction_switch')]
    if not scenarios or not any(r[metric] is not None for r in rows):
        return None
    title, fmt, ylim = METRICS[metric]
    fig, axes = plt.subplots(1, len(STUDY_CASES), figsize=(4.2 * len(STUDY_CASES), 4.2), sharey=True)
    width = 0.8 / len(models)
    for ax, case in zip(axes, STUDY_CASES):
        for i, model in enumerate(models):
            for j, scenario in enumerate(scenarios):
                sel = [r[metric] for r in rows if r['model'] == model and r['scenario'] == scenario
                       and r['case'] == case and r[metric] is not None]
                mean, std, n = stats(sel)
                if mean is None:
                    continue
                x = j + (i - (len(models) - 1) / 2) * width
                ax.bar(x, mean, width * 0.92, color=COLORS[model], label=LABELS[model] if j == 0 else None,
                       yerr=std if n > 1 else None, error_kw=dict(ecolor=TEXT2, elinewidth=1, capsize=2),
                       zorder=2)
                ax.scatter([x] * len(sel), sel, s=10, color=TEXT, zorder=3, linewidths=0)
            for j, scenario in enumerate(scenarios):
                base = [r[metric] for r in rows if r['model'] == 'base' and r['scenario'] == scenario
                        and r['case'] == case and r[metric] is not None]
                if base and i == 0:
                    ax.hlines(base[0], j - 0.45, j + 0.45, colors=TEXT2, linestyles='dashed', linewidth=1,
                              zorder=4, label='Before fine-tuning' if j == 0 else None)
        ax.set_xticks(range(len(scenarios)), [SCENARIO_LABELS.get(s, s) for s in scenarios], fontsize=8,
                      color=TEXT)
        ax.set_title(CASE_LABELS[case], fontsize=11, color=TEXT)
        ax.grid(axis='y', color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylabel(title, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = out / f'{metric}.png'
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    summary = json.loads((a.run_dir / 'summary.json').read_text())
    out = a.out or a.run_dir / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    rows = list(rows_from(summary))
    if not rows:
        raise SystemExit('summary.json has no results yet')
    models = [m for m in COLORS if any(r['model'] == m for r in rows)]
    scenarios = [s for s in SCENARIO_LABELS if any(r['scenario'] == s for r in rows)]
    write_tables(rows, models, scenarios, out)
    for metric in METRICS:
        path = plot_metric(rows, models, scenarios, metric, out)
        if path:
            print(f'wrote {path}')
    print(f'wrote {out / "table.md"}, {out / "retention.md"}, {out / "results.csv"}')


if __name__ == '__main__':
    main()
