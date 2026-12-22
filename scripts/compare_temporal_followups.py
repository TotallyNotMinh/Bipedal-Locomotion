#!/usr/bin/env python3
"""Compare temporal-study runs (follow-up experiments) side by side.

Each --run LABEL=DIR names a run directory with a summary.json (scripts/run_temporal_study.py).
Writes to --out:
  followups.md          survival and 1 s velocity error, mean ± std over seeds, per (run, model)
  by_block.md / .png    survival against fine-tuning blocks, from --eval-blocks results

Example:
  python scripts/compare_temporal_followups.py --out docs/study_results/followups \\
      --run K5=runs/study --run K25=runs/study_K25 --run long=runs/study_long --seeds 0 1 2
"""

import argparse
import json
from pathlib import Path

from analyze_temporal_study import COLORS, GRID, SCENARIO_LABELS, STUDY_CASES, TEXT, TEXT2, stats


def load(spec, seeds):
    label, _, path = spec.partition('=')
    if not path:
        raise SystemExit(f'--run must be LABEL=DIR, got {spec!r}')
    summary = json.loads((Path(path) / 'summary.json').read_text())
    jobs = {j: i for j, i in summary['jobs'].items()
            if j != 'base' and (seeds is None or i['seed'] in seeds)}
    return label, summary, jobs


def cell(jobs, model, scenario, case, metric, results_key='results', block=None):
    vals = []
    for info in jobs.values():
        if info['model'] != model:
            continue
        res = info.get(results_key, {})
        if block is not None:
            res = res.get(str(block), {}) if block != info['blocks'] else info.get('results', {})
        r = res.get(scenario, {}).get(case, {})
        if r.get(metric) is not None:
            vals.append(r[metric])
    return stats(vals)


def fmt(mean, std, n, pct):
    if mean is None:
        return '—'
    return f'{mean:.0%} ± {std:.0%}' if pct else f'{mean:.3f} ± {std:.3f}'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', required=True, help='LABEL=RUN_DIR (repeatable)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='*', help='Only these seeds (so all runs use the same seeds)')
    a = p.parse_args()
    seeds = set(a.seeds) if a.seeds else None
    runs = [load(s, seeds) for s in a.run]
    a.out.mkdir(parents=True, exist_ok=True)

    scenarios = [s for s in SCENARIO_LABELS
                 if any(s in i.get('results', {}) for _, _, jobs in runs for i in jobs.values())]
    lines = ['# Temporal-study follow-ups: mean ± std over seeds', '',
             'Runs: ' + ', '.join(f'**{label}** (K={s["history_steps"]}, {s["blocks"]} blocks)'
                                  for label, s, _ in runs), '']
    for scenario in scenarios:
        lines += [f'## {scenario}', '', '| Case | Run | Model | Survival | Error 1 s (m/s) | n |',
                  '|---|---|---|---|---|---|']
        for case in STUDY_CASES:
            for label, _, jobs in runs:
                for model in COLORS:
                    surv = cell(jobs, model, scenario, case, 'survival')
                    if surv[0] is None:
                        continue
                    err = cell(jobs, model, scenario, case, 'error')
                    lines.append(f'| {case} | {label} | {model} | {fmt(*surv, True)} | {fmt(*err, False)} '
                                 f'| {surv[2]} |')
        lines.append('')
    (a.out / 'followups.md').write_text('\n'.join(lines))
    print(f'wrote {a.out / "followups.md"}')

    # Survival against training length, for runs evaluated with --eval-blocks.
    curves = []
    for label, summary, jobs in runs:
        blocks = sorted({int(b) for i in jobs.values() for b in i.get('results_by_block', {})})
        if blocks:
            curves.append((label, jobs, blocks + [summary['blocks']]))
    if not curves:
        return
    lines = ['# Survival against fine-tuning blocks (1 block = 49 M steps)', '']
    for label, jobs, blocks in curves:
        lines += [f'## {label}', '', '| Scenario | Case | Model | ' + ' | '.join(f'block {b}' for b in blocks) + ' |',
                  '|---|---|---|' + '---|' * len(blocks)]
        for scenario in scenarios:
            for case in STUDY_CASES:
                for model in COLORS:
                    row = [cell(jobs, model, scenario, case, 'survival', 'results_by_block', b) for b in blocks]
                    if all(m is None for m, _, _ in row):
                        continue
                    lines.append(f'| {scenario} | {case} | {model} | ' + ' | '.join(fmt(*r, True) for r in row) + ' |')
        lines.append('')
    (a.out / 'by_block.md').write_text('\n'.join(lines))
    print(f'wrote {a.out / "by_block.md"}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hard = [s for s in ('low_friction', 'push', 'friction_switch_hard', 'slippery_push') if s in scenarios]
    for label, jobs, blocks in curves:
        fig, axes = plt.subplots(len(hard), len(STUDY_CASES), figsize=(3.6 * len(STUDY_CASES), 2.8 * len(hard)),
                                 sharex=True, sharey=True, squeeze=False)
        for r, scenario in enumerate(hard):
            for c, case in enumerate(STUDY_CASES):
                ax = axes[r][c]
                for model, color in COLORS.items():
                    pts = [(b, cell(jobs, model, scenario, case, 'survival', 'results_by_block', b)) for b in blocks]
                    pts = [(b, m, s) for b, (m, s, _) in pts if m is not None]
                    if not pts:
                        continue
                    xs, ms, ss = zip(*pts)
                    ax.plot(xs, ms, marker='o', color=color, label=model, linewidth=2)
                    ax.fill_between(xs, [m - s for m, s in zip(ms, ss)], [m + s for m, s in zip(ms, ss)],
                                    color=color, alpha=0.15, linewidth=0)
                ax.set_ylim(0, 1.02)
                ax.grid(color=GRID, linewidth=0.8)
                for side in ('top', 'right'):
                    ax.spines[side].set_visible(False)
                ax.tick_params(colors=TEXT2, labelsize=8)
                if r == 0:
                    ax.set_title(case, fontsize=10, color=TEXT)
                if c == 0:
                    ax.set_ylabel(SCENARIO_LABELS[scenario].replace('\n', ' '), fontsize=8, color=TEXT)
                if r == len(hard) - 1:
                    ax.set_xlabel('Fine-tuning blocks', fontsize=8, color=TEXT2)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        path = a.out / f'survival_by_block_{label}.png'
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f'wrote {path}')


if __name__ == '__main__':
    main()
