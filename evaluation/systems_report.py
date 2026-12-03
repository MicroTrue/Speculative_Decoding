"""Build reviewable systems tables and SVG figures from completed benchmark runs."""

import argparse
from collections import defaultdict
import html
import json
from pathlib import Path

import numpy as np


def bar_chart(path, rows, title, value_key, label_key, reference=None):
    if not rows:
        return
    width, left, top, row_height = 860, 250, 65, 40
    height = top + len(rows) * row_height + 40
    maximum = max(float(row[value_key]) for row in rows)
    maximum = max(maximum, reference or 0, 1e-8) * 1.15
    scale = (width - left - 90) / maximum
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="white"/>',
                f'<text x="20" y="30" font-family="sans-serif" font-size="18">{html.escape(title)}</text>']
    if reference is not None:
        x = left + reference * scale
        elements.append(f'<path d="M{x} {top-15} V{height-30}" stroke="#777" stroke-dasharray="5 4"/>')
    for index, row in enumerate(rows):
        y = top + index * row_height
        value = float(row[value_key])
        elements.extend([f'<text x="{left-12}" y="{y+18}" text-anchor="end" font-family="sans-serif" font-size="13">{html.escape(str(row[label_key]))}</text>',
                         f'<rect x="{left}" y="{y}" width="{value*scale}" height="25" fill="#2864a5"/>',
                         f'<text x="{left+value*scale+8}" y="{y+18}" font-family="sans-serif" font-size="13">{value:.3f}</text>'])
    elements.append('</svg>')
    path.write_text('\n'.join(elements)+'\n')


def report(run_dir):
    suites = {}
    for name in ('public', 'retrieval', 'target-only'):
        path = run_dir / name / 'summary.json'
        if not path.exists():
            raise ValueError(f'Cannot report an incomplete benchmark suite: {name}')
        summary = json.loads(path.read_text())
        if not summary['all_output_equivalent']:
            raise ValueError('Cannot report speedup from unequal output tokens')
        suites[name] = summary
    lines = ['# Cached decoding systems validation', '',
             f"GPU: {suites['public']['gpu']}; precision: {suites['public']['dtype']}; backend: {suites['public']['attention_backend']}.", '',
             'This is a validation pilot using public smoke prompts and two retrieval families.',
             'It is not the final PG-19/UltraChat evaluation or an M2/M3 comparison.', '',
             '| Suite / method | Examples | E2E speedup | Decode speedup | Acceptance | Peak allocated GiB |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    chart = []
    for name, suite in suites.items():
        for key, values in suite['summary'].items():
            acceptance = values['acceptance_rate']
            lines.append(f"| {name}/{key} | {values['examples']} | {values['speedup_end_to_end']:.3f} | {values['speedup_decode']:.3f} | {acceptance:.3f} | {values['peak_allocated_bytes']/1024**3:.2f} |" if acceptance is not None else
                         f"| {name}/{key} | {values['examples']} | {values['speedup_end_to_end']:.3f} | {values['speedup_decode']:.3f} | — | {values['peak_allocated_bytes']/1024**3:.2f} |")
            if name != 'target-only':
                chart.append({'label': f'{name}/{key.split("/")[-1]}', 'speedup': values['speedup_end_to_end']})
    lines += ['', 'Speedup <1 is a slowdown. Prefill includes both models for speculative runs.',
              'FP32/SDPA correctness is checked against HF cached target generation on every example.',
              'All warmup, timed, and profiled runs must match the target token IDs.',
              'Detailed exploratory confidence intervals are in each suite summary.json.', '',
              '![End-to-end speedup](speedup.svg)', '']
    bar_chart(run_dir/'speedup.svg', chart, 'End-to-end speedup over cached target-only (validation pilot)', 'speedup', 'label', 1)
    rows = [json.loads(line) for line in (run_dir/'retrieval/runs.jsonl').read_text().splitlines()]
    unique = {(row['sample_id'], row['method']): row for row in rows if row['repeat'] == 0}
    groups = defaultdict(list)
    for row in unique.values():
        if row['method'] == 'spec_k4':
            groups[(row.get('target_context_tokens'), row.get('target_dependency_distance'))].append(row)
    acceptance_chart, accounting = [], []
    for (length, distance), values in sorted(groups.items()):
        proposed = sum(row['proposed_tokens'] for row in values)
        accepted = sum(row['accepted_tokens'] for row in values)
        item = {'label': f'{length} tokens / evidence {distance}', 'acceptance': accepted/proposed if proposed else 0,
                'proposed': proposed, 'accepted': accepted, 'examples': len(values),
                'exact_retrieval_accuracy': float(np.mean([row['retrieval_exact_match'] for row in values]))}
        acceptance_chart.append(item)
        accounting.append(item)
    bar_chart(run_dir/'acceptance.svg', acceptance_chart, 'Observed draft acceptance by retrieval cell (k=4)', 'acceptance', 'label')
    (run_dir/'acceptance-by-cell.json').write_text(json.dumps(accounting, indent=2)+'\n')
    profiles = []
    for name in suites:
        path = run_dir/name/'profiles.jsonl'
        if path.exists():
            profiles.extend({'suite':name, **json.loads(line)} for line in path.read_text().splitlines())
    (run_dir/'profile-summary.json').write_text(json.dumps(profiles, indent=2)+'\n')
    lines += ['![Actual proposal acceptance](acceptance.svg)', '',
              'GPU-event forward timings are in profile-summary.json. Profiling runs are separate',
              'from the timed benchmark; profile_over_timed_mean records observed overhead/noise.', '']
    reduced = run_dir/'bfloat16-status.txt'
    if reduced.exists():
        lines += ['BF16 validity check: '+reduced.read_text().strip(), '']
    (run_dir/'report.md').write_text('\n'.join(lines))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    print(report(**vars(parser.parse_args())))


if __name__ == '__main__':
    main()
