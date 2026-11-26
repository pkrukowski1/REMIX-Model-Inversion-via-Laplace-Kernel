# -*-coding:utf8-*-
"""Diversity of the dreams of every run with LOG_DREAMS=1 (dream_stats.jsonl, continual_runner/dream_targets.py),
averaged over tasks, then mean (± sd) over seeds.

  python tools/collect_dream_stats.py --root <BASE_PATH> [--out dream_stats_summary]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

COLUMNS = [('bn_dream_abs_corr', 'BN: dreams abs. corr.'), ('bn_target_abs_corr', 'BN: REMIX target abs. corr.'),
           ('bn_dream_logdet', 'BN: dreams log det R / C'), ('bn_var_ratio', 'BN: dream var / running var'),
           ('pen_dream_abs_corr', 'pen.: dreams abs. corr.'), ('pen_target_abs_corr', 'pen.: targets abs. corr.'),
           ('pen_real_abs_corr', 'pen.: real abs. corr.'), ('pen_dream_cos', 'pen.: dreams cos'),
           ('pen_real_cos', 'pen.: real cos')]


def fmt(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return '–'
    return '{:.3f}'.format(v.mean()) if len(v) == 1 else '{:.3f} ± {:.3f}'.format(v.mean(), v.std(ddof=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--out', default='dream_stats_summary')
    args = parser.parse_args()
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(args.root, '*', '*', 'seed_*', 'dream_stats.jsonl'))):
        seed_dir = os.path.dirname(path)
        key = (os.path.basename(os.path.dirname(os.path.dirname(seed_dir))), os.path.basename(os.path.dirname(seed_dir)))
        with open(path) as fr:
            records = [json.loads(line) for line in fr if line.strip()]
        if records:
            runs[key][int(re.sub(r'\D', '', os.path.basename(seed_dir)))] = records
    if not runs:
        raise SystemExit('No dream_stats.jsonl under {} (submit with LOG_DREAMS=1)'.format(args.root))
    lines = ['| Setting | Variant | Seeds | Tasks | ' + ' | '.join(name for _, name in COLUMNS) + ' |',
             '|---' * (4 + len(COLUMNS)) + '|']
    for (setting, tag), by_seed in sorted(runs.items()):
        cells = []
        for key, _ in COLUMNS:
            per_seed = [np.mean([r[key] for r in recs if key in r]) if any(key in r for r in recs) else None
                        for recs in by_seed.values()]
            cells.append(fmt(per_seed))
        tasks = sorted({r['task'] for recs in by_seed.values() for r in recs})
        lines.append('| {} | {} | {} | {} | {} |'.format(setting, tag, ' '.join(map(str, sorted(by_seed))),
                                                         '{}-{}'.format(tasks[0], tasks[-1]), ' | '.join(cells)))
    note = ('\nDreams of every task under the teacher that generated them, averaged over tasks (and BatchNorm inputs or '
            'classes), then mean ± sd over seeds. BN: per BatchNorm input, pixels as rows; abs. corr. = mean absolute '
            'off-diagonal correlation; log det R / C = log-determinant of the correlation per channel (0: uncorrelated, '
            'more negative: fewer effective dimensions). pen.: penultimate features within each class; real = the '
            "class's real images under the teacher of the task that introduced it; cos = mean pairwise cosine similarity "
            '(1: identical).')
    text = '\n'.join(lines) + '\n' + note
    with open(args.out + '.md', 'w') as fw:
        fw.write(text + '\n')
    print(text)
    print('\nWrote {}.md'.format(args.out))


if __name__ == '__main__':
    main()
