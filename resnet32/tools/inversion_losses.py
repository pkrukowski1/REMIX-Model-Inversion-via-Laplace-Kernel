# -*-coding:utf8-*-
"""Losses of PMI's layer-wise inversion, read from the SLURM logs of scripts/cov_ablation_10_task.sh (the lines
ClassWiseContrastiveInversion.inversion prints at the first and at the last step of every block and of every
full-model tuning batch): feature-matching MSE, BatchNorm statistics loss and the KL input loss of the blocks.
Works for every run, the ones made before continual_runner/dream_init.py included, and for the logs of running
jobs (only generations that have ended are used; --tasks 1 compares the first one across runs at any stage).

  python3 tools/inversion_losses.py --logs "$BASE_PATH/logs/*.out" --tags pmi pmi-init-diag pmi-init-lcm --tasks 1

Prints, per run directory name (mean +- std over seeds; per seed, the mean over the generations of all tasks):
  tune MSE / stat   at the end of the full-model tuning (the dreams themselves)
  img MSE           block 0 at its last step (the images against the optimised input of block 1)
  top MSE 0 -> end  the last block (target: the sampled features), at the first and the last step
  blocks MSE / KL   mean over the other blocks at their last step: MSE and KL input loss
and writes every record to --out (csv)."""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

HEADER = re.compile(r'^\[\w+ \d+/\d+\] dataset=\S+ variant=\S+ hparam=\S+ seed=(\d+) -> (\S+)')
STEP = re.compile(r'^finish training step: (\d+)')
LOSS = re.compile(r'^mse loss: (\S+) smooth loss: \S+ stat loss: (\S+) lcm nll: \S+ total loss: \S+(?: input loss: (\S+))?')


def parse(path):
    """Run directory, seed and one record per block / tuning batch of the generations that ended in a log (None if
    the log has no run header). Task t = the dreams made before training task t."""
    run, seed, recs, done = None, None, [], set()
    task, call, stage, index, n_blocks, step, unit = 0, -1, None, 0, 0, 0, None
    with open(path, errors='replace') as fr:
        for line in fr:
            line = line.strip()
            if run is None:
                m = HEADER.match(line)
                if m:
                    seed, run = int(m.group(1)), m.group(2)
                continue
            if line.startswith('start generation time:'):
                task += 1
            elif line.startswith('end generation time:'):
                done.add(task)
            elif line.startswith('total blocks:'):
                call, stage, n_blocks = call + 1, 'block', int(line.split(':')[1])
                index = n_blocks
            elif line.startswith('model inversion on full model'):
                stage, index = 'tune', -1
            elif STEP.match(line):
                step = int(STEP.match(line).group(1))
                if step == 0 and stage is not None:
                    index += -1 if stage == 'block' else 1
                    unit = {'task': task, 'call': call, 'stage': stage, 'index': index, 'n_blocks': n_blocks}
                    recs.append(unit)
            elif LOSS.match(line) and unit is not None:
                mse, stat, inp = LOSS.match(line).groups()
                vals = {'mse': float(mse), 'stat': float(stat), 'in': float(inp) if inp is not None else float('nan')}
                if step == 0:
                    unit.update({k + '0': v for k, v in vals.items()})
                unit.update(vals, last_step=step)
    if run is None:
        return None
    recs = [r for r in recs if r.get('last_step', 0) > 0 and r['task'] in done]
    return os.path.basename(os.path.dirname(run.rstrip('/'))), seed, recs


def summary(recs):
    """Per-seed numbers: means over all generations."""
    def mean(key, keep):
        vals = [r[key] for r in recs if keep(r) and np.isfinite(r.get(key, np.nan))]
        return float(np.mean(vals)) if vals else float('nan')
    top = lambda r: r['stage'] == 'block' and r['index'] == r['n_blocks'] - 1
    mid = lambda r: r['stage'] == 'block' and 0 < r['index'] < r['n_blocks'] - 1
    return {'tune MSE': mean('mse', lambda r: r['stage'] == 'tune'),
            'tune stat': mean('stat', lambda r: r['stage'] == 'tune'),
            'img MSE': mean('mse', lambda r: r['stage'] == 'block' and r['index'] == 0),
            'top MSE 0': mean('mse0', top), 'top MSE': mean('mse', top),
            'blocks MSE': mean('mse', mid), 'blocks KL': mean('in', mid),
            'tasks': len({r['task'] for r in recs})}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', nargs='+', required=True, help='SLURM log files or glob patterns')
    parser.add_argument('--tags', nargs='*', default=None, help='run directory names to report (default: all)')
    parser.add_argument('--seeds', nargs='*', type=int, default=None)
    parser.add_argument('--tasks', nargs='*', type=int, default=None,
                        help='generations to use (1 = the dreams made before task 1); default: all that ended')
    parser.add_argument('--per_task', action='store_true', help='also the tuning MSE per task')
    parser.add_argument('--out', default='inversion_losses.csv')
    args = parser.parse_args()
    paths = sorted({p for pattern in args.logs for p in (glob.glob(pattern) or [pattern]) if os.path.isfile(p)})
    best = {}   # (tag, seed) -> (records, path): the log with the most records (resubmissions)
    for path in paths:
        parsed = parse(path)
        if parsed is None:
            continue
        tag, seed, recs = parsed
        recs = [r for r in recs if not args.tasks or r['task'] in args.tasks]
        if not recs or (args.tags and tag not in args.tags) or (args.seeds and seed not in args.seeds):
            continue
        if (tag, seed) not in best or len(recs) > len(best[(tag, seed)][0]):
            best[(tag, seed)] = (recs, path)
    if not best:
        raise SystemExit('No inversion losses found in {} log files'.format(len(paths)))
    with open(args.out, 'w', newline='') as fw:
        keys = ['tag', 'seed', 'task', 'call', 'stage', 'index', 'mse0', 'mse', 'stat0', 'stat', 'in0', 'in', 'last_step']
        writer = csv.DictWriter(fw, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for (tag, seed), (recs, _) in sorted(best.items()):
            writer.writerows(dict(r, tag=tag, seed=seed) for r in recs)
    order = args.tags or sorted({t for t, _ in best})
    cols = ['tune MSE', 'tune stat', 'img MSE', 'top MSE 0', 'top MSE', 'blocks MSE', 'blocks KL']
    print('| run | seeds | tasks | ' + ' | '.join(cols) + ' |')
    print('|---' * (len(cols) + 3) + '|')
    for tag in order:
        per_seed = {s: summary(best[(t, s)][0]) for t, s in best if t == tag}
        if not per_seed:
            continue
        cells = []
        for c in cols:
            v = np.array([per_seed[s][c] for s in sorted(per_seed)])
            cells.append('{:.4g} ± {:.2g}'.format(v.mean(), v.std(ddof=1)) if len(v) > 1 else '{:.4g}'.format(v[0]))
        tasks = sorted({per_seed[s]['tasks'] for s in per_seed})
        print('| {} | {} | {} | {} |'.format(tag, ' '.join(map(str, sorted(per_seed))), '/'.join(map(str, tasks)),
                                           ' | '.join(cells)))
    if args.per_task:
        print('\ntune MSE at the end, per task (mean over seeds)')
        for tag in order:
            by_task = defaultdict(list)
            for (t, s), (recs, _) in best.items():
                if t != tag:
                    continue
                per = defaultdict(list)
                for r in recs:
                    if r['stage'] == 'tune':
                        per[r['task']].append(r['mse'])
                for k, v in per.items():
                    by_task[k].append(np.mean(v))
            if by_task:
                print('{:>16}: '.format(tag) + ' '.join('{:.4g}'.format(np.mean(by_task[k])) for k in sorted(by_task)))
    print('\nrecords: {} ({} runs from {} log files)'.format(args.out, len(best), len(paths)))


if __name__ == '__main__':
    main()
