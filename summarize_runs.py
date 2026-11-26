# -*-coding:utf8-*-
"""Every run so far, with the value of each seed: the ResNet-32 runs (accs.pkl) and the CLIP runs (results.json) laid
out as <root>/<setting>/<method>/seed_<seed>/. Per setting, one table per metric: a column per seed, mean ± std over
the finished seeds and the paired difference with PMI (same seeds; wins/n). Run from anywhere:

  python3 summarize_runs.py                          # all result folders below
  python3 summarize_runs.py --only "order1993|lcm"   # settings or methods matching a regular expression

Final = accuracy on all classes seen after the last task (ResNet: Table 1's number; CLIP: 'Last'); Avg = average
incremental accuracy (CLIP: 'Avg'). In the tables '…' is a run that has started but has no result yet."""
import argparse
import csv
import glob
import json
import os
import pickle
import re
from collections import defaultdict

import numpy as np

BASE = '/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning'
ROOTS = [BASE + '/cov_ablation', BASE + '/CLIP/moe_adapter/rebuttal', BASE + '/CLIP/codaprompt',
         BASE + '/CLIP/codaprompt_official', BASE + '/CLIP/vpt']
VARIANT = re.compile(r'(_prefix|_token|_mask|_sep|_in21k|_full|_map|_k\d|_frob|_pca|_noiseall|_noise|_real).*$')   # suffixes of the variants


def variant(name, masks=True):
    m = VARIANT.search(name)
    return (m.group(0) if m else '') if masks else re.sub(r'_(mask|sep)', '', m.group(0) if m else '')


def reference(name, methods):
    """The PMI run a method is compared with: PMI of the same variant (without _map, _k<chains>, _frob, _pca, _noise, _noiseall and _real: no fitted Gaussian);
    PMI with the full first layer (_full) against PMI with its growth; for a method without replay (no mask suffix),
    the only PMI with its prompts and backbone."""
    ref = 'pmi' + re.sub(r'_(map|k\d|frob|pca|noiseall|noise|real)', '', variant(name))
    if ref == name and '_full' in name:
        grow = name.replace('_full', '')
        return grow if grow in methods else name
    same = [m for m in methods if m == 'pmi' + variant(m) and '_full' not in m and variant(m, False) == variant(name, False)]
    return ref if ref in methods or len(same) != 1 else same[0]
METRICS = (('final', 'Final accuracy'), ('avg', 'Average incremental accuracy'))


def load(seed_dir):
    """{'final', 'avg'} of a finished run, None for a started one, False for a folder that is not a run."""
    if os.path.exists(os.path.join(seed_dir, 'results.json')):
        with open(os.path.join(seed_dir, 'results.json')) as fr:
            res = json.load(fr)
        return {'final': res.get('last_acc'), 'avg': res.get('avg_acc')}
    if os.path.exists(os.path.join(seed_dir, 'accs.pkl')):
        with open(os.path.join(seed_dir, 'accs.pkl'), 'rb') as fr:
            steps = [float(np.mean(a)) for a in pickle.load(fr)]
        return {'final': steps[-1], 'avg': float(np.mean(steps))}
    return None if os.path.exists(os.path.join(seed_dir, 'run_info.txt')) else False


def cell(value):
    return '…' if value is None else ('–' if value is False else '{:.2f}'.format(value))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots', nargs='+', default=ROOTS)
    parser.add_argument('--only', default='', help='regular expression on <setting>/<method>')
    parser.add_argument('--out', default='runs_per_seed', help='writes <out>.md and <out>.csv')
    args = parser.parse_args()

    runs = defaultdict(lambda: defaultdict(dict))   # (root, setting) -> method -> seed -> result or None
    for root in args.roots:
        for seed_dir in glob.glob(os.path.join(root, '*', '*', 'seed_*')):
            m = re.search(r'seed_(\d+)$', seed_dir)
            setting, method = seed_dir.split(os.sep)[-3:-1]
            if not m or (args.only and not re.search(args.only, setting + '/' + method)):
                continue
            res = load(seed_dir)
            if res is not False:
                runs[(root, setting)][method][int(m.group(1))] = res
    if not runs:
        raise SystemExit('No runs under ' + ' '.join(args.roots))

    lines, rows, done, started = [], [], 0, 0
    for root, setting in sorted(runs, key=lambda k: (args.roots.index(k[0]), k[1])):
        methods = runs[(root, setting)]
        seeds = sorted({s for by_seed in methods.values() for s in by_seed})
        order = sorted(methods, key=lambda name: (name != reference(name, methods), name))
        lines += ['## {} ({})'.format(setting, os.path.relpath(root, BASE) if root.startswith(BASE) else root), '']
        for key, title in METRICS:
            lines += [title, '',
                      '| Method | ' + ' | '.join(map(str, seeds)) + ' | Mean ± std | Δ vs PMI (wins/n) |',
                      '|---' * (len(seeds) + 3) + '|']
            for name in order:
                by_seed = methods[name]
                vals = {s: r[key] for s, r in by_seed.items() if r is not None and r[key] is not None}
                v = np.array([vals[s] for s in sorted(vals)])
                stat = ('–' if not len(v) else '{:.2f}'.format(v[0]) if len(v) == 1
                        else '{:.2f} ± {:.2f}'.format(v.mean(), v.std(ddof=1)))
                pmi = methods.get(reference(name, methods), {})
                common = [s for s in sorted(vals) if pmi.get(s) is not None and pmi[s][key] is not None]
                delta = ''
                if name != reference(name, methods) and common:
                    d = np.array([vals[s] - pmi[s][key] for s in common])
                    delta = '{:+.2f} ({}/{})'.format(d.mean(), int((d > 0).sum()), len(d))
                cells = [cell(vals[s]) if s in vals else cell(None if s in by_seed else False) for s in seeds]
                lines.append('| {} | {} | {} | {} |'.format(name, ' | '.join(cells), stat, delta))
            lines.append('')
        for name, by_seed in methods.items():
            for s, r in sorted(by_seed.items()):
                rows.append({'root': root, 'setting': setting, 'method': name, 'seed': s,
                             'final': '' if r is None else round(r['final'], 4),
                             'avg': '' if r is None else round(r['avg'], 4),
                             'status': 'started' if r is None else 'finished'})
                done, started = done + (r is not None), started + (r is None)
    lines.append('{} finished runs, {} started without a result yet. Final = accuracy on all classes after the last '
                 'task (CLIP: Last), Avg = average incremental accuracy; Δ = paired difference with PMI of the same '
                 'variant (suffix _prefix, _sep, _full, ...; a method with _map, _k<chains>, _frob, _pca, _noise, _noiseall or _real against PMI without them; PMI with _full '
                 'against PMI) on the seeds both finished.'.format(done, started))
    text = '\n'.join(lines)
    print(text)
    with open(args.out + '.md', 'w') as fw:
        fw.write(text + '\n')
    with open(args.out + '.csv', 'w', newline='') as fw:
        writer = csv.DictWriter(fw, fieldnames=['root', 'setting', 'method', 'seed', 'final', 'avg', 'status'])
        writer.writeheader()
        writer.writerows(rows)
    print('\nWrote {0}.md and {0}.csv'.format(args.out))


if __name__ == '__main__':
    main()
