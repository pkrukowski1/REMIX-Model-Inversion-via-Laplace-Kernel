# -*-coding:utf8-*-
"""Does the covariance ablation reproduce the paper's runs? Final and average incremental accuracy per seed
for the paper's REMIX runs (cifar_10x10/lcm_alpha_<a>_seed_<s>) and the ablation's PMI, diagonal and REMIX runs.
  python tools/compare_paper_runs.py
"""
import argparse
import glob
import os
import pickle
import re

import numpy as np

ROOT = '/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning'


def accuracy(run_dir):
    with open(os.path.join(run_dir, 'accs.pkl'), 'rb') as fr:
        steps = [float(np.mean(a)) for a in pickle.load(fr)]
    return steps[-1], float(np.mean(steps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--paper_root', default=os.path.join(ROOT, 'cifar_10x10'))
    parser.add_argument('--ablation_root', default=os.path.join(ROOT, 'cov_ablation', 'cifar100_10task'))
    parser.add_argument('--tags', nargs='+', default=['pmi', 'diag_a0.5', 'lcm_a0.5'])
    args = parser.parse_args()

    rows = []
    for run_dir in sorted(glob.glob(os.path.join(args.paper_root, '*'))):
        m = re.match(r'(.+)_seed_(\d+)$', os.path.basename(run_dir))
        if m and os.path.exists(os.path.join(run_dir, 'accs.pkl')):
            rows.append(('paper: ' + m.group(1), int(m.group(2))) + accuracy(run_dir))
    for tag in args.tags:
        for run_dir in sorted(glob.glob(os.path.join(args.ablation_root, tag, 'seed_*'))):
            if os.path.exists(os.path.join(run_dir, 'accs.pkl')):
                rows.append(('ablation: ' + tag, int(run_dir.rsplit('_', 1)[1])) + accuracy(run_dir))
    if not rows:
        raise SystemExit('No finished runs found')
    print('{:<36s} {:>4s} {:>8s} {:>8s}'.format('runs', 'seed', 'final', 'avg inc'))
    for name, seed, final, avg in rows:
        print('{:<36s} {:>4d} {:>8.2f} {:>8.2f}'.format(name, seed, final, avg))
    print('\nMean over seeds:')
    for name in dict.fromkeys(r[0] for r in rows):
        sel = [r for r in rows if r[0] == name]
        print('  {:<34s} seeds {:<12s} final {:.2f} ± {:.2f}   avg inc {:.2f} ± {:.2f}'.format(
            name, ','.join(str(r[1]) for r in sel), np.mean([r[2] for r in sel]),
            np.std([r[2] for r in sel], ddof=1) if len(sel) > 1 else 0.0,
            np.mean([r[3] for r in sel]), np.std([r[3] for r in sel], ddof=1) if len(sel) > 1 else 0.0))


if __name__ == '__main__':
    main()
