# -*-coding:utf8-*-
# Summary of the MoE-Adapter rebuttal runs (scripts/moe_adapter/rebuttal_array.sh): mean ± std over seeds and
# paired REMIX - PMI differences (same seed = same class order) with t-test, 95% CI and wins. A method with the full first
# layer (suffix _full, FIRST=full) is compared with PMI with the same first layer (pmi_full), and pmi_full with PMI.
# By default each method's mean uses all its finished seeds, while the paired difference uses only the seeds that
# both methods finished. --paired_only restricts every method to the seeds that both PMI and REMIX finished, so the
# means and the paired statistics come from the same runs; --per_seed adds the per-seed values.
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

try:
    from scipy import stats
except ImportError:  # p-values and confidence intervals are skipped without scipy
    stats = None

ORDER = ['pmi', 'pmi_init_diag', 'pmi_init_lcm', 'pmi_init_lcm_k4', 'pmi_init_lcm_k4_noise', 'pmi_init_lcm_k4_noiseall',
         'pmi_init_diag_noise', 'pmi_init_lcm_noise', 'pmi_init_diag_pca',
         'pmi_init_lcm_pca', 'pmi_init_diag_pca_noise', 'pmi_init_lcm_pca_noise', 'pmi_init_diag_noiseall',
         'pmi_init_lcm_noiseall', 'pmi_init_diag_pca_noiseall', 'pmi_init_lcm_pca_noiseall', 'pmi_init_diag_real', 'pmi_init_lcm_real', 'pmi_init_diag_map',
         'pmi_init_lcm_map', 'pmi_init_diag_map_real', 'pmi_init_lcm_map_real', 'pmi_full',
         'pmi_init_diag_full', 'pmi_init_lcm_full', 'pmi_init_diag_full_real', 'pmi_init_lcm_full_real', 'remix',
         'remix_full', 'real_replay', 'real_replay_fresh', 'joint']
NAMES = {'pmi': 'PMI + MoE-Adapter', 'remix': 'REMIX + MoE-Adapter', 'real_replay': 'upper bound: real replay',
         'pmi_init_lcm': 'PMI + LCM start + MoE-Adapter', 'pmi_init_diag': 'PMI + diagonal start + MoE-Adapter',
         'real_replay_fresh': 'upper bound: real replay, redrawn every task', 'joint': 'upper bound: joint training',
         'pmi_init_lcm_real': 'PMI + LCM start + channel KL + MoE-Adapter',
         'pmi_init_diag_real': 'PMI + diagonal start + channel KL + MoE-Adapter',
         'pmi_init_lcm_map': 'PMI + LCM start (map too) + MoE-Adapter',
         'pmi_init_diag_map': 'PMI + diagonal start (map too) + MoE-Adapter',
         'pmi_init_lcm_map_real': 'PMI + LCM start (map too) + channel KL + MoE-Adapter',
         'pmi_init_diag_map_real': 'PMI + diagonal start (map too) + channel KL + MoE-Adapter',
         'pmi_full': 'PMI, map at 14×14 + MoE-Adapter', 'remix_full': 'REMIX, map at 14×14 + MoE-Adapter',
         'pmi_init_lcm_full': 'PMI, map at 14×14 + LCM start (map too) + MoE-Adapter',
         'pmi_init_diag_full': 'PMI, map at 14×14 + diagonal start (map too) + MoE-Adapter',
         'pmi_init_lcm_full_real': 'PMI, map at 14×14 + LCM start (map too) + channel KL + MoE-Adapter',
         'pmi_init_diag_full_real': 'PMI, map at 14×14 + diagonal start (map too) + channel KL + MoE-Adapter'}
METRICS = (('avg_acc', 'Avg'), ('last_acc', 'Last'))


def describe(method):
    """A readable name for a PMI variant without its own entry in NAMES (suffixes in the scripts' order)."""
    m = re.match(r'^(pmi|remix)(?:_init_(lcm|diag))?((?:_full|_map|_k\d|_frob|_pca|_noiseall|_noise|_real)*)$', method)
    if not m:
        return method
    base, start, mods = m.group(1), m.group(2), m.group(3)
    text = 'PMI' if base == 'pmi' else 'REMIX'
    if '_full' in mods:
        text += ', map at 14×14'
    if start:
        text += ' + {} start{}'.format('LCM' if start == 'lcm' else 'diagonal',
                                      ' (map too)' if '_full' in mods or '_map' in mods else '')
    chains = re.search(r'_k(\d)', mods)
    if chains:
        text += ' ({} chains, Frobenius)'.format(chains.group(1))
    elif '_frob' in mods:
        text += ' (Frobenius fit)'
    if '_pca' in mods:
        text += ' in the PCA basis'
    if '_noiseall' in mods:
        text += ', the whole inversion (the map too) in its noise'
    elif '_noise' in mods:
        text += ', inverted in its noise'
    if '_real' in mods:
        text += ' + channel KL'
    return text + ' + MoE-Adapter'


def method_of(tag):
    return re.sub(r'^remix_a[^_]*', 'remix', tag)   # remix_a<alpha>[_full]


def ref_of(method):
    """The PMI run a method is compared with: PMI with the same first layer; pmi_full with PMI."""
    if method == 'pmi':
        return None
    return 'pmi_full' if '_full' in method and method != 'pmi_full' else 'pmi'


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def paired(a, b, key):
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    d = np.array([a[s][key] - b[s][key] for s in seeds])
    out = {'n': len(seeds), 'mean': float(d.mean()), 'std': float(d.std(ddof=1)) if len(d) > 1 else 0.0,
           'wins': int((d > 0).sum()), 'p': float('nan'), 'ci_lo': float('nan'), 'ci_hi': float('nan'),
           'order_mismatch': sum(a[s].get('class_order') != b[s].get('class_order') for s in seeds)}
    if stats is not None and len(d) > 1 and d.std() > 0:
        out['p'] = float(stats.ttest_rel([a[s][key] for s in seeds], [b[s][key] for s in seeds]).pvalue)
        half = float(stats.t.ppf(0.975, len(d) - 1)) * out['std'] / np.sqrt(len(d))
        out['ci_lo'], out['ci_hi'] = out['mean'] - half, out['mean'] + half
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP/moe_adapter/rebuttal')
    parser.add_argument('--out', default='rebuttal_summary')
    parser.add_argument('--paired_only', action='store_true',
                        help='use only the seeds that both PMI and REMIX finished, for every method of a setting')
    parser.add_argument('--per_seed', action='store_true', help='also list the per-seed values of PMI and REMIX')
    args = parser.parse_args()

    runs = defaultdict(dict)          # (setting, method) -> seed -> results.json
    tags = {}
    unfinished = defaultdict(int)
    for seed_dir in sorted(glob.glob(os.path.join(args.root, '*', '*', 'seed_*'))):
        setting = os.path.basename(os.path.dirname(os.path.dirname(seed_dir)))
        tag = os.path.basename(os.path.dirname(seed_dir))
        method = method_of(tag)
        result_file = os.path.join(seed_dir, 'results.json')
        if not os.path.exists(result_file):
            unfinished[(setting, method)] += 1
            continue
        with open(result_file) as fr:
            res = json.load(fr)
        if (setting, method) in tags and tags[(setting, method)] != tag:
            raise SystemExit('Two configurations of {} in {}: {} and {}'.format(method, setting, tags[(setting, method)], tag))
        tags[(setting, method)] = tag
        runs[(setting, method)][int(res['seed'])] = res
    if not runs:
        raise SystemExit('No finished runs under {}'.format(args.root))

    notes = []
    for setting in sorted({s for s, _ in runs}):
        pmi_seeds, remix_seeds = set(runs.get((setting, 'pmi'), {})), set(runs.get((setting, 'remix'), {}))
        if not (args.paired_only and pmi_seeds and remix_seeds):
            continue
        common = pmi_seeds & remix_seeds
        notes.append('{}: paired seeds {}; dropped PMI-only seeds [{}], REMIX-only seeds [{}]'.format(
            setting, ' '.join(map(str, sorted(common))), ' '.join(map(str, sorted(pmi_seeds - common))),
            ' '.join(map(str, sorted(remix_seeds - common)))))
        for key in [k for k in runs if k[0] == setting]:
            runs[key] = {s: r for s, r in runs[key].items() if s in common}
            if not runs[key]:
                del runs[key]

    rows, lines = [], []
    lines += ['| Setting | Tasks | Method | Seeds | Avg acc. | Last acc. | Δ Avg vs PMI | Δ Last vs PMI | Time (h) |',
              '|---|---|---|---|---|---|---|---|---|']
    full_refs = False
    all_wins = {key: [0, 0] for key, _ in METRICS}
    warnings = []
    for setting in sorted({s for s, _ in runs}):
        methods = sorted({m for s, m in runs if s == setting},
                         key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))
        for method in methods:
            pmi = runs.get((setting, ref_of(method))) if ref_of(method) else None
            full_refs = full_refs or ref_of(method) == 'pmi_full'
            res = runs[(setting, method)]
            seeds = sorted(res)
            row = {'setting': setting, 'method': method, 'tag': tags[(setting, method)], 'reference': ref_of(method) or '',
                   'n_seeds': len(seeds),
                   'seeds': ' '.join(map(str, seeds)), 'unfinished': unfinished[(setting, method)],
                   'nb_tasks': res[seeds[0]].get('nb_tasks'),
                   'alpha_frob': res[seeds[0]].get('alpha_frob')}
            hours = [res[s]['total_time_sec'] / 3600.0 for s in seeds if 'total_time_sec' in res[s]]
            row['hours'] = float(np.mean(hours)) if hours else float('nan')
            pmi_hours = [pmi[s]['total_time_sec'] / 3600.0 for s in seeds
                         if pmi is not None and s in pmi and 'total_time_sec' in pmi[s]]
            row['hours_vs_pmi'] = (row['hours'] / float(np.mean(pmi_hours))
                                   if pmi_hours else float('nan'))
            for key, _ in METRICS:
                row[key + '_mean'], row[key + '_std'] = mean_std([res[s][key] for s in seeds])
                cmp_ = paired(res, pmi, key) if pmi is not None else None
                for k in ('mean', 'std', 'p', 'ci_lo', 'ci_hi', 'wins', 'n'):
                    row['d_{}_{}'.format(key, k)] = cmp_[k] if cmp_ else float('nan')
                if cmp_ and cmp_['order_mismatch'] and key == METRICS[0][0]:
                    warnings.append('{} {}: {} paired seed(s) with a different class order than {}'.format(
                        setting, method, cmp_['order_mismatch'], ref_of(method)))
                if cmp_ and method == 'remix':
                    all_wins[key][0] += cmp_['wins']
                    all_wins[key][1] += cmp_['n']
            rows.append(row)

            def delta(key):
                if np.isnan(row['d_{}_mean'.format(key)]):
                    return '–'
                p, lo, hi = (row['d_{}_{}'.format(key, k)] for k in ('p', 'ci_lo', 'ci_hi'))
                text = '{:+.2f} ± {:.2f}'.format(row['d_{}_mean'.format(key)], row['d_{}_std'.format(key)])
                if not np.isnan(p):
                    text += ' [{:+.2f}, {:+.2f}], p{}'.format(lo, hi, '<0.001' if p < 0.001 else '={:.3f}'.format(p))
                return text + ', {}/{}'.format(row['d_{}_wins'.format(key)], row['d_{}_n'.format(key)])

            hours = '–' if np.isnan(row['hours']) else '{:.2f}'.format(row['hours'])
            if not np.isnan(row['hours_vs_pmi']):
                hours += ' (×{:.2f})'.format(row['hours_vs_pmi'])
            lines.append('| {} | {} | {} | {}{} | {:.2f} ± {:.2f} | {:.2f} ± {:.2f} | {} | {} | {} |'.format(
                setting, row['nb_tasks'], NAMES.get(method) or describe(method), row['n_seeds'],
                ' (+{} unfinished)'.format(row['unfinished']) if row['unfinished'] else '',
                row['avg_acc_mean'], row['avg_acc_std'], row['last_acc_mean'], row['last_acc_std'],
                delta('avg_acc'), delta('last_acc'), hours))

    lines += ['', 'Mean ± std over seeds. Δ = paired method − PMI difference on the same seeds, '
                  'which share the class order: mean ± std [95% CI], two-sided paired t-test p, wins/n. '
                  'Time = wall-clock of the whole run, mean over seeds (× = relative to PMI on the same seeds).']
    if full_refs:
        lines.append('Methods with the map at 14×14 (FIRST=full) are compared with PMI with the same first layer '
                     '(pmi_full), and pmi_full with PMI.')
    if all_wins['avg_acc'][1]:
        lines.append('REMIX above PMI: Avg in {}/{} paired runs, Last in {}/{}.'.format(
            *all_wins['avg_acc'], *all_wins['last_acc']))
    if args.paired_only:
        lines.append('Paired seeds only: every mean uses the same seeds as the paired differences.')
        lines += ['  ' + n for n in notes]
    lines += ['Warning: ' + w for w in warnings]
    if args.per_seed:
        lines += ['', '| Setting | Seed | PMI Avg | REMIX Avg | PMI Last | REMIX Last |', '|---|---|---|---|---|---|']
        for setting in sorted({s for s, _ in runs}):
            pmi, remix = runs.get((setting, 'pmi'), {}), runs.get((setting, 'remix'), {})
            for seed in sorted(set(pmi) | set(remix)):
                cell = lambda r, k: '{:.2f}'.format(r[seed][k]) if seed in r else '–'
                lines.append('| {} | {} | {} | {} | {} | {} |'.format(
                    setting, seed, cell(pmi, 'avg_acc'), cell(remix, 'avg_acc'), cell(pmi, 'last_acc'), cell(remix, 'last_acc')))
    text = '\n'.join(lines)
    with open(args.out + '.md', 'w') as fw:
        fw.write(text + '\n')
    with open(args.out + '.csv', 'w', newline='') as fw:
        writer = csv.DictWriter(fw, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(text)
    print('\nWrote {0}.md and {0}.csv'.format(args.out))


if __name__ == '__main__':
    main()
