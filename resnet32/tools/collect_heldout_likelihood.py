import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

FAMILIES = {
    'channel': ['diag', 'lcm', 'lcm_fixed', 'lcm_perm', 'lowrank', 'blockdiag', 'sparse', 'shrinkage', 'full',
                'mlcm_s2', 'mlcm_s4', 'mlcm_i2', 'mlcm_i4'],
    'flat': ['diag', 'lcm', 'lcm_fixed', 'lcm_perm', 'lowrank', 'blockdiag', 'shrinkage',
             'mlcm_s1', 'mlcm_s2', 'mlcm_s4', 'mlcm_i2', 'mlcm_i4'],
}
REFERENCE = {'channel': 'full', 'flat': 'shrinkage'}   # dense model: "% of dense gain"
NAMES = {'diag': 'diagonal', 'lcm': 'LCM (REMIX)', 'lcm_fixed': 'LCM, coordinates fixed',
         'lcm_perm': 'LCM, learned coordinates permuted', 'lowrank': 'low-rank + diag', 'blockdiag': 'block-diagonal',
         'sparse': 'sparse precision', 'shrinkage': 'dense + shrinkage', 'full': 'dense',
         'mlcm_s1': 'LCM, dense ML fit', 'mlcm_s2': '2 chains, shared ordering', 'mlcm_s4': '4 chains, shared ordering',
         'mlcm_i2': '2 chains, own orderings', 'mlcm_i4': '4 chains, own orderings'}
HPARAM_NAME = {'lowrank': 'rank', 'blockdiag': 'block', 'sparse': 'edges/C', 'shrinkage': 'shrinkage'}
PAIR_TYPES = ('same channel, neighbouring pixels', 'same channel, distant pixels', 'same pixel, other channels',
              'other channel and pixel')


def load(root):
    parts = defaultdict(dict)   # mode -> seed -> part -> results
    for path in sorted(glob.glob(os.path.join(root, 'parts', 'seed_*.json'))):
        with open(path) as fr:
            d = json.load(fr)
        parts[d['mode']].setdefault(int(d['seed']), {})[d['part']] = d['results']
    return parts


def scores(by_part, mode, split):
    """{config: {group: LL/dim}} of one seed; flat groups are the stages plus their mean ('all')."""
    if mode == 'channel':
        return {c: dict(r[split]) for c, r in by_part['channel'].items()}
    stages = sorted(by_part)
    out = {}
    for c in by_part[stages[0]]:
        if not all(c in by_part[st] for st in stages):
            continue
        out[c] = {st: by_part[st][c][split] for st in stages}
        out[c]['all'] = float(np.mean([out[c][st] for st in stages]))
    return out


def mean_std(values):
    values = [v for v in values if not np.isnan(v)]
    if not values:
        return '–'
    return '{:.1f} ± {:.1f}'.format(np.mean(values), np.std(values, ddof=1) if len(values) > 1 else 0.0)


def pct(num, den):
    return 100.0 * num / den if den else float('nan')


def pair_lines(mode, by_seed, chosen, meta, seeds):
    """Strong test correlations (|r| >= 0.3) each model reproduces, from the 'pairs' counts of the part files."""
    families = [f for f in FAMILIES[mode] if f in chosen and f != 'diag']
    if mode == 'channel':
        counts = {f: [by_seed[s]['channel'][chosen[f]].get('pairs') for s in seeds] for f in families}
        counts = {f: v for f, v in counts.items() if all(v)}
        if 'lcm' not in counts:
            return []
        lcm = counts['lcm']
        lines = ['## Strong correlations reproduced (per-channel features, |r| ≥ 0.3 on test data)', '',
                 'Strong pairs are {} of all channel pairs. The single chain places {} of them far apart '
                 '(kernel < 0.1), where it cannot reproduce them.'.format(
                     mean_std([pct(p['strong'], p['total']) for p in lcm]) + '%',
                     mean_std([pct(p['far'], p['strong']) for p in lcm]) + '%'), '',
                 '| Model | Params/layer (C=64) | Reproduced (% of strong pairs) | Recovered (% of the pairs the single chain misses) |',
                 '|---|---|---|---|']
        for f in families:
            if f not in counts:
                continue
            params = meta[chosen[f]]['params']
            lines.append('| {} | {} | {} | {} |'.format(
                label_of(f, meta[chosen[f]]), '–' if params is None or np.isnan(params) else '{:g}'.format(params),
                mean_std([pct(p['captured'], p['strong']) for p in counts[f]]),
                '–' if f == 'lcm' else mean_std([pct(p['recovered'], p['missed_by_lcm']) for p in counts[f]])))
        return lines + ['']
    stages = sorted(next(iter(by_seed.values())))
    per_seed = {}
    for f in families:
        rows = []
        for s in seeds:
            if not all('pairs' in by_seed[s][st].get(chosen[f], {}) for st in stages):
                break
            tot = {t: defaultdict(int) for t in PAIR_TYPES}
            for st in stages:
                for t in PAIR_TYPES:
                    for k, v in by_seed[s][st][chosen[f]]['pairs'][t].items():
                        tot[t][k] += v
            rows.append(tot)
        if len(rows) == len(seeds):
            per_seed[f] = rows
    if 'lcm' not in per_seed:
        return []
    lcm = per_seed['lcm']
    all_strong = [sum(r[t]['strong'] for t in PAIR_TYPES) for r in lcm]
    lines = ['## Strong correlations reproduced (flattened stage outputs, |r| ≥ 0.3 on test data), by pair type', '',
             '| | ' + ' | '.join(PAIR_TYPES) + ' | all | Recovered (% of single-chain misses) |',
             '|---|' + '---|' * len(PAIR_TYPES) + '---|---|',
             '| Share of strong pairs (%) | ' + ' | '.join(
                 mean_std([pct(r[t]['strong'], n) for r, n in zip(lcm, all_strong)]) for t in PAIR_TYPES) + ' | 100 | |',
             '| Placed far apart by the single chain (%) | ' + ' | '.join(
                 mean_std([pct(r[t]['far'], r[t]['strong']) for r in lcm]) for t in PAIR_TYPES) + ' | ' + mean_std(
                 [pct(sum(r[t]['far'] for t in PAIR_TYPES), n) for r, n in zip(lcm, all_strong)]) + ' | |']
    for f in families:
        if f not in per_seed:
            continue
        rows = per_seed[f]
        cells = [mean_std([pct(r[t]['captured'], r[t]['strong']) for r in rows]) for t in PAIR_TYPES]
        cells.append(mean_std([pct(sum(r[t]['captured'] for t in PAIR_TYPES), n) for r, n in zip(rows, all_strong)]))
        rec = '–' if f == 'lcm' else mean_std([pct(sum(r[t]['recovered'] for t in PAIR_TYPES),
                                                    sum(r[t]['missed_by_lcm'] for t in PAIR_TYPES)) for r in rows])
        lines.append('| {}: reproduced (%) | {} | {} |'.format(label_of(f, meta[chosen[f]]), ' | '.join(cells), rec))
    return lines + ['', 'Pairs are counted over all stages. A model reproduces a strong pair if its correlation has the '
                    'same sign and at least half the magnitude; "far apart" means exp(−|a_i − a_j|) < 0.1 under the '
                    'single chain\'s learned coordinates.', '']


def label_of(family, meta_entry):
    value = meta_entry['value']
    return NAMES[family] if value is None else '{} ({} = {})'.format(NAMES[family], HPARAM_NAME[family], value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/heldout_likelihood')
    parser.add_argument('--tune_seed', type=int, default=None, help='seed whose validation split selects the values (default: smallest)')
    parser.add_argument('--out', default=None, help='output prefix (default: <root>/heldout_likelihood)')
    args = parser.parse_args()
    out = args.out or os.path.join(args.root, 'heldout_likelihood')

    parts = load(args.root)
    if not parts:
        raise SystemExit('No results under {}/parts'.format(args.root))
    lines, rows, warnings, pair_sections = [], [], [], []
    for mode in ('channel', 'flat'):
        if mode not in parts:
            continue
        by_seed = parts[mode]
        if mode == 'flat':   # use the stages every seed has
            common = set.intersection(*[set(p) for p in by_seed.values()])
            for seed, p in by_seed.items():
                if set(p) != common:
                    warnings.append('{} seed {}: stages {} missing for other seeds; using {}'.format(
                        mode, seed, sorted(set(p) - common), sorted(common)))
            by_seed = {s: {st: p[st] for st in common} for s, p in by_seed.items()}
            if not common:
                continue
        seeds = sorted(by_seed)
        tune_seed = args.tune_seed if args.tune_seed is not None else seeds[0]
        if tune_seed not in by_seed:
            raise SystemExit('{}: no results for the tuning seed {}'.format(mode, tune_seed))
        val = scores(by_seed[tune_seed], mode, 'val')
        test = {s: scores(by_seed[s], mode, 'test') for s in seeds}
        meta = by_seed[tune_seed]['channel'] if mode == 'channel' else by_seed[tune_seed][sorted(by_seed[tune_seed])[0]]

        chosen = {}
        for family in FAMILIES[mode]:
            cands = [c for c in meta if meta[c]['family'] == family and c in val and all(c in test[s] for s in seeds)]
            if cands:
                chosen[family] = max(cands, key=lambda c: (val[c]['all'], -cands.index(c)))
        diag, ref = chosen['diag'], chosen.get(REFERENCE[mode])
        groups = [g for g in val[diag] if g != 'all']

        def label(g):
            if mode == 'channel':
                return g
            return '{} (D={})'.format(g, by_seed[tune_seed][g][diag]['info']['dim'])

        lines += ['## {}: test log-likelihood per dimension minus the diagonal model ({} seed{}: {})'.format(
            'Per-channel features (BatchNorm inputs, as in REMIX)' if mode == 'channel' else 'Flattened stage outputs',
            len(seeds), '' if len(seeds) == 1 else 's', ' '.join(map(str, seeds))), '',
            '| Model | Config | {} | {} | mean | % of dense gain |'.format(
                'Params/layer (C=64)' if mode == 'channel' else 'Params/dim', ' | '.join(label(g) for g in groups)),
            '|---|---|---|' + '---|' * len(groups) + '---|---|']
        for family in FAMILIES[mode]:
            if family not in chosen:
                continue
            c = chosen[family]
            deltas = {g: [test[s][c][g] - test[s][diag][g] for s in seeds] for g in groups + ['all']}
            gain = []
            for s in seeds:
                ref_delta = test[s][ref]['all'] - test[s][diag]['all'] if ref else float('nan')
                gain.append(100.0 * (test[s][c]['all'] - test[s][diag]['all']) / ref_delta if ref_delta > 0 else float('nan'))
            params = meta[c]['params']
            if mode == 'flat' and family == 'shrinkage':
                params_text = '(D−1)/2'
            else:
                params_text = '–' if params is None or (isinstance(params, float) and np.isnan(params)) else '{:g}'.format(params)
            cells = ['{:+.4f} ± {:.4f}'.format(np.mean(deltas[g]), np.std(deltas[g], ddof=1) if len(seeds) > 1 else 0.0)
                     for g in groups + ['all']]
            value = meta[c]['value']
            lines.append('| {} | {} | {} | {} | {} |'.format(
                NAMES[family], '–' if value is None else '{} = {}'.format(HPARAM_NAME[family], value), params_text,
                ' | '.join(cells), '–' if np.all(np.isnan(gain)) else '{:.0f}%'.format(np.nanmean(gain))))
            rows.append(dict({'mode': mode, 'family': family, 'config': c, 'n_seeds': len(seeds)},
                             **{'delta_' + g: float(np.mean(deltas[g])) for g in groups + ['all']},
                             delta_all_std=float(np.std(deltas['all'], ddof=1)) if len(seeds) > 1 else 0.0,
                             dense_gain_pct=float(np.nanmean(gain)) if not np.all(np.isnan(gain)) else float('nan')))
        lines += ['', '**Tuning ({}; validation split, seed {})**'.format(mode, tune_seed), '',
                  '| Config | ' + ' | '.join(groups) + ' | mean | selected |', '|---|' + '---|' * len(groups) + '---|---|']
        for c in meta:
            if meta[c]['value'] is None or c not in val:
                continue
            lines.append('| {} | {} | {:+.4f} | {} |'.format(
                c, ' | '.join('{:+.4f}'.format(val[c][g] - val[diag][g]) for g in groups),
                val[c]['all'] - val[diag]['all'], '✓' if chosen[meta[c]['family']] == c else ''))
        lines.append('')
        pair_sections += pair_lines(mode, by_seed, chosen, meta, seeds)
    lines.append('Values are differences in held-out log-likelihood per dimension (nats) to the diagonal Gaussian '
                 '(mean ± std over backbone seeds), on train-standardised features. Per-channel models are fitted '
                 'exactly as in the continual-learning runs (to the training correlation); flattened-feature models by '
                 'maximum likelihood (LCM: exact scan likelihood, Adam; low-rank: factor analysis, EM; block-diagonal '
                 'and dense: closed form, contiguous blocks). "LCM, coordinates fixed" freezes equally spaced '
                 'coordinates in channel order (pixel order for flattened maps); "learned coordinates permuted" '
                 'shuffles the fitted coordinates without refitting. Chain models sum K Laplace chains: "shared '
                 'ordering" uses one learned ordering with a decay scale per chain (multi-scale), "own orderings" '
                 'lets every chain learn its own coordinates (non-local). Per channel they are fitted like REMIX\'s '
                 'LCM, adding one chain at a time; on flattened maps by full-batch maximum likelihood with a dense '
                 'Cholesky ("LCM, dense ML fit" is the single chain fitted the same way), the extra chains starting '
                 'from pixel-major and transposed orders. % of dense gain = gain over the diagonal model relative '
                 'to the dense model.')
    lines += [''] + pair_sections
    lines += ['Warning: ' + w for w in warnings]
    text = '\n'.join(lines)
    with open(out + '.md', 'w') as fw:
        fw.write(text + '\n')
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(out + '.csv', 'w', newline='') as fw:
            writer = csv.DictWriter(fw, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    print(text)
    print('\nWrote {0}.md and {0}.csv'.format(out))


if __name__ == '__main__':
    main()
