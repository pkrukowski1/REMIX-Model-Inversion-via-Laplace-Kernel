# -*-coding:utf8-*-
"""How far the correlations REMIX uses are from the correlations of all data seen so far, task by task
(ResNet-32, CIFAR-100). Uses the saved backbones of a REMIX run (backbone_<t>.pkl, --save_ckpt=1) and the real
training images of the seen tasks, for measurement only.

After task t the teacher is backbone_t, and the statistics REMIX keeps should describe its BatchNorm inputs on
the training data of tasks 0..t. Reference R*: the correlation of the pooled data of tasks 0..t under
backbone_t (pixels as rows, as in REMIX). Candidates, per BatchNorm layer:
  diag        identity (diagonal statistics, as PMI)
  remix       the LCM REMIX uses (update_buffer_params): refitted after every task to
              ratio_old * LCM_{t-1} + ratio_new * R_{t|t}, R_{k|t} = correlation of task k under backbone_t
  merged_lcm  one LCM fitted to the dense merge below (projection once, not after every task)
  merged      the same recursion on dense matrices (no LCM projection)
  no_drift    class-weighted average of R_{k|t}, k <= t: every task recomputed under backbone_t
  within      correlation of the class-weighted average of the task covariances under backbone_t
              (what Eq. 5 targets: no between-task mean term)
  oracle_lcm  an LCM fitted to R* itself (error of the LCM family alone)
Transport (an alignment step REMIX could run at the end of task t, from task t's images only): fit
x_t - m_t ~ A (x_{t-1} - m_{t-1}) by least squares on the BatchNorm inputs of task t's images under backbone_{t-1}
and backbone_t, and map the stored correlation to the current backbone before merging: R -> corr(A S R S A^T),
S = diag of per-channel scales of backbone_{t-1} (--transport_scale: BatchNorm running std, or the std of task t's
inputs under backbone_{t-1}). --shrink pulls A towards the identity (no drift): A = (C_no + s v I)(C_oo + s v I)^-1,
v = mean input variance; 0 is the plain least-squares map. With transport:
  transported      the dense merge, transported before every merge
  transported_lcm  one LCM fitted to that merge
  remix_transport  REMIX with the same transport before every refit (what the method would store)
Successive differences: remix->merged_lcm = accumulation from refitting after every task, merged_lcm->merged =
one LCM projection, merged->no_drift = drift of the stored statistics, no_drift->within = averaging correlations instead of covariances, within->R* =
between-task mean term.
Metrics: rel_err = ||R - R*||_F / ||R* - I||_F (diag: 1, R*: 0) and captured = 1 - KL(R*||R) / KL(R*||I),
the share of the Gaussian information in the correlations that R retains (diag: 0, R*: 1).
REMIX's statistics are recomputed here without the training augmentation (random crop and flip).

  python tools/cov_error.py --run_dir <run>/seed_1 --seed 1 --out_dir <dir>     # one run
  python tools/cov_error.py --summarize --out_dir <dir>                         # tables over seeds
  --transport_scale data --shrink 1: another transport for the main tables (default: bn, 0)
Grid: every combination of --grid_scales and --grid_shrinks is also evaluated (transported merge and REMIX with
transport); the summary selects one on the first seed and reports it on the other seeds.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import utils  # noqa: E402
from inversion.lcm import LCM  # noqa: E402
import heldout_likelihood as hl  # noqa: E402

JITTER = 1e-5
CANDIDATES = ['diag', 'remix', 'merged_lcm', 'merged', 'no_drift', 'within', 'oracle_lcm',
              'remix_transport', 'transported_lcm', 'transported']
TRANSPORT = [('merged', 'transported', 'dense merge'), ('merged_lcm', 'transported_lcm', 'one LCM fitted to the merge'),
             ('remix', 'remix_transport', 'REMIX (LCM refitted every task)')]
STEPS = [('remix', 'merged_lcm', 'refitting the LCM after every task (accumulation)'),
         ('merged_lcm', 'merged', 'LCM projection (once)'), ('merged', 'no_drift', 'drift of stored statistics'),
         ('no_drift', 'within', 'averaging correlations, not covariances'),
         ('within', None, 'between-task mean term')]


def load_split(data_path):
    import torchvision
    ds = torchvision.datasets.CIFAR100(root=data_path, train=True, download=False)
    return ds.data, np.asarray(ds.targets)


def corr_cov(n, s, ss):
    """Correlation (as update_buffer_params) and covariance from pixel moments, float64."""
    mean = s / n
    eye = torch.eye(s.shape[0], dtype=torch.float64, device=s.device)
    cov = (ss - n * torch.outer(mean, mean)) / (n - 1 + 1e-6) + 1e-6 * eye
    std = torch.sqrt(torch.diagonal(cov))
    corr = cov / torch.outer(std, std)
    corr.fill_diagonal_(1.0)
    return corr, cov, mean


def to_corr(cov):
    std = torch.sqrt(torch.diagonal(cov))
    corr = cov / torch.outer(std, std)
    corr.fill_diagonal_(1.0)
    return corr


def kl(a, b):
    """KL(N(0, a) || N(0, b))."""
    eye = torch.eye(a.shape[0], dtype=a.dtype, device=a.device)
    a, b = a + JITTER * eye, b + JITTER * eye
    chol_b = torch.linalg.cholesky(b)
    trace = torch.cholesky_solve(a, chol_b).diagonal().sum()
    logdet_b = 2.0 * torch.log(torch.diagonal(chol_b)).sum()
    logdet_a = torch.linalg.slogdet(a)[1]
    return float(0.5 * (trace - a.shape[0] + logdet_b - logdet_a))


def metrics(r, ref):
    eye = torch.eye(ref.shape[0], dtype=ref.dtype, device=ref.device)
    off = float(torch.linalg.norm(ref - eye))
    rel = float(torch.linalg.norm(r - ref)) / max(off, 1e-12)
    kl_diag = kl(ref, eye)
    return {'rel_err': rel, 'captured': 1.0 - kl(ref, r) / max(kl_diag, 1e-12), 'kl_diag_per_dim': kl_diag / ref.shape[0]}


@torch.no_grad()
def cross_moments(old, new, images, device, batch_size):
    """Pixel moments of every BatchNorm input of the same images under the previous and the current backbone."""
    bns_old = [m for m in old.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    bns_new = [m for m in new.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    stats = [{'n': 0, 'so': 0.0, 'sn': 0.0, 'soo': 0.0, 'sno': 0.0} for _ in bns_new]
    cache = [None] * len(bns_old)

    def rows(x):
        return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).double()

    def old_hook(i):
        def hook(module, inp, out):
            cache[i] = inp[0].detach()
        return hook

    def new_hook(i):
        def hook(module, inp, out):
            xo, xn, st = rows(cache[i]), rows(inp[0]), stats[i]
            st['n'] += xo.shape[0]
            st['so'] = st['so'] + xo.sum(0)
            st['sn'] = st['sn'] + xn.sum(0)
            st['soo'] = st['soo'] + xo.t() @ xo
            st['sno'] = st['sno'] + xn.t() @ xo
            cache[i] = None
        return hook

    hooks = [m.register_forward_hook(old_hook(i)) for i, m in enumerate(bns_old)]
    hooks += [m.register_forward_hook(new_hook(i)) for i, m in enumerate(bns_new)]
    try:
        for start in range(0, len(images), batch_size):
            x = hl.normalise(images[start:start + batch_size]).to(device)
            old(x)
            new(x)
    finally:
        for h in hooks:
            h.remove()
    return stats


def transport_map(st, shrink=0.0):
    """A with x_new - m_new ~ A (x_old - m_old) on the rows of cross_moments, by least squares with the penalty
    shrink * v * ||A - I||^2 (v = mean input variance): 0 is the plain least-squares map, large values keep A near I."""
    n = st['n']
    mo, mn = st['so'] / n, st['sn'] / n
    coo = st['soo'] / n - torch.outer(mo, mo)
    cno = st['sno'] / n - torch.outer(mn, mo)
    eye = torch.eye(coo.shape[0], dtype=coo.dtype, device=coo.device)
    v = torch.diagonal(coo).mean()
    return torch.linalg.solve(coo + (shrink + 1e-6) * v * eye, (cno + shrink * v * eye).t()).t()


def grid_name(scale, shrink):
    return '{} scales, shrink {:g}'.format(scale, shrink)


def old_scales(old, cross, mode):
    """Per-channel scales of the previous backbone that turn a stored correlation into a covariance."""
    if mode == 'bn':
        return [torch.sqrt(m.running_var.double() + m.eps) for m in old.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    return [torch.sqrt(torch.diagonal(st['soo'] / st['n'] - torch.outer(st['so'], st['so']) / st['n'] ** 2))
            for st in cross]


def transport(r, a, scale):
    cov = a @ (r * torch.outer(scale, scale)) @ a.t()
    eye = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
    return to_corr(0.5 * (cov + cov.t()) + 1e-6 * eye)


def fit_lcm(model, target):
    utils.fit_lcm_correlation(model, target.float())
    with torch.no_grad():
        return model.correlation().double()


def group_means(layers, cand, key):
    out = {}
    for dim in sorted({l['dim'] for l in layers}):
        out['C={}'.format(dim)] = float(np.mean([l[cand][key] for l in layers if l['dim'] == dim]))
    out['all'] = float(np.mean([l[cand][key] for l in layers]))
    return out


def run(args):
    device = torch.device(args.device)
    with open(args.class_order_file) as fr:
        class_order = [int(c) for c in fr.read().replace('\n', ' ').split(',') if c.strip()]
    per = len(class_order) // args.tasks
    images, labels = load_split(args.data_path)
    task_images = [images[np.isin(labels, class_order[t * per:(t + 1) * per])] for t in range(args.tasks)]
    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, 'cov_error_seed_{}.json'.format(args.seed))
    grid = [(s, k) for s in args.grid_scales for k in args.grid_shrinks]
    result = {'run_dir': args.run_dir, 'seed': args.seed, 'transport_scale': args.transport_scale,
              'shrink': args.shrink, 'grid': [grid_name(s, k) for s, k in grid], 'tasks': []}
    remix_lcms, remix_t_lcms, merged, transported, prev = None, None, None, None, None
    grid_dense, grid_lcms = {}, {}
    for t in range(args.tasks):
        ckpt = os.path.join(args.run_dir, 'backbone_{}.pkl'.format(t))
        if not os.path.exists(ckpt):
            raise SystemExit('Missing {}: the run has not finished (or was run without --save_ckpt=1)'.format(ckpt))
        start = time.time()
        backbone = hl.load_backbone(ckpt, device)
        moments = [hl.extract(backbone, task_images[k], device, args.batch_size, [])[0] for k in range(t + 1)]
        cross, scales, maps = None, {}, []
        if prev is not None:   # alignment from task t's images only, as REMIX could do at the end of task t
            cross = cross_moments(prev, backbone, task_images[t], device, args.batch_size)
            scales = {s: old_scales(prev, cross, s) for s in {args.transport_scale} | set(args.grid_scales)}
            maps = [{k: transport_map(st, k) for k in {args.shrink} | set(args.grid_shrinks)} for st in cross]
        del prev
        prev = backbone
        ratio_old, ratio_new = t / (t + 1.0), 1.0 / (t + 1.0)   # classes per task are equal
        if remix_lcms is None:
            remix_lcms = [LCM(m.s.shape[0]).to(device) for m in moments[0]]
            remix_t_lcms = [LCM(m.s.shape[0]).to(device) for m in moments[0]]
            merged = [None] * len(remix_lcms)
            transported = [None] * len(remix_lcms)
            for g in grid:
                grid_dense[g] = [None] * len(remix_lcms)
                grid_lcms[g] = [LCM(m.s.shape[0]).to(device) for m in moments[0]]
        layers, grid_layers = [], {g: [] for g in grid}
        for i in range(len(remix_lcms)):
            per_task = [corr_cov(m[i].n, m[i].s, m[i].ss) for m in moments]
            r_cur = per_task[t][0]
            n_all = sum(m[i].n for m in moments)
            ref = corr_cov(n_all, sum(m[i].s for m in moments), sum(m[i].ss for m in moments))[0]
            within = to_corr(sum((m[i].n / n_all) * c for m, (_, c, _) in zip(moments, per_task)))
            no_drift = sum(r for r, _, _ in per_task) / (t + 1.0)
            merged[i] = r_cur if t == 0 else ratio_old * merged[i] + ratio_new * r_cur
            with torch.no_grad():
                target = r_cur if t == 0 else ratio_old * remix_lcms[i].correlation().double() + ratio_new * r_cur
                if t == 0:
                    transported[i], target_t = r_cur, r_cur
                else:
                    a, s = maps[i][args.shrink], scales[args.transport_scale][i]
                    transported[i] = ratio_old * transport(transported[i], a, s) + ratio_new * r_cur
                    target_t = ratio_old * transport(remix_t_lcms[i].correlation().double(), a, s) + ratio_new * r_cur
            for g in grid:
                with torch.no_grad():
                    if t == 0:
                        grid_dense[g][i], target_g = r_cur, r_cur
                    else:
                        a, s = maps[i][g[1]], scales[g[0]][i]
                        grid_dense[g][i] = ratio_old * transport(grid_dense[g][i], a, s) + ratio_new * r_cur
                        target_g = ratio_old * transport(grid_lcms[g][i].correlation().double(), a, s) + ratio_new * r_cur
                grid_layers[g].append({'transported': metrics(grid_dense[g][i], ref),
                                       'remix_transport': metrics(fit_lcm(grid_lcms[g][i], target_g), ref)})
            cands = {'diag': torch.eye(ref.shape[0], dtype=ref.dtype, device=ref.device),
                     'remix': fit_lcm(remix_lcms[i], target),
                     'merged_lcm': fit_lcm(LCM(ref.shape[0]).to(device), merged[i]), 'merged': merged[i],
                     'no_drift': no_drift, 'within': within, 'oracle_lcm': fit_lcm(LCM(ref.shape[0]).to(device), ref),
                     'remix_transport': fit_lcm(remix_t_lcms[i], target_t),
                     'transported_lcm': fit_lcm(LCM(ref.shape[0]).to(device), transported[i]),
                     'transported': transported[i]}
            layer = {'dim': int(ref.shape[0])}
            layer.update({name: metrics(r, ref) for name, r in cands.items()})
            eye = torch.eye(ref.shape[0], dtype=ref.dtype, device=ref.device)
            layer['recursive_vs_oneshot'] = float(torch.linalg.norm(cands['remix'] - cands['merged_lcm'])) / max(
                float(torch.linalg.norm(merged[i] - eye)), 1e-12)
            layers.append(layer)
        record = {'task': t, 'layers': layers,
                  'rel_err': {c: group_means(layers, c, 'rel_err') for c in CANDIDATES},
                  'captured': {c: group_means(layers, c, 'captured') for c in CANDIDATES},
                  'recursive_vs_oneshot': float(np.mean([l['recursive_vs_oneshot'] for l in layers])),
                  'grid': {grid_name(*g): {key: {c: float(np.mean([l[c][key] for l in grid_layers[g]]))
                                                  for c in ('transported', 'remix_transport')}
                                           for key in ('captured', 'rel_err')} for g in grid},
                  'seconds': round(time.time() - start, 1)}
        result['tasks'].append(record)
        print('task {}: rel_err {}  captured {}  ({:.0f}s)'.format(
            t, ' '.join('{}={:.3f}'.format(c, record['rel_err'][c]['all']) for c in CANDIDATES[1:]),
            ' '.join('{}={:.3f}'.format(c, record['captured'][c]['all']) for c in CANDIDATES[1:]),
            record['seconds']), flush=True)
        with open(out_file + '.tmp', 'w') as fw:
            json.dump(result, fw)
        os.replace(out_file + '.tmp', out_file)
    print('wrote', out_file)


def summarize(args):
    files = sorted(glob.glob(os.path.join(args.out_dir, 'cov_error_seed_*.json')))
    if not files:
        raise SystemExit('No cov_error_seed_*.json in {}'.format(args.out_dir))
    runs = [json.load(open(f)) for f in files]
    n_tasks = min(len(r['tasks']) for r in runs)
    seeds = [r['seed'] for r in runs]
    names = {'remix': 'REMIX (LCM refitted every task)', 'merged_lcm': 'one LCM fitted to the merge',
             'merged': 'merged, no projection', 'no_drift': '+ no drift', 'within': '+ covariances averaged',
             'oracle_lcm': 'LCM fitted to R*', 'remix_transport': 'REMIX with transport',
             'transported_lcm': 'one LCM fitted to the transported merge', 'transported': 'transported merge'}
    cands = [c for c in CANDIDATES[1:] if all(c in r['tasks'][0]['captured'] for r in runs)]

    def cell(metric, t, cand, scale=1.0):
        vals = [scale * r['tasks'][t][metric][cand]['all'] for r in runs]
        return '{:.1f} ± {:.1f}'.format(np.mean(vals), np.std(vals)) if len(vals) > 1 else '{:.1f}'.format(vals[0])

    lines = ['# Accumulated error of the merged correlations (ResNet-32, CIFAR-100, {} tasks; seeds {})'.format(
        n_tasks, ' '.join(map(str, seeds))), '']
    for metric, title, scale in (('captured', 'Share of the correlation information retained, % (diagonal: 0, R*: 100)', 100.0),
                                 ('rel_err', 'Relative error ||R - R*|| / ||R* - I||, % (diagonal: 100)', 100.0)):
        lines += ['## ' + title, '', '| Task | ' + ' | '.join(names[c] for c in cands) + ' |',
                  '|---' * (len(cands) + 1) + '|']
        for t in range(n_tasks):
            lines.append('| {} | '.format(t + 1) + ' | '.join(cell(metric, t, c, scale) for c in cands) + ' |')
        lines.append('')
    lines += ['## Refitting after every task vs. one LCM fitted to the merge: ||R_remix - R_one|| / ||R_merged - I||, %', '',
              '| Task | ' + ' | '.join(str(t + 1) for t in range(n_tasks)) + ' |', '|---' * (n_tasks + 1) + '|',
              '| distance | ' + ' | '.join('{:.1f}'.format(100.0 * float(np.mean(
                  [r['tasks'][t].get('recursive_vs_oneshot', float('nan')) for r in runs]))) for t in range(n_tasks)) + ' |', '']
    lines += ['## Where the retained information is lost (percentage points, mean over tasks 2-{} and at task {})'.format(
        n_tasks, n_tasks), '', '| Step | mean | last task |', '|---|---|---|']
    for a, b, label in STEPS:
        def loss(t):
            hi = [r['tasks'][t]['captured'][b]['all'] if b else 1.0 for r in runs]
            lo = [r['tasks'][t]['captured'][a]['all'] for r in runs]
            return 100.0 * float(np.mean(np.array(hi) - np.array(lo)))
        later = [loss(t) for t in range(1, n_tasks)] or [float('nan')]
        lines.append('| {} | {:.2f} | {:.2f} |'.format(label, np.mean(later), loss(n_tasks - 1)))

    def lost(t, cand):
        return 100.0 * (1.0 - float(np.mean([r['tasks'][t]['captured'][cand]['all'] for r in runs])))
    for cand, label in (('remix', '**total (REMIX)**'), ('oracle_lcm', 'for reference: best LCM fitted to R*')):
        later = [lost(t, cand) for t in range(1, n_tasks)] or [float('nan')]
        lines.append('| {} | {:.2f} | {:.2f} |'.format(label, np.mean(later), lost(n_tasks - 1, cand)))
    if 'transported' in cands:
        scale = ', '.join(sorted({grid_name(r.get('transport_scale', 'bn'), r.get('shrink', 0.0)) for r in runs}))
        lines += ['', '## Transport to the current backbone before every merge ({}): gain in retained information '
                  '(percentage points, mean over tasks 2-{} and at task {})'.format(scale, n_tasks, n_tasks), '',
                  '| Statistic | mean gain | last task | drift left (no drift - transported) |', '|---|---|---|---|']
        for a, b, label in TRANSPORT:
            gains = [100.0 * float(np.mean([r['tasks'][t]['captured'][b]['all'] - r['tasks'][t]['captured'][a]['all']
                                            for r in runs])) for t in range(n_tasks)]
            left = '–'
            if b == 'transported':
                left = '{:.2f}'.format(100.0 * float(np.mean([r['tasks'][n_tasks - 1]['captured']['no_drift']['all']
                                                              - r['tasks'][n_tasks - 1]['captured'][b]['all']
                                                              for r in runs])))
            lines.append('| {} | {:.2f} | {:.2f} | {} |'.format(label, np.mean(gains[1:] or [float('nan')]), gains[-1],
                                                               left))
    grid_names = runs[0].get('grid', [])
    if grid_names and all(r.get('grid') == grid_names for r in runs):
        tune, rest = runs[0], runs[1:] or runs[:1]

        def remix_gain(r, g, t):
            return 100.0 * (r['tasks'][t]['grid'][g]['captured']['remix_transport'] - r['tasks'][t]['captured']['remix']['all'])

        last = n_tasks - 1
        best = max(grid_names, key=lambda g: remix_gain(tune, g, last))
        lines += ['', '## Transport grid: REMIX with transport after task {} (retained information, %), gain over REMIX '
                  '(pp) and drift left in the dense merge (pp); mean ± std over seeds {}'.format(
                      n_tasks, ' '.join(str(r['seed']) for r in runs)), '',
                  '| Transport | REMIX with transport | gain, task {} | gain, mean over tasks 2-{} | dense merge: drift left '
                  '| gain on seed {} |'.format(n_tasks, n_tasks, tune['seed']), '|---|---|---|---|---|---|']
        for g in grid_names:
            def ms(vals, fmt='{:.2f}'):
                v = np.asarray(vals, dtype=float)
                return (fmt + ' ± ' + fmt).format(v.mean(), v.std()) if len(v) > 1 else fmt.format(v[0])
            lines.append('| {}{} | {} | {} | {} | {} | {:.2f} |'.format(
                g, ' (selected)' if g == best else '',
                ms([100.0 * r['tasks'][last]['grid'][g]['captured']['remix_transport'] for r in runs], '{:.1f}'),
                ms([remix_gain(r, g, last) for r in runs]),
                ms([np.mean([remix_gain(r, g, t) for t in range(1, n_tasks)] or [float('nan')]) for r in runs]),
                ms([100.0 * (r['tasks'][last]['captured']['no_drift']['all'] - r['tasks'][last]['grid'][g]['captured']['transported'])
                    for r in runs]),
                remix_gain(tune, g, last)))
        lines += ['', 'Selected on seed {} (largest gain of REMIX with transport after task {}); on the other seeds ({}) it '
                  'gains {}. The selection uses the old tasks\' images, which REMIX does not have, so read the grid as '
                  'a sensitivity analysis and the selected row as an optimistic estimate.'.format(
                      tune['seed'], n_tasks, ' '.join(str(r['seed']) for r in rest),
                      '{:+.2f} pp'.format(np.mean([remix_gain(r, best, last) for r in rest])))]
    lines += ['', 'R* = correlation of the pooled training data of all seen tasks under the current model (pixels of '
              'every BatchNorm input as rows); values are means over the 31 BatchNorm layers (mean ± std over seeds). '
              'Retained information = 1 - KL(R*||R) / KL(R*||I).']
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(args.out_dir, 'cov_error.md'), 'w') as fw:
        fw.write(text + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', help='run directory with backbone_0.pkl ... backbone_<tasks-1>.pkl')
    parser.add_argument('--seed', type=int, help='seed of that run (label)')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--summarize', action='store_true', help='tables over the seeds in out_dir')
    parser.add_argument('--tasks', type=int, default=10)
    parser.add_argument('--class_order_file', default=os.path.join(ROOT, 'class_order_cifar100.txt'))
    parser.add_argument('--data_path', default='/raid/NFS_SHARE/datasets')
    parser.add_argument('--batch_size', type=int, default=500)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--transport_scale', default='bn', choices=['bn', 'data'],
                        help='scales of the previous backbone for the transport: BatchNorm running std (what REMIX '
                             'stores) or the std of the current task\'s inputs under that backbone')
    parser.add_argument('--shrink', type=float, default=0.0,
                        help='pull the transport towards the identity (no drift), relative to the mean input variance')
    parser.add_argument('--grid_scales', nargs='*', default=['bn', 'data'], choices=['bn', 'data'],
                        help='transport grid: scales (empty: no grid)')
    parser.add_argument('--grid_shrinks', nargs='*', type=float, default=[0.0, 0.1, 1.0, 10.0],
                        help='transport grid: shrinkage towards the identity')
    args = parser.parse_args()
    if args.summarize:
        summarize(args)
    else:
        if not args.run_dir or args.seed is None:
            parser.error('--run_dir and --seed are required')
        run(args)


if __name__ == '__main__':
    main()
