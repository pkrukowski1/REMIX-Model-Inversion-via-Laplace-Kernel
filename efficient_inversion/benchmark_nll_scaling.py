# -*-coding:utf8-*-
# Scaling of the Gaussian NLL term with the feature dimension D: diagonal (PMI-like), dense covariance
# with a cached precision matrix, and the LCM Kalman scan used by REMIX (resnet34/lcm.py, same as vit/lcm.py).
# Time per step = forward + backward w.r.t. the features; memory = peak allocated. See benchmark_nll_scaling.sh.
import argparse
import csv
import gc
import json
import math
import os
import socket
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'resnet34'))
from lcm import LCM  # noqa: E402
from utils import frobenius_dist_reduced  # noqa: E402

PRESETS = {
    # flattened C*H*W feature maps, one row per image (efficient_inversion/resnet34, dream batch 50)
    'flat': {'rows': 50, 'dims': [2 ** k for k in range(6, 21)] + [25088, 50176, 100352, 200704]},
    # per-channel / per-token covariance, rows = images x positions
    # (CL ResNet-32 and CLIP hooks, efficient_inversion/vit: 50 images x 197 tokens)
    'channel': {'rows': 50 * 197, 'dims': [16, 32, 64, 128, 256, 512, 768, 1024, 2048, 4096, 8192]},
}
WHERE = {
    'flat': {25088: 'ResNet-34 layer4 (512x7x7)', 50176: 'ResNet-34 layer3 (256x14x14)',
             100352: 'ResNet-34 layer2 (128x28x28)', 200704: 'ResNet-34 layer1 (64x56x56)'},
    'channel': {16: 'ResNet-32 BN, stage 1', 32: 'ResNet-32 BN, stage 2', 64: 'ResNet-32 BN, stage 3',
                768: 'ViT-B/16 tokens'},
}
METHODS = ('diag', 'lcm', 'dense')
FIT_METHODS = ('lcm', 'dense')
FAILED = ('oom', 'oom_predicted', 'too_slow', 'error')


# ------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------
def make_params(dim, device, seed=0):
    g = torch.Generator().manual_seed(seed + dim)
    a = torch.cumsum(torch.rand(dim, generator=g) * 0.19 + 0.01, 0)   # distinct, uneven gaps
    a = (a - a.mean())[torch.randperm(dim, generator=g)]
    params = {
        'a': a,
        'w': 0.5 + 0.1 * torch.randn(dim, generator=g),
        'u_raw': 0.5 * torch.randn(dim, generator=g),
        'mu': torch.randn(1, dim, generator=g),
    }
    return {k: v.to(device) for k, v in params.items()}


def build_lcm(p, dim):
    model = LCM(dim).to(p['a'].device)
    with torch.no_grad():
        model.a.copy_(p['a'])
        model.w.copy_(p['w'])
        model.u_raw.copy_(p['u_raw'])
    model.mu = p['mu']
    return model


def dense_cov(p, dtype=torch.float32):
    """Sigma = diag(u) + diag(w) K diag(w), K_ij = exp(-|a_i - a_j|): the covariance the LCM scan evaluates."""
    a, w = p['a'].to(dtype), p['w'].to(dtype)
    sigma = (a[:, None] - a[None, :]).abs_().neg_().exp_()
    sigma.mul_(w[:, None]).mul_(w[None, :])
    sigma.diagonal().add_(F.softplus(p['u_raw'].to(dtype)) + 1e-5)
    return sigma


def dense_setup(p):
    chol = torch.linalg.cholesky(dense_cov(p))
    logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
    precision = torch.cholesky_inverse(chol)
    del chol
    return precision, logdet


def dense_nll(x, mu, precision, logdet):
    diff = x - mu
    n, d = diff.shape
    if n >= d:   # same Gram + trace form as DeepInversionLaplaceHook
        quad = (precision * (diff.t() @ diff)).sum() / n
    else:
        quad = ((diff @ precision) * diff).sum() / n
    return 0.5 * (d * math.log(2 * math.pi) + logdet + quad)


def diag_nll(x, mu, var):
    return 0.5 * (x.shape[1] * math.log(2 * math.pi) + torch.log(var).sum() + ((x - mu) ** 2 / var).sum(1).mean())


# ------------------------------------------------------------------------------------------------
# measurement
# ------------------------------------------------------------------------------------------------
def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _is_oom(err):
    msg = str(err).lower()
    return 'out of memory' in msg or "can't allocate memory" in msg or 'cublas_status_alloc_failed' in msg


def _cleanup(device):
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


class Memory:
    def __init__(self, device):
        self.device = device
        self.base = 0

    def reset(self):
        if self.device.type == 'cuda':
            _sync(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self.base = torch.cuda.memory_allocated(self.device)

    def current_mb(self):
        if self.device.type != 'cuda':
            return float('nan')
        return (torch.cuda.memory_allocated(self.device) - self.base) / 2 ** 20

    def peak_mb(self):
        if self.device.type != 'cuda':
            return float('nan')
        return (torch.cuda.max_memory_allocated(self.device) - self.base) / 2 ** 20


def timed_steps(step, args, device):
    """Times step() until `repeats` timings or `budget_sec`; returns per-step seconds (first call excluded)."""
    _sync(device)
    t0 = time.perf_counter()
    step()
    _sync(device)
    first = time.perf_counter() - t0
    if first > args.max_step_sec:
        return [first], True
    for _ in range(max(args.warmup - 1, 0)):
        step()
    times, deadline = [], time.perf_counter() + args.budget_sec
    while len(times) < args.repeats:
        _sync(device)
        t0 = time.perf_counter()
        step()
        _sync(device)
        times.append(time.perf_counter() - t0)
        if len(times) >= 3 and time.perf_counter() > deadline:
            break
    return times, False


def _quantile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def run_case(phase, method, dim, rows, args, device):
    row = {'phase': phase, 'method': method, 'dim': dim, 'rows': rows, 'where': WHERE[args.preset].get(dim, ''),
           'status': 'ok', 'ms_median': float('nan'), 'ms_p25': float('nan'), 'ms_p75': float('nan'),
           'n_reps': 0, 'peak_mb': float('nan'), 'state_mb': float('nan'),
           'setup_ms': float('nan'), 'setup_peak_mb': float('nan')}
    if method == 'dense' and 3 * dim * dim * 4 > args.mem_limit_gb * 2 ** 30:
        row['status'] = 'oom_predicted'
        return row
    mem = Memory(device)
    state, last = {}, {}
    try:
        p = make_params(dim, device)
        mem.reset()
        if method == 'dense':
            setup_times = []
            for _ in range(args.setup_repeats):
                state.clear()
                _sync(device)
                t0 = time.perf_counter()
                if phase == 'nll':
                    state['precision'], state['logdet'] = dense_setup(p)
                else:   # empirical second moment for the dense Frobenius fit
                    v = torch.randn(rows, dim, device=device)
                    state['emp'] = v.t() @ v / rows
                    del v
                _sync(device)
                setup_times.append(time.perf_counter() - t0)
                if setup_times[-1] > args.max_step_sec:
                    break
            row['setup_ms'] = 1e3 * _quantile(setup_times, 0.5)
            row['setup_peak_mb'] = mem.peak_mb()
        elif method == 'lcm':
            if phase == 'nll':
                state['lcm'] = build_lcm(p, dim).requires_grad_(False)
        else:
            state['var'] = F.softplus(p['u_raw']) + 1e-5 + p['w'] ** 2   # same marginal variances
        row['state_mb'] = mem.current_mb()
        mem.reset()

        if phase == 'nll':
            x = (p['mu'] + torch.randn(rows, dim, device=device)).requires_grad_(True)
            if method == 'lcm':
                loss_fn = lambda: state['lcm'].nll(x)
            elif method == 'dense':
                loss_fn = lambda: dense_nll(x, p['mu'], state['precision'], state['logdet'])
            else:
                loss_fn = lambda: diag_nll(x, p['mu'], state['var'])

            def step():
                x.grad = None
                loss = loss_fn()
                loss.backward()
                last['loss'] = loss.detach()
        else:
            v = torch.randn(rows, dim, device=device)   # centred features
            theta = {k: p[k].clone().requires_grad_(True) for k in ('a', 'w', 'u_raw')}
            if method == 'lcm':
                def loss_fn():
                    u = F.softplus(theta['u_raw']) + 1e-5
                    return frobenius_dist_reduced(u, theta['a'], theta['w'], v) / dim ** 2
            else:
                def loss_fn():
                    return ((dense_cov_autograd(theta) - state['emp']) ** 2).sum() / dim ** 2

            def step():
                for t in theta.values():
                    t.grad = None
                loss = loss_fn()
                loss.backward()
                last['loss'] = loss.detach()

        times, too_slow = timed_steps(step, args, device)
        row.update(ms_median=1e3 * _quantile(times, 0.5), ms_p25=1e3 * _quantile(times, 0.25),
                   ms_p75=1e3 * _quantile(times, 0.75), n_reps=len(times), peak_mb=mem.peak_mb() + row['state_mb'])
        if too_slow:
            row['status'] = 'too_slow'
        elif not bool(torch.isfinite(last['loss'])):
            row['status'] = 'nan'
    except RuntimeError as err:
        if not _is_oom(err):
            print('  error ({}, {}, D={}): {}'.format(phase, method, dim, err))
        row['status'] = 'oom' if _is_oom(err) else 'error'
    finally:
        state.clear()
        last.clear()
        _cleanup(device)
    return row


def dense_cov_autograd(theta):
    a, w = theta['a'], theta['w']
    kernel = torch.exp(-torch.abs(a[:, None] - a[None, :]))
    return torch.diag(F.softplus(theta['u_raw']) + 1e-5) + (w[:, None] * w[None, :]) * kernel


def exactness(dims, rows, device):
    """LCM scan (float32) vs dense float64 Gaussian log-likelihood and its gradient w.r.t. x."""
    out = []
    for dim in dims:
        p = make_params(dim, device)
        chol = torch.linalg.cholesky(dense_cov(p, torch.float64))
        mu64 = p['mu'].double()
        x = mu64 + (chol @ torch.randn(dim, rows, dtype=torch.float64, device=device)).t()

        x32 = x.float().requires_grad_(True)
        ll_scan = build_lcm(p, dim).log_likelihood(x32)
        ll_scan.backward()

        x64 = x.clone().requires_grad_(True)
        z = torch.linalg.solve_triangular(chol, (x64 - mu64).t(), upper=False)
        ll_dense = (-0.5 * (dim * math.log(2 * math.pi) + 2 * torch.log(torch.diagonal(chol)).sum()
                            + (z ** 2).sum(0))).mean()
        ll_dense.backward()
        out.append({
            'dim': dim, 'rows': rows, 'll_scan': float(ll_scan), 'll_dense': float(ll_dense),
            'rel_err_ll': abs(float(ll_scan) - float(ll_dense)) / abs(float(ll_dense)),
            'rel_err_grad': float((x32.grad.double() - x64.grad).norm() / x64.grad.norm()),
        })
        print('  exactness D={}: LL scan {:.6g} vs dense {:.6g} (rel. err {:.1e}), grad rel. err {:.1e}'.format(
            dim, out[-1]['ll_scan'], out[-1]['ll_dense'], out[-1]['rel_err_ll'], out[-1]['rel_err_grad']))
        del chol, x, x32, x64, z
        _cleanup(device)
    return out


# ------------------------------------------------------------------------------------------------
# output
# ------------------------------------------------------------------------------------------------
LABELS = {'diag': 'diagonal (PMI-like), O(nD)', 'lcm': 'LCM scan (REMIX), O(nD log D)',
          'dense': 'dense, cached precision, O(nD²)'}
COLORS = {'lcm': '#2a78d6', 'dense': '#eb6834', 'diag': '#1baf7a'}
MARKERS = {'lcm': 'o', 'dense': 's', 'diag': '^'}
INK, INK2, GRID, SURFACE, BAND = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb', '#f0efec'


def _fmt(value, digits=3):
    if value is None or not math.isfinite(value):
        return '–'
    if value >= 100:
        return '{:,.0f}'.format(value)
    return '{:.{}g}'.format(value, digits)


def _cell(row, key):
    if row is None:
        return '–'
    if row['status'] in ('oom', 'oom_predicted'):
        return 'OOM'
    if row['status'] == 'skipped':
        return 'skip'
    text = _fmt(row[key])
    return text + ('*' if row['status'] == 'too_slow' else '')


def write_markdown(path, results, checks, meta):
    def find(phase, method, dim):
        return next((r for r in results if r['phase'] == phase and r['method'] == method and r['dim'] == dim), None)

    dims = sorted({r['dim'] for r in results})
    lines = ['## NLL term, {} preset: n = {} rows per step ({})'.format(meta['preset'], meta['rows'], meta['gpu']), '',
             '| D | Occurs in | diag ms | LCM scan ms | dense ms | dense setup ms | diag MB | LCM scan MB | dense MB |',
             '|---|---|---|---|---|---|---|---|---|']
    for d in dims:
        r = {m: find('nll', m, d) for m in METHODS}
        lines.append('| {:,} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            d, WHERE[meta['preset']].get(d, ''), _cell(r['diag'], 'ms_median'), _cell(r['lcm'], 'ms_median'),
            _cell(r['dense'], 'ms_median'), _cell(r['dense'], 'setup_ms'),
            _cell(r['diag'], 'peak_mb'), _cell(r['lcm'], 'peak_mb'),
            _cell(r['dense'], 'peak_mb') if r['dense'] is None or r['dense']['status'] != 'ok'
            else _fmt(max(r['dense']['peak_mb'], r['dense']['setup_peak_mb']))))
    if any(r['phase'] == 'fit' for r in results):
        lines += ['', '### Covariance fit, one step (forward + backward w.r.t. the covariance parameters)', '',
                  '| D | LCM Frobenius (efficient) ms | dense Frobenius ms | LCM MB | dense MB |', '|---|---|---|---|---|']
        for d in dims:
            r = {m: find('fit', m, d) for m in FIT_METHODS}
            if all(v is None for v in r.values()):
                continue
            lines.append('| {:,} | {} | {} | {} | {} |'.format(
                d, _cell(r['lcm'], 'ms_median'), _cell(r['dense'], 'ms_median'),
                _cell(r['lcm'], 'peak_mb'), _cell(r['dense'], 'peak_mb')))
    if checks:
        lines += ['', '### Exactness of the LCM scan (float32) against the dense float64 likelihood', '',
                  '| D | rows | rel. error of log-likelihood | rel. error of ∂LL/∂x |', '|---|---|---|---|']
        for c in checks:
            lines.append('| {:,} | {} | {:.1e} | {:.1e} |'.format(c['dim'], c['rows'], c['rel_err_ll'], c['rel_err_grad']))
    lines += ['', 'Median time of one forward + backward pass w.r.t. the features; MB = peak allocated memory '
                  '(model state + inputs + autograd buffers). Dense setup = Cholesky + inverse, done once per '
                  'covariance (once per task in REMIX). OOM = out of memory on this GPU (measured, or implied by a '
                  'smaller D running out); * = stopped after one step above {} s. {}'.format(meta['max_step_sec'], meta['note'])]
    with open(path, 'w') as fw:
        fw.write('\n'.join(lines) + '\n')
    return '\n'.join(lines)


def _compact(v, _pos=None):
    for div, suffix in ((2 ** 20, 'M'), (2 ** 10, 'K')):
        if v >= div and v % div == 0:
            return '{:g}{}'.format(v / div, suffix)
    return '{:,.0f}'.format(v)


def _compact10(v, _pos=None):
    if v >= 1e3:
        return '{:g}K'.format(v / 1e3) if v < 1e6 else '{:g}M'.format(v / 1e6)
    return '{:g}'.format(v)


def _failure(nll, method):
    ok = [r['dim'] for r in nll if r['method'] == method and r['status'] == 'ok']
    bad = [r for r in nll if r['method'] == method and r['status'] in FAILED + ('skipped',)
           and (not ok or r['dim'] > max(ok))]
    if not bad:
        return ''
    first = min(bad, key=lambda r: r['dim'])
    return '; {} from D = {}'.format('OOM' if first['status'].startswith('oom') else 'too slow', _compact(first['dim']))


def plot(path, results, meta):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib import ticker
    except ImportError:
        print('matplotlib not installed; skipping the plot')
        return
    nll = [r for r in results if r['phase'] == 'nll']
    ok = [r for r in nll if r['status'] == 'ok']
    panels = [('ms_median', 'time per step (ms)')]
    if any(math.isfinite(r['peak_mb']) for r in ok):
        panels.append(('peak_mb', 'peak GPU memory (MB)'))
    plt.rcParams.update({'font.size': 8.5, 'text.color': INK, 'axes.labelcolor': INK2,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.edgecolor': GRID})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.1), dpi=200, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    dims = sorted({r['dim'] for r in nll})
    handles = {}
    for ax, (key, ylabel) in zip(axes[0], panels):
        ax.set_facecolor(SURFACE)
        marks = ([(25088, 200704, 'ResNet-34 feature maps')] if meta['preset'] == 'flat'
                 else [(64, 64, 'ResNet-32, C ≤ 64'), (768, 768, 'ViT-B/16, 768')])
        for lo, hi, name in marks:
            if hi < dims[0] or lo > dims[-1]:
                continue
            if lo == hi:
                ax.axvline(lo, color=GRID, lw=1, zorder=0)
            else:
                ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
            ax.text(math.sqrt(lo * hi), 1.01, name, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=7, color=INK2, clip_on=False)
        for m in METHODS:
            rows = [r for r in ok if r['method'] == m]
            if key == 'peak_mb' and m == 'dense':
                pts = [(r['dim'], max(r['peak_mb'], r['setup_peak_mb'])) for r in rows]
            else:
                pts = [(r['dim'], r[key]) for r in rows]
            pts = [(d, y) for d, y in pts if math.isfinite(y) and y > 0]
            if pts:
                xs, ys = zip(*pts)
                handles[m], = ax.plot(xs, ys, color=COLORS[m], lw=2, marker=MARKERS[m], ms=5.5, mec=SURFACE,
                                      mew=1.2, zorder=3, label=LABELS[m] + _failure(nll, m))
        if key == 'ms_median':
            setup = [(r['dim'], r['setup_ms']) for r in ok if r['method'] == 'dense' and math.isfinite(r['setup_ms'])]
            if setup:
                xs, ys = zip(*setup)
                handles['setup'], = ax.plot(xs, ys, color=COLORS['dense'], lw=1.5, ls=(0, (4, 2)), zorder=2,
                                            label='dense setup: Cholesky + inverse, once per task')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xlim(dims[0] / 1.3, dims[-1] * 1.3)
        ax.xaxis.set_major_locator(ticker.FixedLocator([2 ** k for k in range(2, 22, 2)
                                                         if dims[0] <= 2 ** k <= dims[-1] * 1.01]))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(_compact))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_compact10))
        ax.grid(True, which='major', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.set_xlabel('feature dimension D')
        ax.set_ylabel(ylabel)
    order = [k for k in ('lcm', 'dense', 'setup', 'diag') if k in handles]
    fig.legend([handles[k] for k in order], [handles[k].get_label() for k in order], loc='upper center',
               ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, 'One forward + backward pass of the NLL term w.r.t. the features, n = {:,} rows; {}.'.format(
        meta['rows'], meta['gpu']), ha='center', va='bottom', fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=sorted(PRESETS), default='flat')
    parser.add_argument('--dims', type=int, nargs='+', default=None, help='overrides the preset dimensions')
    parser.add_argument('--rows', type=int, default=None, help='rows (samples) per step; overrides the preset')
    parser.add_argument('--methods', nargs='+', default=list(METHODS), choices=METHODS)
    parser.add_argument('--fit', action='store_true', help='also time one covariance-fit step (LCM vs dense)')
    parser.add_argument('--check_dims', type=int, nargs='*', default=[64, 1024, 4096])
    parser.add_argument('--check_rows', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--setup_repeats', type=int, default=3)
    parser.add_argument('--budget_sec', type=float, default=20.0, help='time budget per case after warm-up')
    parser.add_argument('--max_step_sec', type=float, default=30.0, help='stop a method above this step time')
    parser.add_argument('--mem_limit_gb', type=float, default=None,
                        help='skip dense when 3 D^2 floats exceed this (default: GPU memory, 8 GB on CPU)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out_dir', default='nll_scaling')
    parser.add_argument('--tag', default=None, help='output file prefix (default: the preset name)')
    args = parser.parse_args()

    device = torch.device(args.device)
    dims = sorted(set(args.dims or PRESETS[args.preset]['dims']))
    rows = args.rows or PRESETS[args.preset]['rows']
    if args.mem_limit_gb is None:
        args.mem_limit_gb = (torch.cuda.get_device_properties(device).total_memory / 2 ** 30
                             if device.type == 'cuda' else 8.0)
    tag = args.tag or args.preset
    os.makedirs(args.out_dir, exist_ok=True)
    meta = {
        'preset': args.preset, 'rows': rows, 'dims': dims, 'max_step_sec': args.max_step_sec,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU',
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'host': socket.gethostname(),
        'slurm_job': os.environ.get('SLURM_JOB_ID'),
        'note': ('In the CL experiments (C ≤ 768) the LCM correlation is materialised once per task and the '
                 'NLL is evaluated densely; the scan is what the flattened feature maps need.'
                 if args.preset == 'channel' else
                 'Dense covariance memory grows as D²; ResNet-34 layer1 (D = 200,704) would need 150 GiB '
                 'for Σ alone.'),
    }
    print('==> NLL scaling benchmark: preset={} rows={} device={} ({})'.format(args.preset, rows, device, meta['gpu']))

    checks = exactness([d for d in args.check_dims if d <= 8192], args.check_rows, device) if args.check_dims else []

    results = []
    phases = [('nll', args.methods)] + ([('fit', [m for m in FIT_METHODS if m in args.methods])] if args.fit else [])
    for phase, methods in phases:
        for method in methods:
            stopped = None   # memory and time grow with D: after a failure, larger D are not run
            for dim in dims:
                if stopped:
                    row = {'phase': phase, 'method': method, 'dim': dim, 'rows': rows,
                           'where': WHERE[args.preset].get(dim, ''), 'status': stopped}
                else:
                    row = run_case(phase, method, dim, rows, args, device)
                    if row['status'] in FAILED:
                        stopped = 'oom_predicted' if row['status'].startswith('oom') else 'skipped'
                results.append(row)
                print('  {:4s} {:6s} D={:>9,}: {:>10s} ms  peak {:>10s} MB  [{}]'.format(
                    phase, method, dim, _fmt(row.get('ms_median', float('nan'))),
                    _fmt(row.get('peak_mb', float('nan'))), row['status']), flush=True)

    fields = ['phase', 'method', 'dim', 'rows', 'where', 'status', 'ms_median', 'ms_p25', 'ms_p75', 'n_reps',
              'peak_mb', 'state_mb', 'setup_ms', 'setup_peak_mb']
    base = os.path.join(args.out_dir, tag)
    with open(base + '.csv', 'w', newline='') as fw:
        writer = csv.DictWriter(fw, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, '') for k in fields})
    with open(base + '_meta.json', 'w') as fw:
        json.dump(dict(meta, exactness=checks, args=vars(args)), fw, indent=2)
    print(write_markdown(base + '.md', results, checks, meta))
    plot(base + '.png', results, meta)
    print('\nWrote {0}.csv, {0}.md, {0}.png, {0}_meta.json'.format(base))


if __name__ == '__main__':
    main()
