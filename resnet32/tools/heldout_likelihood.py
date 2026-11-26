import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import utils  # noqa: E402
from inversion import cov_models  # noqa: E402
from inversion.lcm import LCM  # noqa: E402

CIFAR_MEAN, CIFAR_STD = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
LOG2PI = math.log(2.0 * math.pi)
JITTER = 1e-5
GRIDS = {'lowrank': [2, 4, 8], 'blockdiag': [4, 8, 16], 'sparse': [1, 2, 4], 'shrinkage': ['oas', 0.1, 0.3]}
# Sums of Laplace chains: (number of chains, shared ordering). Shared: one learned ordering, one decay scale per
# chain (multi-scale; a Kalman scan with a K-dimensional state still gives the exact likelihood). Not shared: every
# chain learns its own coordinates (non-local dependencies; dense likelihood only).
CHAINS = {'mlcm_s1': (1, True), 'mlcm_s2': (2, True), 'mlcm_s4': (4, True), 'mlcm_i2': (2, False), 'mlcm_i4': (4, False)}
SHARED_SCALES = [1.0, 0.25, 4.0, 1.0 / 16]   # initial decay scale of chain k on the shared ordering
FAMILIES = {
    'channel': ['diag', 'lcm', 'lcm_fixed', 'lcm_perm', 'lowrank', 'blockdiag', 'sparse', 'shrinkage', 'full',
                'mlcm_s2', 'mlcm_s4', 'mlcm_i2', 'mlcm_i4'],
    'flat': ['diag', 'lcm', 'lcm_fixed', 'lcm_perm', 'lowrank', 'blockdiag', 'shrinkage',
             'mlcm_s1', 'mlcm_s2', 'mlcm_s4', 'mlcm_i2', 'mlcm_i4'],
}
NAMES = {'diag': 'diagonal', 'lcm': 'LCM (REMIX)', 'lcm_fixed': 'LCM, coordinates fixed',
         'lcm_perm': 'LCM, learned coordinates permuted', 'lowrank': 'low-rank + diag', 'blockdiag': 'block-diagonal',
         'sparse': 'sparse precision', 'shrinkage': 'dense + shrinkage', 'full': 'dense',
         'mlcm_s1': 'LCM, dense ML fit', 'mlcm_s2': '2 chains, shared ordering', 'mlcm_s4': '4 chains, shared ordering',
         'mlcm_i2': '2 chains, own orderings', 'mlcm_i4': '4 chains, own orderings'}
HPARAM_NAME = {'lowrank': 'rank', 'blockdiag': 'block', 'sparse': 'edges/C', 'shrinkage': 'shrinkage'}
# Strong-pair diagnostic: a pair is strong if |r| >= STRONG on the test data; a model reproduces it if its
# correlation has the same sign and at least CAPTURE times the magnitude.
STRONG, CAPTURE, FAR = 0.3, 0.5, 0.1
PAIR_TYPES = ('same channel, neighbouring pixels', 'same channel, distant pixels', 'same pixel, other channels',
              'other channel and pixel')
CHAIN_DIAG = ('lcm', 'lcm_fixed', 'mlcm_s1', 'mlcm_s2', 'mlcm_s4', 'mlcm_i2', 'mlcm_i4')   # flat diagnostic


def configs_of(families):
    return [(f, v) for f in families for v in GRIDS.get(f, [None])]


def config_name(family, value):
    return family if value is None else '{}={}'.format(family, value)


# ------------------------------------------------------------------------------------------------
# data and features
# ------------------------------------------------------------------------------------------------
def load_cifar100(data_path, train):
    import torchvision
    return torchvision.datasets.CIFAR100(root=data_path, train=train, download=False).data  # uint8 NHWC


def normalise(images):
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)) / torch.tensor(CIFAR_STD).view(1, 3, 1, 1)


def load_backbone(path, device):
    try:
        model = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:  # torch < 1.13
        model = torch.load(path, map_location='cpu')
    if not isinstance(model, torch.nn.Module):
        raise SystemExit('{} is not a pickled backbone (expected backbone_<task>.pkl written by dump_model)'.format(path))
    return model.to(device).eval()


class Moments:
    """Running first and second moments of the rows of (rows, C) blocks, in float64."""

    def __init__(self):
        self.n, self.s, self.ss = 0, None, None

    def add(self, x):
        x = x.double()
        if self.s is None:
            self.s, self.ss = x.sum(0), x.t() @ x
        else:
            self.s += x.sum(0)
            self.ss += x.t() @ x
        self.n += x.shape[0]


@torch.no_grad()
def extract(backbone, images, device, batch_size, stages, with_moments=True):
    """Moments of every BatchNorm input (pixels as rows), flattened outputs of the given stages and their
    (C, H, W) shapes."""
    bns = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)] if with_moments else []
    moments = [Moments() for _ in bns]
    flat = {name: [] for name in stages}
    shapes = {}

    def bn_hook(i):
        def hook(module, inp, out):
            x = inp[0]
            moments[i].add(x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]))
        return hook

    def stage_hook(name):
        def hook(module, inp, out):
            x = out[-1] if isinstance(out, (tuple, list)) else out  # Stage returns (block features, output)
            shapes[name] = tuple(x.shape[1:])
            flat[name].append(x.flatten(1).float().cpu())
        return hook

    hooks = [m.register_forward_hook(bn_hook(i)) for i, m in enumerate(bns)]
    hooks += [getattr(backbone, name).register_forward_hook(stage_hook(name)) for name in stages]
    try:
        for start in range(0, len(images), batch_size):
            backbone(normalise(images[start:start + batch_size]).to(device))
    finally:
        for h in hooks:
            h.remove()
    return moments, {name: torch.cat(v) for name, v in flat.items()}, shapes


# ------------------------------------------------------------------------------------------------
# sums of Laplace chains
# ------------------------------------------------------------------------------------------------
def chain_term(w, a, s):
    return torch.outer(w, w) * torch.exp(-s * torch.abs(a[:, None] - a[None, :]))


class MultiChainLCM(nn.Module):
    """Sigma = diag(softplus(u) + eps) + sum_k (w_k w_k^T) * exp(-s_k |a_k,i - a_k,j|). With one chain and the
    default initialisation it is inversion.lcm.LCM. Chains are switched on one at a time (`active`). For large D
    each chain's D x D term is recomputed in the backward pass instead of being stored."""

    def __init__(self, dim, chains, shared, eps=1e-6):
        super().__init__()
        self.dim, self.chains, self.shared, self.eps = dim, chains, shared, eps
        self.active = 1
        self.u_raw = nn.Parameter(torch.zeros(dim))
        w = torch.zeros(chains, dim)
        w[0] = 0.1
        self.w = nn.Parameter(w)
        self.a = nn.Parameter(torch.linspace(-1, 1, dim).repeat(1 if shared else chains, 1))
        self.log_s = nn.Parameter(torch.zeros(chains - 1)) if shared and chains > 1 else None

    def scale(self, k):
        return 1.0 if k == 0 or self.log_s is None else torch.exp(self.log_s[k - 1])

    def coords(self, k):
        return self.a[0] if self.shared else self.a[k]

    def diag_noise(self):
        return F.softplus(self.u_raw) + self.eps

    def covariance(self):
        cov = torch.diag(self.diag_noise())
        for k in range(self.active):
            if self.dim > 2048 and torch.is_grad_enabled():
                cov = cov + checkpoint(chain_term, self.w[k], self.coords(k), self.scale(k), use_reentrant=False)
            else:
                cov = cov + chain_term(self.w[k], self.coords(k), self.scale(k))
        return cov

    def correlation(self):
        cov = self.covariance()
        std = torch.sqrt(torch.diag(cov))
        R = cov / torch.clamp(torch.outer(std, std), min=self.eps)
        return R - torch.diag(torch.diag(R)) + torch.eye(self.dim, device=R.device, dtype=R.dtype)

    def n_params(self):
        return self.dim * (1 + self.chains + (1 if self.shared else self.chains)) + (self.chains - 1 if self.shared else 0)


def chain_parts(model):
    """(noise variances, [(loadings, coordinates, scale), ...]) of a scan LCM or a MultiChainLCM."""
    if isinstance(model, MultiChainLCM):
        return model.diag_noise(), [(model.w[k], model.coords(k), model.scale(k)) for k in range(model.active)]
    return F.softplus(model.u_raw) + 1e-5, [(model.w, model.a, 1.0)]   # efficient_inversion LCM (scan)


def fit_chains_corr(target, chains, shared, steps=200, lr=0.01):
    """Frobenius fit to a correlation, as utils.fit_lcm_correlation (same optimiser, steps and start, so one chain
    reproduces REMIX's LCM). Chains are added one at a time: chain k starts from the leading eigenvector of the
    remaining residual, then all active chains are refitted for `steps` Adam steps."""
    dim = target.shape[0]
    model = MultiChainLCM(dim, chains, shared)
    for k in range(chains):
        if k > 0:
            with torch.no_grad():
                evals, evecs = torch.linalg.eigh((target - model.correlation()).double())
                v = evecs[:, -1].float()
                model.active = k + 1
                model.w[k] = math.sqrt(float(evals[-1].clamp_min(1e-4))) * v
                if shared:
                    model.log_s[k - 1] = math.log(SHARED_SCALES[k])
                else:   # nearly equal coordinates: the new chain starts close to a rank-one factor
                    span = float(v.max() - v.min()) or 1.0
                    model.a[k] = 0.1 * (2.0 * (v - v.min()) / span - 1.0)
        params = [model.a, model.w, model.u_raw] + ([model.log_s] if model.log_s is not None and k > 0 else [])
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            F.mse_loss(model.correlation(), target).backward()
            opt.step()
    model.eval()
    return model


def flat_orders(shape, keep_idx, n):
    """Index orders of the kept dimensions of a (C, H, W) map: channel-major raster (c, h, w), pixel-major
    (h, w, c), then (c, w, h) and (w, h, c)."""
    C, H, W = shape
    idx = keep_idx.long()
    c, h, w = idx // (H * W), (idx % (H * W)) // W, idx % W
    keys = [c * H * W + h * W + w, (h * W + w) * C + c, c * H * W + w * H + h, (w * H + h) * C + c]
    return [torch.argsort(k) for k in keys[:n]]


def fit_chains_ml(z_tr, z_va, chains, shared, shape, keep_idx, args, seed, log, tag):
    """Maximum likelihood on the full training second moment with a dense Cholesky (float64). Chain k starts from
    order k of flat_orders (gaps -log|corr| of consecutive dimensions, as the scan LCM)."""
    n, dim = z_tr.shape
    device = z_tr.device
    torch.manual_seed(seed)
    S = (z_tr.t() @ z_tr).double().div_(n)
    model = MultiChainLCM(dim, chains, shared).to(device)
    model.active = chains
    with torch.no_grad():
        for k, perm in enumerate(flat_orders(shape, keep_idx, 1 if shared else chains)):
            perm = perm.to(device)
            zp = z_tr[:, perm]
            gaps = -torch.log((zp[:, 1:] * zp[:, :-1]).mean(0).abs().clamp(1e-3, 0.999))
            sorted_coords = torch.cat([gaps.new_zeros(1), torch.cumsum(gaps, 0)])
            coords = torch.empty_like(sorted_coords)
            coords[perm] = sorted_coords - sorted_coords.mean()
            model.a[k].copy_(coords)
        model.u_raw.fill_(math.log(math.expm1(0.5)))
        model.w.fill_(math.sqrt(0.5 / chains))
        if model.log_s is not None:
            model.log_s.copy_(torch.log(torch.tensor(SHARED_SCALES[1:chains], device=device)))
    first = [model.u_raw, model.w] + ([model.log_s] if model.log_s is not None else [])
    opt = torch.optim.Adam([{'params': first, 'lr': args.lcm_lr}, {'params': [model.a], 'lr': args.lcm_lr_a}])
    best, best_state, curve = -float('inf'), copy.deepcopy(model.state_dict()), []
    for step in range(args.ml_steps):
        cov = model.covariance().double()
        cov.diagonal().add_(JITTER)
        chol, info = torch.linalg.cholesky_ex(cov)
        del cov
        if int(info) > 0:
            log('      {} step {}: covariance not positive definite; keeping the best state'.format(tag, step + 1))
            break
        loss = 0.5 * (2.0 * torch.log(torch.diagonal(chol)).sum() + torch.cholesky_solve(S, chol).diagonal().sum()) / dim
        opt.zero_grad()
        loss.backward()
        opt.step()
        del chol, loss
        if (step + 1) % args.ml_eval_every == 0 or step + 1 == args.ml_steps:
            val = mean_ll(dense_chain_ll(model), z_va, args.chunk)
            curve.append(val)
            log('      {} step {}: val LL/dim {:.4f}'.format(tag, step + 1, val))
            if val > best:
                best, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    del S
    return model, {'val_curve': curve}


@torch.no_grad()
def dense_chain_ll(model):
    dim = model.dim
    cov = model.covariance().double()
    cov.diagonal().add_(JITTER)
    chol = torch.linalg.cholesky(cov)
    del cov
    logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()

    def ll(x):
        t = torch.linalg.solve_triangular(chol, x.double().t(), upper=False)
        return -0.5 * (dim * LOG2PI + logdet + (t ** 2).sum(0))
    return ll


# ------------------------------------------------------------------------------------------------
# per-channel features: everything follows from second moments
# ------------------------------------------------------------------------------------------------
def standardised(m_train, m_eval):
    """Train correlation R and the eval second moment about the train mean, both in train-standardised units.
    On the CPU: the per-channel models are small and are built on the CPU."""
    mu = m_train.s.cpu() / m_train.n
    cov = m_train.ss.cpu() / m_train.n - torch.outer(mu, mu)
    sd = cov.diagonal().clamp_min(1e-12).sqrt()
    me = m_eval.s.cpu() / m_eval.n
    second = m_eval.ss.cpu() / m_eval.n - torch.outer(mu, me) - torch.outer(me, mu) + torch.outer(mu, mu)
    scale = torch.outer(sd, sd)
    return cov / scale, second / scale


def own_correlation(m):
    mu = m.s.cpu() / m.n
    cov = m.ss.cpu() / m.n - torch.outer(mu, mu)
    sd = cov.diagonal().clamp_min(1e-12).sqrt()
    return cov / torch.outer(sd, sd)


def ll_from_moments(corr, second):
    """Mean log-likelihood per row and dimension of N(0, corr) for data with second moment `second`."""
    dim = corr.shape[0]
    chol = torch.linalg.cholesky(corr + JITTER * torch.eye(dim, dtype=corr.dtype))
    logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
    trace = torch.cholesky_solve(second, chol).diagonal().sum()
    return float(-0.5 * (dim * LOG2PI + logdet + trace) / dim)


def reproduced(model_corr, ref, strong):
    return strong & (torch.sign(model_corr) == torch.sign(ref)) & (model_corr.abs() >= CAPTURE * ref.abs())


def fit_channel(family, value, R, n_images, seed, cache, chain_steps):
    """Correlation of one layer fitted exactly as in the continual-learning runs (cov_ablation)."""
    dim = R.shape[0]
    R32 = R.float()
    if family == 'diag':
        return torch.eye(dim, dtype=torch.float64), 0
    if family in ('lcm', 'lcm_perm'):
        if 'lcm' not in cache:
            model = LCM(dim)
            utils.fit_lcm_correlation(model, R32)
            cache['lcm'] = model
        model = cache['lcm']
        if family == 'lcm_perm':
            model = copy.deepcopy(model)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                model.a.copy_(model.a[torch.randperm(dim, generator=g)])
        return model.correlation().detach().double(), cov_models.n_params(model)
    if family in CHAINS:
        chains, shared = CHAINS[family]
        model = fit_chains_corr(R32, chains, shared, steps=chain_steps)
        return model.correlation().detach().double(), model.n_params()
    if family == 'lcm_fixed':
        model = cov_models.LCMFixedCoords(dim)
        model.fit(R32)
    else:
        kwargs = {'lowrank': {'rank': value}, 'blockdiag': {'block': value}, 'sparse': {'edges_per_dim': value},
                  'shrinkage': {'shrinkage': value}}.get(family, {})
        model = cov_models.build_cov_model(family, dim, **kwargs)
        model.fit(R32, ctx={'n_samples': n_images})
    model.eval()
    return model.correlation().detach().double(), cov_models.n_params(model)


def evaluate_channel(configs, moments, n_images, seed, chain_steps, log):
    """{config: {'val', 'test': mean LL/dim per channel group, 'params_c64', 'pairs'}} over all BatchNorm layers.
    'pairs' counts, over all layers, the strong test correlations a model reproduces (see STRONG)."""
    m_tr, m_va, m_te = moments
    out = {c: {'val': {}, 'test': {}, 'params_c64': [],
               'pairs': {'total': 0, 'strong': 0, 'captured': 0, 'missed_by_lcm': 0, 'recovered': 0, 'far': 0}}
           for c in configs}
    per_layer = {c: {'val': [], 'test': [], 'dim': []} for c in configs}
    for layer in range(len(m_tr)):
        R, S_va = standardised(m_tr[layer], m_va[layer])
        _, S_te = standardised(m_tr[layer], m_te[layer])
        R_te = own_correlation(m_te[layer])
        dim = R.shape[0]
        strong = torch.triu(torch.ones(dim, dim, dtype=torch.bool), 1) & (R_te.abs() >= STRONG)
        cache, corrs = {}, {}
        for c in configs:
            corr, n_par = fit_channel(c[0], c[1], R, n_images, seed + layer, cache, chain_steps)
            corrs[c] = corr
            per_layer[c]['val'].append(ll_from_moments(corr, S_va))
            per_layer[c]['test'].append(ll_from_moments(corr, S_te))
            per_layer[c]['dim'].append(dim)
            if dim == 64:
                out[c]['params_c64'].append(n_par)
        lcm_cap = reproduced(corrs[('lcm', None)], R_te, strong) if ('lcm', None) in corrs else None
        if 'lcm' in cache:
            a = cache['lcm'].a.detach().double()
            far = strong & (torch.exp(-torch.abs(a[:, None] - a[None, :])) < FAR)
        for c in configs:
            cap = reproduced(corrs[c], R_te, strong)
            p = out[c]['pairs']
            p['total'] += dim * (dim - 1) // 2
            p['strong'] += int(strong.sum())
            p['captured'] += int(cap.sum())
            if lcm_cap is not None:
                p['missed_by_lcm'] += int((strong & ~lcm_cap).sum())
                p['recovered'] += int((cap & ~lcm_cap).sum())
                if c == ('lcm', None):
                    p['far'] += int(far.sum())
        log('    channel layer {:2d} (C={}) done'.format(layer, dim))
    for c in configs:
        dims = np.array(per_layer[c]['dim'])
        for split in ('val', 'test'):
            vals = np.array(per_layer[c][split])
            out[c][split] = {'C={}'.format(d): float(vals[dims == d].mean()) for d in sorted(set(dims.tolist()))}
            out[c][split]['all'] = float(vals.mean())
        out[c]['params_c64'] = float(np.mean(out[c]['params_c64'])) if out[c]['params_c64'] else float('nan')
    return out


# ------------------------------------------------------------------------------------------------
# flattened features
# ------------------------------------------------------------------------------------------------
def load_scan_lcm(path):
    spec = importlib.util.spec_from_file_location('scan_lcm', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LCM


@torch.no_grad()
def mean_ll(fn, z, chunk):
    total = 0.0
    for start in range(0, z.shape[0], chunk):
        total += float(fn(z[start:start + chunk]).sum())
    return total / (z.shape[0] * z.shape[1])


def fit_dense(z, value):
    n = z.shape[0]
    R = (z.t() @ z).double().div_(n)
    R.diagonal().fill_(1.0)   # z is standardised with the training statistics
    rho = cov_models.oas_shrinkage(R, n) if value == 'oas' else float(value)
    R.mul_(1.0 - rho)
    R.diagonal().add_(rho + JITTER)
    chol = torch.linalg.cholesky(R)
    del R
    logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()

    def ll(x):
        t = torch.linalg.solve_triangular(chol, x.double().t(), upper=False)
        return -0.5 * (x.shape[1] * LOG2PI + logdet + (t ** 2).sum(0))
    return ll, {'shrinkage': rho}


def fit_blockdiag(z, block):
    n, dim = z.shape
    main = dim - dim % block   # dimensions left over after dropping constant ones form one smaller block
    zb = z[:, :main].reshape(n, main // block, block)
    cov = torch.einsum('nkb,nkc->kbc', zb, zb).double() / n
    cov = cov + JITTER * torch.eye(block, dtype=cov.dtype, device=cov.device)
    chol = torch.linalg.cholesky(cov)
    logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum()
    tail = None
    if main < dim:
        zt = z[:, main:].double()
        tail = torch.linalg.cholesky(zt.t() @ zt / n + JITTER * torch.eye(dim - main, dtype=torch.float64, device=z.device))
        logdet = logdet + 2.0 * torch.log(torch.diagonal(tail)).sum()

    def ll(x):
        xb = x[:, :main].double().reshape(x.shape[0], main // block, block).permute(1, 2, 0)
        quad = (torch.linalg.solve_triangular(chol, xb, upper=False) ** 2).sum((0, 1))
        if tail is not None:
            quad = quad + (torch.linalg.solve_triangular(tail, x[:, main:].double().t(), upper=False) ** 2).sum(0)
        return -0.5 * (dim * LOG2PI + logdet + quad)
    return ll, {}


def fa_ll(x, W, psi):
    dim, k = W.shape
    Wp = W / psi[:, None]
    chol = torch.linalg.cholesky(torch.eye(k, dtype=W.dtype, device=W.device) + W.t() @ Wp)
    logdet = torch.log(psi).sum() + 2.0 * torch.log(torch.diagonal(chol)).sum()
    t = torch.linalg.solve_triangular(chol, (x @ Wp).t(), upper=False)
    return -0.5 * (dim * LOG2PI + logdet + (x ** 2 / psi).sum(1) - (t ** 2).sum(0))


def fit_lowrank(z, rank, iters):
    """Factor analysis Sigma = W W^T + diag(psi) by EM (maximum likelihood), initialised with PPCA."""
    n, dim = z.shape
    _, s, V = torch.pca_lowrank(z, q=rank, center=False, niter=4)
    lam = s ** 2 / n
    noise = ((z ** 2).sum() / n - lam.sum()) / max(dim - rank, 1)
    W = V * (lam - noise).clamp_min(1e-6).sqrt()
    second = (z ** 2).sum(0) / n
    psi = (second - (W ** 2).sum(1)).clamp_min(1e-3)
    eye = torch.eye(rank, dtype=z.dtype, device=z.device)
    for _ in range(iters):
        Wp = W / psi[:, None]
        Minv = torch.linalg.inv(eye + W.t() @ Wp)
        Ez = z @ Wp @ Minv                       # E[h | x], (n, k)
        Ezz = n * Minv + Ez.t() @ Ez             # sum_n E[h h^T | x]
        XEz = z.t() @ Ez                         # (D, k)
        W = XEz @ torch.linalg.inv(Ezz)
        psi = (second - (W * XEz).sum(1) / n).clamp_min(1e-4)
    return (lambda x: fa_ll(x, W, psi)), {}


def fit_scan_lcm(ScanLCM, z_tr, z_va, fixed, args, seed, log):
    """Maximum likelihood with the exact Kalman-scan likelihood. Coordinates start in raster order with
    gaps -log|corr| of neighbouring dimensions (equal gaps and frozen for the fixed-coordinate variant)."""
    n, dim = z_tr.shape
    device = z_tr.device
    torch.manual_seed(seed)
    model = ScanLCM(dim).to(device)
    with torch.no_grad():
        gaps = -torch.log((z_tr[:, 1:] * z_tr[:, :-1]).mean(0).abs().clamp(1e-3, 0.999))
        if fixed:
            gaps = gaps.median().expand(dim - 1).clone()
        a = torch.cat([gaps.new_zeros(1), torch.cumsum(gaps, 0)])
        model.a.copy_(a - a.mean())
        model.w.fill_(math.sqrt(0.5))
        model.u_raw.fill_(math.log(math.expm1(0.5)))
    model.mu = torch.zeros(1, dim, device=device)
    groups = [{'params': [model.u_raw, model.w], 'lr': args.lcm_lr}]
    if fixed:
        model.a.requires_grad_(False)
    else:
        groups.append({'params': [model.a], 'lr': args.lcm_lr_a})
    opt = torch.optim.Adam(groups)
    best, best_state, curve = -float('inf'), None, []
    for epoch in range(args.lcm_epochs):
        order = torch.randperm(n, device=device)
        for start in range(0, n, args.lcm_batch):
            loss = model.nll(z_tr[order[start:start + args.lcm_batch]]) / dim
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = mean_ll(lambda x: scan_rows_ll(model, x), z_va, args.chunk)
        curve.append(val)
        log('      {} epoch {}: val LL/dim {:.4f}'.format('lcm_fixed' if fixed else 'lcm', epoch + 1, val))
        if val > best:
            best, best_state = val, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, {'val_curve': curve}


@torch.no_grad()
def correlation_rows(parts, start, end):
    """Rows start:end of the correlation of a chain model, without forming the whole matrix."""
    noise, chains = parts
    var = noise.clone()
    block = torch.zeros(end - start, noise.shape[0], device=noise.device, dtype=noise.dtype)
    for w, a, s in chains:
        var += w ** 2
        block += w[start:end, None] * w[None, :] * torch.exp(-s * torch.abs(a[start:end, None] - a[None, :]))
    rows = torch.arange(start, end, device=noise.device)
    block[rows - start, rows] += noise[start:end]
    sd = var.sqrt()
    return block / (sd[start:end, None] * sd[None, :])


@torch.no_grad()
def flat_pairs(models, z_te, shape, keep_idx, chunk):
    """Strong test correlations of a flattened map, split by PAIR_TYPES, and how many each chain model reproduces.
    {config: {type: {'strong', 'captured', 'missed_by_lcm', 'recovered', 'far'}}}."""
    device = z_te.device
    n, dim = z_te.shape
    zc = z_te - z_te.mean(0)
    sd = zc.pow(2).mean(0).clamp_min(1e-12).sqrt()
    C, H, W = shape
    idx = keep_idx.long().to(device)
    ch, hh, ww = idx // (H * W), (idx % (H * W)) // W, idx % W
    parts = {c: chain_parts(m) for c, m in models.items()}
    lcm_key = ('lcm', None) if ('lcm', None) in parts else None
    out = {c: {t: {'strong': 0, 'captured': 0, 'missed_by_lcm': 0, 'recovered': 0, 'far': 0} for t in PAIR_TYPES}
           for c in models}
    cols = torch.arange(dim, device=device)
    for start in range(0, dim, chunk):
        end = min(start + chunk, dim)
        rows = cols[start:end]
        ref = (zc[:, start:end].t() @ zc) / n / (sd[start:end, None] * sd[None, :])
        strong = (cols[None, :] > rows[:, None]) & (ref.abs() >= STRONG)
        same_c = ch[start:end, None] == ch[None, :]
        same_px = (hh[start:end, None] == hh[None, :]) & (ww[start:end, None] == ww[None, :])
        near = ((hh[start:end, None] - hh[None, :]).abs() <= 1) & ((ww[start:end, None] - ww[None, :]).abs() <= 1)
        kinds = [same_c & near, same_c & ~near, ~same_c & same_px, ~same_c & ~same_px]
        lcm_cap = reproduced(correlation_rows(parts[lcm_key], start, end).float(), ref, strong) if lcm_key else None
        far = None
        if lcm_key:
            a = parts[lcm_key][1][0][1]
            far = torch.exp(-torch.abs(a[start:end, None] - a[None, :])) < FAR
        for c, p in parts.items():
            cap = lcm_cap if c == lcm_key else reproduced(correlation_rows(p, start, end).float(), ref, strong)
            for t, kind in zip(PAIR_TYPES, kinds):
                s = strong & kind
                o = out[c][t]
                o['strong'] += int(s.sum())
                o['captured'] += int((cap & kind).sum())
                if lcm_cap is not None:
                    o['missed_by_lcm'] += int((s & ~lcm_cap).sum())
                    o['recovered'] += int((cap & kind & ~lcm_cap).sum())
                    if c == lcm_key:
                        o['far'] += int((s & far).sum())
    return out


def evaluate_flat(configs, feats, shapes, args, ScanLCM, seed, log):
    """{config: {'val', 'test': mean LL/dim per stage, 'info', 'pairs'}} for flattened stage outputs."""
    out = {c: {'val': {}, 'test': {}, 'info': {}, 'pairs': {}} for c in configs}
    device = torch.device(args.device)
    for stage, (x_tr, x_va, x_te) in feats.items():
        mu, sd = x_tr.mean(0), x_tr.std(0, unbiased=False)
        keep = sd > 1e-6   # constant dimensions carry no information about correlations
        keep_idx = torch.nonzero(keep).squeeze(1)
        z_tr, z_va, z_te = [((x[:, keep] - mu[keep]) / sd[keep]).to(device) for x in (x_tr, x_va, x_te)]
        dim = z_tr.shape[1]
        log('    flat {}: D={} ({} constant dimensions dropped)'.format(stage, dim, int((~keep).sum())))
        cache, chain_models = {}, {}
        for c in configs:
            family, value = c
            start = time.time()
            if family == 'diag':
                fn, info = (lambda x: -0.5 * (x.shape[1] * LOG2PI + (x ** 2).sum(1))), {}
            elif family == 'shrinkage':
                fn, info = fit_dense(z_tr, value)
            elif family == 'blockdiag':
                fn, info = fit_blockdiag(z_tr, value)
            elif family == 'lowrank':
                fn, info = fit_lowrank(z_tr, value, args.fa_iters)
            elif family in ('lcm', 'lcm_perm', 'lcm_fixed'):
                key = 'lcm_fixed' if family == 'lcm_fixed' else 'lcm'
                if key not in cache:
                    cache[key] = fit_scan_lcm(ScanLCM, z_tr, z_va, family == 'lcm_fixed', args, seed, log)
                model, info = cache[key]
                if family == 'lcm_perm':
                    model = copy.deepcopy(model)
                    g = torch.Generator().manual_seed(seed)
                    with torch.no_grad():
                        model.a.copy_(model.a[torch.randperm(dim, generator=g).to(model.a.device)])
                    info = {}
                fn = (lambda m: (lambda x: scan_rows_ll(m, x)))(model)
                if family != 'lcm_perm':
                    chain_models[c] = model
            elif family in CHAINS:
                chains, shared = CHAINS[family]
                model, info = fit_chains_ml(z_tr, z_va, chains, shared, shapes[stage], keep_idx, args, seed, log, family)
                fn = dense_chain_ll(model)
                chain_models[c] = model
            else:
                raise ValueError(family)
            out[c]['val'][stage] = mean_ll(fn, z_va, args.chunk)
            out[c]['test'][stage] = mean_ll(fn, z_te, args.chunk)
            out[c]['info'][stage] = dict(info, fit_sec=round(time.time() - start, 2), dim=dim)
            log('      {:<16s} val {:.4f}  test {:.4f}  ({:.1f}s)'.format(
                config_name(*c), out[c]['val'][stage], out[c]['test'][stage], time.time() - start))
            fn = None
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        if chain_models and not args.no_pairs:
            start = time.time()
            pairs = flat_pairs({c: m for c, m in chain_models.items() if c[0] in CHAIN_DIAG}, z_te, shapes[stage],
                               keep_idx, args.pairs_chunk)
            for c, p in pairs.items():
                out[c]['pairs'][stage] = p
            log('      strong-pair diagnostic ({:.1f}s)'.format(time.time() - start))
        del z_tr, z_va, z_te, cache, chain_models
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    for c in configs:
        for split in ('val', 'test'):
            out[c][split]['all'] = float(np.mean([v for k, v in out[c][split].items()]))
    return out


def scan_rows_ll(model, x):
    # log_likelihood() returns the batch mean of the per-row sums; mean_ll only needs the total
    return model.log_likelihood(x).expand(x.shape[0])


def params_flat(family, value):
    if family in ('lcm', 'lcm_perm'):
        return 3.0
    if family == 'lcm_fixed':
        return 2.0
    if family in CHAINS:
        chains, shared = CHAINS[family]
        return float(chains + 2) if shared else float(2 * chains + 1)
    if family == 'lowrank':
        return value + 1.0
    if family == 'blockdiag':
        return (value - 1) / 2.0
    return 0.0 if family == 'diag' else float('nan')


# ------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------
SPLITS = ('train', 'val', 'test')


def run_part(part, extracted, n_train, args, ScanLCM, log):
    """Scores of every configuration for one part, in a JSON-friendly form."""
    keep = lambda fams: [f for f in fams if args.families is None or f in args.families or f == 'diag']
    if part == 'channel':
        mode, configs = 'channel', configs_of(keep(FAMILIES['channel']))
        res = evaluate_channel(configs, [extracted[s][0] for s in SPLITS], n_train, args.split_seed,
                               args.chain_steps, log)
    else:
        mode, configs = 'flat', configs_of(keep(FAMILIES['flat']))
        feats = {part: tuple(extracted[s][1][part] for s in SPLITS)}
        res = evaluate_flat(configs, feats, extracted['train'][2], args, ScanLCM, args.split_seed, log)
    results = {}
    for c in configs:
        entry = {'family': c[0], 'value': c[1]}
        if mode == 'channel':
            entry.update(val=res[c]['val'], test=res[c]['test'], params=res[c]['params_c64'], pairs=res[c]['pairs'])
        else:
            params = params_flat(*c)
            entry.update(val=res[c]['val'][part], test=res[c]['test'][part], info=res[c]['info'][part],
                         params=None if np.isnan(params) else params)
            if part in res[c]['pairs']:
                entry['pairs'] = res[c]['pairs'][part]
        results[config_name(*c)] = entry
    return {'mode': mode, 'part': part, 'seed': args.seed, 'ckpt': args.ckpt, 'results': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True, help='backbone_<task>.pkl written by dump_model')
    parser.add_argument('--seed', type=int, required=True, help='seed of the run the backbone comes from (label)')
    parser.add_argument('--parts', nargs='+', default=['channel', 'stage_1', 'stage_2', 'stage_3'])
    parser.add_argument('--families', nargs='+', default=None, help='only these families (diag is always kept)')
    parser.add_argument('--data_path', default='/raid/NFS_SHARE/datasets')
    parser.add_argument('--out_dir', default='heldout_likelihood')
    parser.add_argument('--overwrite', action='store_true', help='recompute parts that already have results')
    parser.add_argument('--n_train', type=int, default=20000)
    parser.add_argument('--n_val', type=int, default=5000)
    parser.add_argument('--n_test', type=int, default=10000)
    parser.add_argument('--split_seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=500)
    parser.add_argument('--chunk', type=int, default=500, help='rows per evaluation chunk (flattened features)')
    parser.add_argument('--fa_iters', type=int, default=100)
    parser.add_argument('--lcm_epochs', type=int, default=5)
    parser.add_argument('--lcm_batch', type=int, default=128)
    parser.add_argument('--lcm_lr', type=float, default=2e-2)
    parser.add_argument('--lcm_lr_a', type=float, default=2e-2)
    parser.add_argument('--chain_steps', type=int, default=200, help='Adam steps per added chain (per-channel fit)')
    parser.add_argument('--ml_steps', type=int, default=200, help='full-batch Adam steps (flattened multi-chain fit)')
    parser.add_argument('--ml_eval_every', type=int, default=25)
    parser.add_argument('--pairs_chunk', type=int, default=1024, help='rows per chunk of the strong-pair diagnostic')
    parser.add_argument('--no_pairs', action='store_true', help='skip the strong-pair diagnostic of flattened maps')
    parser.add_argument('--scan_lcm', default=os.path.join(os.path.dirname(ROOT), 'efficient_inversion', 'resnet34', 'lcm.py'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    part_dir = os.path.join(args.out_dir, 'parts')
    os.makedirs(part_dir, exist_ok=True)
    out_file = lambda part: os.path.join(part_dir, 'seed_{}_{}.json'.format(args.seed, part))
    todo = [p for p in args.parts if args.overwrite or not os.path.exists(out_file(p))]
    if not todo:
        print('All requested parts already done for seed {}; nothing to do.'.format(args.seed))
        return
    if not os.path.exists(args.ckpt):
        raise SystemExit('Missing checkpoint: {}'.format(args.ckpt))

    log_file = open(os.path.join(args.out_dir, 'log_seed_{}_{}.txt'.format(args.seed, '_'.join(todo))), 'a')

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + '\n')
        log_file.flush()

    device = torch.device(args.device)
    stages = [p for p in todo if p != 'channel']
    ScanLCM = load_scan_lcm(args.scan_lcm) if stages else None
    train_images, test_images = load_cifar100(args.data_path, True), load_cifar100(args.data_path, False)
    perm = np.random.RandomState(args.split_seed).permutation(len(train_images))
    splits = {'train': train_images[perm[:args.n_train]],
              'val': train_images[perm[args.n_train:args.n_train + args.n_val]],
              'test': test_images[:args.n_test]}
    log('==> held-out likelihood, backbone seed {} ({}): parts {}, {} train / {} val / {} test images'.format(
        args.seed, args.ckpt, todo, len(splits['train']), len(splits['val']), len(splits['test'])))

    backbone = load_backbone(args.ckpt, device)
    extracted = {s: extract(backbone, splits[s], device, args.batch_size, stages, 'channel' in todo) for s in SPLITS}
    del backbone
    for part in todo:
        start = time.time()
        result = run_part(part, extracted, len(splits['train']), args, ScanLCM, log)
        result['args'] = vars(args)
        result['minutes'] = round((time.time() - start) / 60.0, 1)
        tmp = out_file(part) + '.tmp'
        with open(tmp, 'w') as fw:
            json.dump(result, fw, indent=1)
        os.replace(tmp, out_file(part))
        log('    wrote {} ({:.1f} min)'.format(out_file(part), result['minutes']))
    log_file.close()


if __name__ == '__main__':
    main()
