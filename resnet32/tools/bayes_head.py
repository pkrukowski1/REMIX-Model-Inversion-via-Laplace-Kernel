# -*-coding:utf8-*-
"""Bayesian (Gaussian) heads on the penultimate features of a finished run (backbone_<t>.pkl, head_<t>.pkl from
--save_ckpt=1), against the trained linear head, after every task. ResNet-32, CIFAR-100, equal class priors.

After task t every seen class c has a mean and a covariance of its penultimate features (from each image and its
horizontal flip with --flip_stats 1, as AdaGauss), from one of six sources:
  oracle     real training images of every seen class under backbone_t (needs old data: a ceiling)
  stored     the class's training images under the backbone of the task that introduced it, never updated
             (exemplar-free; PMI already keeps a per-class mean and std of these features for its dream targets)
  shift      stored, with the means moved to every later backbone: at the end of task t a ridge map
             z_t - m_t ~ A (z_{t-1} - m_{t-1}) is fitted on task t's training images only (under backbone_{t-1} and
             backbone_t), A = (C_no + r v I)(C_oo + r v I)^-1, v = mean feature variance, r in --ridges
             (0: least squares, large: A -> I); mu <- A mu + m_t - A m_{t-1}
  transport  shift, and Sigma <- A Sigma A^T + Sigma_res (Sigma_res: covariance of the map's residuals)
  adapter    stored, moved as in AdaGauss (Rypesc et al., NeurIPS 2024; adapt_distributions in its code): at the end of
             task t an adapter psi: z_{t-1} -> z_t (Linear(S, 32 S), GELU, Linear(32 S, S)) is trained on task t's
             training images only (PMI's crop-and-flip augmentation, --adapter_views precomputed views) with a squared
             error + L_AC (L_AC = -(1/S) sum_i min(a_i, 1), a = diagonal of the Cholesky factor of the batch
             covariance of psi's outputs), SGD lr 0.01, momentum 0.9, weight decay 5e-4, 100 epochs; then N = 10000
             samples of every stored N(mu_c, Sigma_c) go through psi and give the new mean and covariance.
             --adapter_mode calibrated (default): squared norm summed over dimensions, lr / 10 after epochs 45 and 90,
             standardised features, L_AC in units where the new features just satisfy its condition (AdaGauss's
             backbone is trained with L_AC, PMI's is not). --adapter_mode code: AdaGauss's code exactly (mse_loss
             averaged over all entries, gradient norm clipped at 1, lr / 10 after epochs 30, 60 and 90, raw
             features). If a loss diverges, the adapter is retrained with a ten times smaller learning rate (logged).
             Only the adaptation step is reproduced, on the run's backbones.
  mix        means moved by the ridge map (shift), covariances by the adapter: samples of the stored Gaussian go
             through psi and only the covariance of the mapped set is kept
Covariance families: the same means and variances, only the correlation differs. Each is projected back into its
family after every transport, so a class never keeps more numbers than its family allows (D = feature dimension):
  diag     R = I                                                         2D numbers per class
  lcm      R = REMIX's LCM fitted to the class correlation               5D (mean, variance, LCM)
  lowrank  R = U U^T + diag, U: the top --rank principal factors        (2 + rank) D; rank 3 matches the LCM
  full     R = the class correlation                                     D + D(D+1)/2
  full>T    the full covariance, shrunk towards a structure T fitted to it when classifying instead of towards the
             scaled identity: (1 - g) Sigma + g T, T = its diagonal, its LCM or its low-rank fit (--targets); T keeps
             the variances, so only the correlations are shrunk. Stores the same numbers as full.
Matrix-free families (--mf_families, 'mf-' in the results): no D x D matrix of a class is ever formed. A class keeps
its mean and its family's parameters, fitted by maximum likelihood (instead of projected) whenever its statistics
are made or moved:
  mf-diag     the sample variances                                                   2D numbers per class
  mf-lcm      Sigma = diag(u) + diag(w) K(a) diag(w), K_ij = exp(-|a_i - a_j|) (REMIX's LCM in covariance units),
              exact likelihood by a Kalman filter along the sorted coordinates (the latent is an
              Ornstein-Uhlenbeck process), Adam (--mf_steps, --mf_lr). A new class starts from a greedy correlation
              chain (--mf_order chain: each coordinate is attached to the end of the chain it is most correlated
              with; O(n D^2) time, O(D) memory) or from the raster order of tools/heldout_likelihood.py
              (--mf_order raster); gaps -log|corr| of neighbours, w^2 = u = 1/2 (chain: signs of w follow the
              neighbours' correlations)                                              4D (mean, u, w, a)
  mf-lowrank  factor analysis Sigma = diag(psi) + L L^T (L: D x --rank) by EM from PPCA, as heldout_likelihood;
              likelihood by Woodbury                                                 (2 + rank) D
  Draws cost O(D) each (an Ornstein-Uhlenbeck path, or rank factors), so moving a class goes through samples:
  N samples of its Gaussian through the adapter (adapter, mix) or through the ridge map plus residual noise
  (transport, instead of A Sigma A^T + Sigma_res), then the family is refitted to them, starting from the class's
  previous parameters (the oracle starts from the previous task's oracle fit). Shrinkage and AdaGauss's
  normalisation stay in the family ((1 - g) Sigma + g s I: noise (1 - g) u + g s, loadings sqrt(1 - g) w), so the
  heads are exact. The drift maps (ridge map, adapter) are shared by all classes and are not class statistics.
Heads; every covariance is shrunk as (1 - g) Sigma + g tr(Sigma)/D I, g in --shrinks (AdaGauss classifies with
Sigma + 3 tr(Sigma)/D I, i.e. g = 0.75):
  linear   the trained head (reproduces accs.pkl)
  ncm      nearest class mean
  lda      one covariance for all classes, the mean of the full class covariances (D(D+1)/2 numbers in total)
  maha     Mahalanobis distance to the class mean (no log-determinant; AdaGauss's Bayes classifier)
  nmaha    AdaGauss's --normalize: the same distance between the L2-normalised feature and the L2-normalised class
           mean, with the shrunk covariance scaled to a correlation matrix
  qda      Gaussian log-likelihood of the class
Real images are used for the statistics as an exemplar-free method would (each class only while its task is
trained) except in the oracle; the test images only for accuracy. For the full family, every moved source is also
compared with the oracle statistics of the old classes (mean error, relative covariance error), as AdaGauss's
adaptation evaluation does.

  python tools/bayes_head.py --run_dir <runs>/pmi/seed_1 --seed 1 --out_dir <out>/pmi    # one run
  python tools/bayes_head.py --summarize --root <out>                                    # tables over seeds
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import heldout_likelihood as hl  # noqa: E402
from continual_runner.class_cond import BatchedLCM  # noqa: E402

FAMILIES = ['diag', 'lcm', 'lowrank', 'full']
MF_FAMILIES = ['diag', 'lcm', 'lowrank']
SOURCES = ['oracle', 'stored', 'shift', 'transport', 'adapter', 'mix']
TARGETS = ['diag', 'lcm', 'lowrank']
HEADS = ['ncm', 'lda', 'maha', 'nmaha', 'qda']
SOURCE_NAME = {'oracle': 'oracle (ceiling)', 'stored': 'stored', 'shift': 'stored, means moved',
               'transport': 'stored, moved', 'adapter': 'stored, moved by adapter (AdaGauss)',
               'mix': 'means moved, covariances by adapter'}
FAMILY_NAME = {'diag': 'diagonal', 'lcm': 'LCM (REMIX)', 'lowrank': 'low-rank {} + diag', 'full': 'full',
               'shared': 'shared full', 'full>diag': 'full, shrunk to its diagonal',
               'full>lcm': 'full, shrunk to its LCM', 'full>lowrank': 'full, shrunk to its low-rank {}',
               'mf-diag': 'matrix-free diagonal', 'mf-lcm': 'matrix-free LCM, likelihood fit',
               'mf-lowrank': 'matrix-free low-rank {} + diag, likelihood fit'}
SHORT_NAME = {'diag': 'diagonal', 'lcm': 'LCM (REMIX)', 'lowrank': 'low-rank', 'full': 'full', 'mf-diag': 'mf diagonal',
              'mf-lcm': 'mf LCM', 'mf-lowrank': 'mf low-rank'}


# ------------------------------------------------------------------------------------------------
# data, features, statistics
# ------------------------------------------------------------------------------------------------
def load_data(data_path):
    import torchvision
    train = torchvision.datasets.CIFAR100(root=data_path, train=True, download=False)
    test = torchvision.datasets.CIFAR100(root=data_path, train=False, download=False)
    return train.data, np.asarray(train.targets), test.data, np.asarray(test.targets)


def read_order(path):
    with open(path) as fr:
        return [int(c) for c in fr.read().strip().split('\n')[0].split(',') if c.strip()]


def relabel(images, labels, order):
    """Images of the classes in the order; label = position in the order (as SeqCIFAR100)."""
    pos = {c: i for i, c in enumerate(order)}
    keep = np.isin(labels, order)
    return images[keep], np.array([pos[int(c)] for c in labels[keep]], dtype=np.int64)


def embed(backbone, head, x):
    """Penultimate features (the head's input to its classifiers) of normalised images."""
    return head.neck(head.pool(backbone(x))[:, :, 0, 0])


@torch.no_grad()
def features(backbone, head, images, device, batch_size, flip=False):
    """Penultimate features of uint8 images (horizontally flipped with flip=True), float32."""
    out = []
    for start in range(0, len(images), batch_size):
        x = hl.normalise(images[start:start + batch_size])
        out.append(embed(backbone, head, (torch.flip(x, dims=(3,)) if flip else x).to(device)))
    return torch.cat(out)


def augment(x, gen):
    """PMI's training augmentation of normalised images: RandomCrop(32, padding=4) with zero padding (it comes after
    Normalize in SeqCIFAR100), then RandomHorizontalFlip."""
    b, _, h, w = x.shape
    padded = F.pad(x, (4, 4, 4, 4))
    rows = (torch.randint(0, 9, (b,), generator=gen)[:, None] + torch.arange(h))[:, None, :, None]
    cols = (torch.randint(0, 9, (b,), generator=gen)[:, None] + torch.arange(w))[:, None, None, :]
    out = padded[torch.arange(b)[:, None, None, None], torch.arange(x.shape[1])[None, :, None, None], rows, cols]
    flip = torch.rand(b, generator=gen) < 0.5
    out[flip] = out[flip].flip(-1)
    return out


@torch.no_grad()
def view_pairs(prev, backbone, head, images, views, device, batch_size, gen):
    """Features of `views` augmented copies of the images under the previous and the current backbone,
    (views, n, D) each, float32."""
    old, new = [], []
    for _ in range(views):
        o, n = [], []
        for start in range(0, len(images), batch_size):
            x = augment(hl.normalise(images[start:start + batch_size]), gen).to(device)
            o.append(embed(prev, head, x))
            n.append(embed(backbone, head, x))
        old.append(torch.cat(o))
        new.append(torch.cat(n))
    return torch.stack(old), torch.stack(new)


def class_stats(z, y, n_classes):
    mus, covs = [], []
    for c in range(n_classes):
        x = z[y == c]
        d = x - x.mean(0)
        mus.append(x.mean(0))
        covs.append(d.t() @ d / (len(x) - 1))
    return torch.stack(mus), torch.stack(covs)


def principal_factors(corr, rank):
    evals, evecs = torch.linalg.eigh(corr)
    u = evecs[..., -rank:] * evals[..., -rank:].clamp_min(0).sqrt()[..., None, :]
    h = (u ** 2).sum(-1)
    u = u * torch.sqrt(torch.clamp((1 - 1e-3) / h.clamp_min(1e-12), max=1.0))[..., None]
    eye = torch.eye(corr.shape[-1], dtype=corr.dtype, device=corr.device)
    return (u @ u.transpose(-1, -2)) * (1 - eye) + eye


def project(covs, family, args):
    """Covariances of the family with the same variances, and the mean relative error of their correlations
    (||R_family - R||_F / ||R - I||_F: diag 1, full 0)."""
    if family == 'full':
        return covs, 0.0
    eye = torch.eye(covs.shape[-1], dtype=covs.dtype, device=covs.device)
    std = torch.sqrt(torch.diagonal(covs, dim1=-2, dim2=-1).clamp_min(1e-12))
    outer = std[:, :, None] * std[:, None, :]
    corr = (covs / outer) * (1 - eye) + eye
    if family == 'diag':
        r = eye.expand_as(corr)
    elif family == 'lcm':
        with torch.enable_grad():
            model = BatchedLCM(len(corr), corr.shape[-1]).to(corr.device).fit(corr.float(), epochs=args.lcm_epochs)
        with torch.no_grad():
            r = model.correlation().double()
    elif family == 'lowrank':
        r = principal_factors(corr, args.rank)
    else:
        raise ValueError(family)
    err = torch.linalg.norm(r - corr, dim=(-2, -1)) / torch.linalg.norm(corr - eye, dim=(-2, -1)).clamp_min(1e-12)
    return r * outer, float(err.mean())


def ridge_map(z_old, z_new, ridge):
    """A, b and the residual covariance of z_new ~ A z_old + b, penalty ridge * v * ||A - I||_F^2."""
    mo, mn = z_old.mean(0), z_new.mean(0)
    do, dn = z_old - mo, z_new - mn
    n = len(z_old)
    coo, cno = do.t() @ do / n, dn.t() @ do / n
    eye = torch.eye(coo.shape[0], dtype=coo.dtype, device=coo.device)
    v = torch.diagonal(coo).mean()
    a = torch.linalg.solve(coo + (ridge + 1e-6) * v * eye, (cno + ridge * v * eye).t()).t()
    res = dn - do @ a.t()
    res_cov = res.t() @ res / (n - 1)
    info = {'ridge': ridge, 'unexplained': float(torch.trace(res_cov) / torch.trace(dn.t() @ dn / (n - 1))),
            'dist_from_identity': float(torch.linalg.norm(a - eye) / torch.linalg.norm(eye))}
    return a, mn - a @ mo, res_cov, info


def anti_collapse(z, beta=1.0):
    """AdaGauss Eq. 2: -(1/S) sum_i min(a_i, beta), a = diagonal of the Cholesky factor of the batch covariance
    (float64; a numerically singular batch gets a larger jitter, relative to its mean variance)."""
    d = (z - z.mean(0)).double()
    cov = d.t() @ d / (len(z) - 1)
    eye = torch.eye(z.shape[1], dtype=torch.float64, device=z.device)
    scale = torch.diagonal(cov).mean().detach()
    for jitter in (1e-6, 1e-6 * scale, 1e-3 * scale):
        chol, info = torch.linalg.cholesky_ex(cov + jitter * eye)
        if int(info) == 0:
            break
    return -torch.clamp(torch.diagonal(chol), max=beta).mean().to(z.dtype)


class Adapter(torch.nn.Module):
    """psi: R^S -> R^S (two linear layers, hidden width mult * S, GELU); residual=True adds the input."""

    def __init__(self, dim, mult, residual=False):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(dim, mult * dim), torch.nn.GELU(), torch.nn.Linear(mult * dim, dim))
        self.residual = residual

    def forward(self, x):
        return x + self.net(x) if self.residual else self.net(x)


def train_adapter(z_old, z_new, args, seed, ac_scale=1.0):
    """AdaGauss Eq. 4 on (views, n, D) feature pairs of the current task: epoch e uses view e mod views; the
    anti-collapse loss sees the outputs times ac_scale. If the loss stops being finite, training restarts with a ten
    times smaller learning rate (model.lr: the one used)."""
    lr = args.adapter_lr
    for _ in range(4):
        model = fit_adapter(z_old, z_new, args, seed, lr, ac_scale)
        if model is not None:
            model.lr = lr
            return model
        lr *= 0.1
    raise RuntimeError('adapter training diverged down to lr {:g}'.format(lr * 10))


def fit_adapter(z_old, z_new, args, seed, lr, ac_scale):
    """mode code (AdaGauss's code): mean squared error over all entries, gradient norm clipped at 1, lr / 10 after
    30%, 60% and 90% of the epochs; mode calibrated: squared norm summed over dimensions, no clipping, lr / 10 after
    45% and 90%."""
    code = args.adapter_mode == 'code'
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    views, n, dim = z_old.shape
    model = Adapter(dim, args.adapter_mult, bool(args.adapter_residual)).to(z_old.device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    epochs = args.adapter_epochs
    marks = (0.3, 0.6, 0.9) if code else (0.45, 0.9)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(m * epochs) for m in marks], 0.1)
    bs = min(args.adapter_batch, n)
    with torch.enable_grad():
        for epoch in range(epochs):
            zo, zn = z_old[epoch % views], z_new[epoch % views]
            perm = torch.randperm(n, generator=gen).to(z_old.device)
            for start in range(0, n - bs + 1, bs):
                idx = perm[start:start + bs]
                out = model(zo[idx])
                err = (out - zn[idx]) ** 2
                loss = err.mean() if code else err.sum(1).mean()
                if args.adapter_ac:
                    loss = loss + args.adapter_ac * anti_collapse(out * ac_scale)
                if not torch.isfinite(loss):
                    return None
                opt.zero_grad()
                loss.backward()
                if code:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
    return model.eval()


def chol_diag(z):
    d = (z - z.mean(0)).double()
    eye = torch.eye(z.shape[1], dtype=torch.float64, device=z.device)
    return torch.diagonal(torch.linalg.cholesky(d.t() @ d / (len(z) - 1) + 1e-6 * eye))


class Calibrated(torch.nn.Module):
    """The adapter in feature units: z_t = m_n + s_t * net((z_{t-1} - m_o) / s_o); s_n: unit of the anti-collapse loss."""

    def __init__(self, net, m_o, s_o, m_n, s_t, s_n):
        super().__init__()
        self.net, self.lr = net, getattr(net, 'lr', None)
        for name, value in (('m_o', m_o), ('s_o', s_o), ('m_n', m_n), ('s_t', s_t), ('s_n', s_n)):
            self.register_buffer(name, value.float())

    def forward(self, x):
        return self.m_n + self.s_t * self.net((x - self.m_o) / self.s_o)


def drift_adapter(prev, backbone, head, images, z_old, z_new, args, device, seed):
    """AdaGauss's adapter for one task. Mode code: on the raw features, as AdaGauss's code. Mode calibrated: inputs
    and targets standardised (mean feature std 1: s_o, s_t), and the anti-collapse loss evaluated in units where the
    new features just satisfy its condition (s_n = smallest Cholesky diagonal entry of their covariance, floored at
    1e-3 of the mean entry), since AdaGauss's backbone is trained to satisfy it and PMI's is not."""
    if args.adapter_views > 0:
        vo, vn = view_pairs(prev, backbone, head, images, args.adapter_views, device, args.batch_size,
                            torch.Generator().manual_seed(seed))
    else:
        vo, vn = z_old.float()[None], z_new.float()[None]
    if args.adapter_mode == 'code':   # raw features, as AdaGauss
        zero, one = torch.zeros_like(z_old[0]), torch.ones((), dtype=z_old.dtype, device=z_old.device)
        return Calibrated(train_adapter(vo, vn, args, seed), zero, one, zero, one, one).eval()
    m_o, m_n = z_old.mean(0), z_new.mean(0)
    a = chol_diag(z_new)
    s_o, s_t = z_old.std(0).mean(), z_new.std(0).mean()
    s_n = torch.clamp(a.min(), min=1e-3 * float(a.mean()))
    net = train_adapter((vo - m_o.float()) / s_o.float(), (vn - m_n.float()) / s_t.float(), args, seed,
                        ac_scale=float(s_t / s_n))
    return Calibrated(net, m_o, s_o, m_n, s_t, s_n).eval()


@torch.no_grad()
def adapter_info(model, z_old, z_new):
    """Fit of the adapter on the task's un-augmented images (in sample; comparable with the ridge maps' 'unexplained'),
    and the share of its outputs' Cholesky diagonal entries below the threshold of the anti-collapse loss."""
    out = model(z_old.float()).double()
    dn = z_new - z_new.mean(0)
    unit = float(getattr(model, 's_n', 1.0))
    return {'unexplained': float(((out - z_new) ** 2).sum() / (dn ** 2).sum()),
            'chol_below_threshold': float((chol_diag(out) / unit < 1).double().mean()),
            'target_unit': unit, 'lr': getattr(model, 'lr', None)}


@torch.no_grad()
def adapt(model, mus, covs, n_samples, gen):
    """AdaGauss: n_samples of every N(mu_c, Sigma_c) through the adapter; mean and covariance of the mapped set."""
    eye = torch.eye(mus.shape[1], dtype=covs.dtype, device=covs.device)
    out_m, out_c = [], []
    for m, c in zip(mus, covs):
        chol = torch.linalg.cholesky(c + 1e-6 * torch.diagonal(c).mean() * eye)
        x = m + torch.randn(n_samples, len(m), generator=gen, dtype=m.dtype, device=m.device) @ chol.t()
        y = model(x.float()).double()
        d = y - y.mean(0)
        out_m.append(y.mean(0))
        out_c.append(d.t() @ d / (n_samples - 1))
    return torch.stack(out_m), torch.stack(out_c)


# ------------------------------------------------------------------------------------------------
# heads
# ------------------------------------------------------------------------------------------------
def whiteners(covs, shrink):
    """W = L^-1 (Sigma = L L^T) of the shrunk covariances, and their log-determinants."""
    eye = torch.eye(covs.shape[-1], dtype=covs.dtype, device=covs.device)
    scale = torch.diagonal(covs, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    chol = torch.linalg.cholesky((1 - shrink) * covs + (shrink + 1e-6) * scale * eye)
    w = torch.linalg.solve_triangular(chol, eye.expand_as(chol), upper=False)
    return w, 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)


def nearest(z, mus, chunk=2048):
    return torch.cat([((zc[:, None, :] - mus[None]) ** 2).sum(-1).argmin(1) for zc in z.split(chunk)])


def gaussian(z, mus, w, logdet, chunk=2048):
    """Predictions of the Mahalanobis head (no log-determinant) and of QDA."""
    w32 = w.float()
    wm = torch.einsum('cde,ce->cd', w, mus).float()
    maha, qda = [], []
    for zc in z.split(chunk):
        dist = ((torch.einsum('cde,ne->ncd', w32, zc.float()) - wm) ** 2).sum(-1).double()
        maha.append(dist.argmin(1))
        qda.append((dist + logdet[None]).argmin(1))
    return torch.cat(maha), torch.cat(qda)


def normalized_mahalanobis(z_n, mus, covs, shrink):
    """AdaGauss's --normalize: distance between L2-normalised features (z_n) and L2-normalised means, with the shrunk
    covariance scaled to unit diagonal (norm_cov after shrink_cov)."""
    eye = torch.eye(covs.shape[-1], dtype=covs.dtype, device=covs.device)
    scale = torch.diagonal(covs, dim1=-2, dim2=-1).mean(-1)[..., None, None]
    s = (1 - shrink) * covs + (shrink + 1e-6) * scale * eye
    std = torch.sqrt(torch.diagonal(s, dim1=-2, dim2=-1))
    w = torch.linalg.solve_triangular(torch.linalg.cholesky(s / (std[..., :, None] * std[..., None, :])),
                                      eye.expand_as(s), upper=False)
    return gaussian(z_n, F.normalize(mus, dim=-1), w, torch.zeros(len(mus), dtype=covs.dtype, device=covs.device))[0]


def config_name(head, family=None, source=None, ridge=None, shrink=None):
    parts = [head] + [p for p in (family, source) if p]
    parts += ['r{:g}'.format(ridge)] if ridge is not None else []
    parts += ['g{:g}'.format(shrink)] if shrink is not None else []
    return '-'.join(parts)


# ------------------------------------------------------------------------------------------------
# matrix-free families: a class is {'mu': (C, D), ...} with only O(D) numbers per class; no D x D matrix of a class
# ------------------------------------------------------------------------------------------------
def _gaps(a):
    """Order of the coordinates a (C, D), and exp(-gap), 1 - exp(-2 gap) between sorted neighbours."""
    a_s, idx = torch.sort(a, dim=-1)
    dt = a_s[:, 1:] - a_s[:, :-1]
    return idx, torch.exp(-dt), -torch.expm1(-2.0 * dt)


def lcm_quad(r, u, w, a):
    """Kalman filter for N(0, diag(u) + diag(w) K(a) diag(w)), K_ij = exp(-|a_i - a_j|): noise plus w times a unit
    Ornstein-Uhlenbeck process along the sorted coordinates. r: (B, C, D) residuals of B points under C classes; u, w,
    a: (C, D). Squared Mahalanobis distances (B, C) and log-determinants (C,) in O(B C D)."""
    idx, phi, q = _gaps(a)
    u_s, w_s = u.gather(-1, idx), w.gather(-1, idx)
    r_s = r.gather(-1, idx.expand(r.shape)).permute(2, 0, 1).contiguous()
    p = torch.ones_like(u[:, 0])          # variance of the latent given the coordinates before
    m = torch.zeros_like(r_s[0])          # its mean
    quad, logdet = 0.0, 0.0
    for k in range(r_s.shape[0]):
        if k:
            m = phi[:, k - 1] * m
            p = phi[:, k - 1] ** 2 * p + q[:, k - 1]
        s = w_s[:, k] ** 2 * p + u_s[:, k]
        e = r_s[k] - w_s[:, k] * m
        quad = quad + e ** 2 / s
        logdet = logdet + torch.log(s)
        m = m + (w_s[:, k] * p / s) * e
        p = p * u_s[:, k] / s
    return quad, logdet


def fa_quad(r, psi, lam):
    """Woodbury for N(0, diag(psi) + lam lam^T): r (B, C, D), psi (C, D), lam (C, D, k); O(B C D k)."""
    wp = lam / psi[..., None]
    eye = torch.eye(lam.shape[-1], dtype=lam.dtype, device=lam.device)
    chol = torch.linalg.cholesky(eye + lam.transpose(-1, -2) @ wp)
    t = torch.linalg.solve_triangular(chol, torch.einsum('bcd,cdk->ckb', r, wp), upper=False)
    quad = (r ** 2 / psi).sum(-1) - (t ** 2).sum(1).t()
    return quad, torch.log(psi).sum(-1) + 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)


def mf_noise(fam):
    return 'psi' if fam == 'lowrank' else 'u'


def mf_var(fam, p):
    """Variances of the class Gaussians (C, D)."""
    if fam == 'lcm':
        return p['u'] + p['w'] ** 2
    if fam == 'lowrank':
        return p['psi'] + (p['lam'] ** 2).sum(-1)
    return p['u']


def mf_quad(fam, p, r):
    if fam == 'lcm':
        return lcm_quad(r, p['u'], p['w'], p['a'])
    if fam == 'lowrank':
        return fa_quad(r, p['psi'], p['lam'])
    return (r ** 2 / p['u']).sum(-1), torch.log(p['u']).sum(-1)


def mf_shrunk(fam, p, g, unit=False):
    """(1 - g) Sigma + (g + 1e-6) tr(Sigma)/D I as whiteners(); unit=True: then scaled to unit diagonal, with the mean
    L2-normalised, as normalized_mahalanobis(). Stays in the family."""
    noise, q = mf_noise(fam), dict(p)
    q[noise] = (1 - g) * p[noise] + (g + 1e-6) * mf_var(fam, p).mean(-1, keepdim=True)
    if fam == 'lcm':
        q['w'] = math.sqrt(1 - g) * p['w']
    if fam == 'lowrank':
        q['lam'] = math.sqrt(1 - g) * p['lam']
    if unit:
        sd = mf_var(fam, q).sqrt()
        q[noise] = q[noise] / sd ** 2
        if fam == 'lcm':
            q['w'] = q['w'] / sd
        if fam == 'lowrank':
            q['lam'] = q['lam'] / sd[..., None]
        q['mu'] = F.normalize(p['mu'], dim=-1)
    return q


@torch.no_grad()
def mf_heads(fam, p, z, chunk=4096):
    """Predictions of the Mahalanobis head and of QDA for the rows of z under the class Gaussians p."""
    maha, qda = [], []
    for zc in z.split(chunk):
        quad, logdet = mf_quad(fam, p, zc[:, None, :] - p['mu'][None])
        maha.append(quad.argmin(1))
        qda.append((quad + logdet).argmin(1))
    return torch.cat(maha), torch.cat(qda)


@torch.no_grad()
def mf_sample(fam, p, n, gen):
    """n draws of every class Gaussian, (C, n, D), O(D) each: noise plus w times an Ornstein-Uhlenbeck path along the
    sorted coordinates (lcm) or plus rank factors (lowrank)."""
    mu = p['mu']
    c, d = mu.shape
    kw = dict(generator=gen, dtype=mu.dtype, device=mu.device)
    out = mu[:, None] + p[mf_noise(fam)].sqrt()[:, None] * torch.randn(c, n, d, **kw)
    if fam == 'lowrank':
        out = out + torch.einsum('cnk,cdk->cnd', torch.randn(c, n, p['lam'].shape[-1], **kw), p['lam'])
    elif fam == 'lcm':
        idx, phi, q = _gaps(p['a'])
        eta = torch.randn(d, c, n, **kw)
        path = [eta[0]]
        for k in range(1, d):
            path.append(phi[:, k - 1, None] * path[-1] + q[:, k - 1, None].sqrt() * eta[k])
        path = torch.stack(path, -1)
        out = out + p['w'][:, None] * torch.empty_like(path).scatter_(-1, idx[:, None, :].expand_as(path), path)
    return out


def chain_order(z):
    """Greedy order of the coordinates of standardised rows z (C, n, D): from coordinate 0, the free coordinate most
    correlated (in absolute value) with an end of the chain is attached to that end. O(n D^2) time, O(D) memory."""
    c, n, d = z.shape
    rows = torch.arange(c, device=z.device)
    pos = torch.zeros(c, d, dtype=z.dtype, device=z.device)
    free = torch.ones(c, d, dtype=torch.bool, device=z.device)
    free[:, 0] = False
    ends = torch.zeros(c, 2, dtype=torch.long, device=z.device)
    rank = torch.zeros(c, 2, dtype=z.dtype, device=z.device)
    for _ in range(d - 1):
        corr = torch.einsum('cne,cnd->ced', z.gather(-1, ends[:, None, :].expand(-1, n, -1)), z).abs() / n
        best = corr.masked_fill(~free[:, None, :], -1.0).flatten(1).argmax(-1)
        e, j = best // d, best % d
        rank[rows, e] += torch.where(e == 0, -1.0, 1.0).to(z.dtype)
        pos[rows, j] = rank[rows, e]
        ends[rows, e] = j
        free[rows, j] = False
    return torch.argsort(pos, -1)


def chain_start(z, order, signs):
    """Coordinates a and loadings w along an order (as heldout_likelihood's scan LCM: gaps -log|corr| of neighbours,
    w = sqrt(1/2)); signs=True: the sign of w follows the signs of the neighbours' correlations."""
    c, n, d = z.shape
    zs = z.gather(-1, order[:, None, :].expand(-1, n, -1))
    corr = (zs[:, :, 1:] * zs[:, :, :-1]).mean(1)
    a_s = torch.cat([corr.new_zeros(c, 1), torch.cumsum(-torch.log(corr.abs().clamp(1e-3, 0.999)), -1)], -1)
    w_s = torch.full_like(a_s, math.sqrt(0.5))
    if signs:
        w_s[:, 1:] *= torch.cumprod(torch.where(corr < 0, -1.0, 1.0).to(z.dtype), -1)
    return (torch.empty_like(a_s).scatter_(-1, order, a_s - a_s.mean(-1, keepdim=True)),
            torch.empty_like(w_s).scatter_(-1, order, w_s))


def mf_fit(fam, x, args, init=None, seed=0):
    """Maximum-likelihood Gaussians of the rows of x (C, n, D), one per class: the sample mean, and diag: the sample
    variances; lcm: Adam on the Kalman likelihood (args.mf_steps steps, lr args.mf_lr; each class keeps its best
    step); lowrank: EM for factor analysis (args.mf_steps iterations, from PPCA), as tools/heldout_likelihood.py.
    Fitted in standardised units. init: parameters to start the first len(init['mu']) classes from; the others start
    fresh. Returns the parameters and the mean negative log-likelihood per dimension (without log 2 pi, standardised
    units) at the start, after 90% of the steps and at the end (None for diag)."""
    mu = x.mean(1)
    if fam == 'diag':
        return {'mu': mu, 'u': x.var(1)}, None
    sd = (x - mu[:, None]).pow(2).mean(1).sqrt().clamp_min(1e-12)
    z = (x - mu[:, None]) / sd[:, None]
    c, n, d = z.shape
    keep = 0 if init is None else len(init['mu'])
    marks, curve = {0: 0, int(0.9 * args.mf_steps): 1, args.mf_steps: 2}, [0.0, 0.0, 0.0]
    torch.manual_seed(seed)
    if fam == 'lcm':
        fresh = z[keep:]
        order = (chain_order(fresh) if args.mf_order == 'chain' else
                 torch.arange(d, device=z.device).expand(len(fresh), d))
        a, w = chain_start(fresh, order, args.mf_order == 'chain')
        u = torch.full_like(a, 0.5)
        if keep:
            a, w = torch.cat([init['a'], a]), torch.cat([init['w'] / sd[:keep], w])
            u = torch.cat([init['u'] / sd[:keep] ** 2, u])
        params = [t.clone().requires_grad_(True) for t in (torch.log(torch.expm1((u - 1e-5).clamp_min(1e-6))), w, a)]
        best = [t.detach().clone() for t in params]
        best_nll = torch.full((c,), float('inf'), dtype=z.dtype, device=z.device)
        opt = torch.optim.Adam(params, lr=args.mf_lr)
        with torch.enable_grad():
            for step in range(args.mf_steps + 1):
                quad, logdet = lcm_quad(z.transpose(0, 1), F.softplus(params[0]) + 1e-5, params[1], params[2])
                nll = 0.5 * (logdet + quad.mean(0)) / d
                with torch.no_grad():
                    better = torch.isfinite(nll) & (nll < best_nll)
                    best_nll = torch.where(better, nll, best_nll)
                    for b_, p_ in zip(best, params):
                        b_[better] = p_[better]
                if step in marks:
                    curve[marks[step]] = float(best_nll.mean())
                if step == args.mf_steps:
                    break
                opt.zero_grad()
                nll.sum().backward()
                opt.step()
        return {'mu': mu, 'u': (F.softplus(best[0]) + 1e-5) * sd ** 2, 'w': best[1] * sd, 'a': best[2]}, curve
    k = args.rank
    second = (z ** 2).mean(1)
    lam, psi = z.new_zeros(c, d, k), z.new_ones(c, d)
    if keep:
        lam[:keep], psi[:keep] = init['lam'] / sd[:keep, :, None], (init['psi'] / sd[:keep] ** 2).clamp_min(1e-4)
    if keep < c:   # PPCA
        _, sv, v = torch.pca_lowrank(z[keep:], q=k, center=False, niter=4)
        ev = sv ** 2 / n
        noise = (second[keep:].sum(-1) - ev.sum(-1)) / max(d - k, 1)
        lam[keep:] = v * (ev - noise[:, None]).clamp_min(1e-6).sqrt()[:, None, :]
        psi[keep:] = (second[keep:] - (lam[keep:] ** 2).sum(-1)).clamp_min(1e-3)
    eye = torch.eye(k, dtype=z.dtype, device=z.device)
    for it in range(args.mf_steps + 1):
        if it in marks:
            quad, logdet = fa_quad(z.transpose(0, 1), psi, lam)
            curve[marks[it]] = float((0.5 * (logdet + quad.mean(0)) / d).mean())
        if it == args.mf_steps:
            break
        wp = lam / psi[..., None]
        minv = torch.linalg.inv(eye + lam.transpose(-1, -2) @ wp)
        ez = z @ wp @ minv                                   # E[h | x], (C, n, k)
        xez = z.transpose(-1, -2) @ ez                       # (C, D, k)
        lam = xez @ torch.linalg.inv(n * minv + ez.transpose(-1, -2) @ ez)
        psi = (second - (lam * xez).sum(-1) / n).clamp_min(1e-4)
    return {'mu': mu, 'psi': psi * sd ** 2, 'lam': lam * sd[..., None]}, curve


def mf_cat(p, q):
    return {k: torch.cat([p[k], q[k]]) for k in p}


def per_class(z, y, n_classes):
    """(C, n, D): the rows of every class (the matrix-free fits need the same number per class, as CIFAR-100)."""
    parts = [z[y == c] for c in range(n_classes)]
    if len({len(x) for x in parts}) > 1:
        raise ValueError('matrix-free families need the same number of images per class')
    return torch.stack(parts)


@torch.no_grad()
def through(model, x):
    """The adapter applied to (C, n, D) samples, one class at a time."""
    return torch.stack([model(xc.float()).double() for xc in x])


def psd_root(cov):
    evals, evecs = torch.linalg.eigh(cov)
    return evecs * evals.clamp_min(0).sqrt()


# ------------------------------------------------------------------------------------------------
# one run
# ------------------------------------------------------------------------------------------------
def run(args):
    device = torch.device(args.device)
    order = read_order(args.class_order_file)
    per = len(order) // args.tasks
    for t in range(args.tasks):
        for kind in ('backbone', 'head'):
            if not os.path.exists(os.path.join(args.run_dir, '{}_{}.pkl'.format(kind, t))):
                raise SystemExit('Missing {}_{}.pkl in {}: unfinished run or --save_ckpt=0'.format(kind, t, args.run_dir))
    accs_file = os.path.join(args.run_dir, 'accs.pkl')
    reference = None
    if os.path.exists(accs_file):
        with open(accs_file, 'rb') as fr:
            reference = pickle.load(fr)
    tr_x, tr_y, te_x, te_y = load_data(args.data_path)
    tr_x, tr_y = relabel(tr_x, tr_y, order)
    te_x, te_y = relabel(te_x, te_y, order)
    results, fit_err, maps_log, dist_log = {}, defaultdict(list), [], []
    stored, moved, prev, mf_state, mf_log = {}, {}, None, {}, []
    for t in range(args.tasks):
        start = time.time()
        backbone = hl.load_backbone(os.path.join(args.run_dir, 'backbone_{}.pkl'.format(t)), device)
        head = hl.load_backbone(os.path.join(args.run_dir, 'head_{}.pkl'.format(t)), device)
        n_seen = per * (t + 1)
        te_idx = np.concatenate([np.nonzero(te_y // per == k)[0] for k in range(t + 1)])   # batches as the runner's
        z_te = features(backbone, head, te_x[te_idx], device, args.batch_size)
        y_te = torch.from_numpy(te_y[te_idx]).to(device)
        z_tr = features(backbone, head, tr_x[tr_y < n_seen], device, args.batch_size).double()
        y_tr = torch.from_numpy(tr_y[tr_y < n_seen]).to(device)
        task_of = y_te // per

        def record(meta, pred):
            name = config_name(*meta)
            entry = results.setdefault(name, {'head': meta[0], 'family': meta[1], 'source': meta[2],
                                              'ridge': meta[3], 'shrink': meta[4], 'accs': []})
            hit = (pred == y_te).double()
            entry['accs'].append([100.0 * float(hit[task_of == k].mean()) for k in range(t + 1)])

        with torch.no_grad():
            record(('linear', None, None, None, None), head.classify(z_te).argmax(1))
        z_te = z_te.double()
        z_n = F.normalize(z_te, dim=1)
        z_fit, y_fit, dim = z_tr, y_tr, z_tr.shape[1]
        if args.flip_stats:   # each image and its horizontal flip, as AdaGauss's create_distributions
            z_flip = features(backbone, head, tr_x[tr_y < n_seen], device, args.batch_size, flip=True).double()
            z_fit, y_fit = torch.cat([z_tr, z_flip]), torch.cat([y_tr, y_tr])
            del z_flip
        if args.families:
            mus, covs = class_stats(z_fit, y_fit, n_seen)
        maps, adapter, seed = {}, None, 1000 * args.seed + t
        if prev is not None:
            new_imgs = tr_x[(tr_y >= per * t) & (tr_y < n_seen)]
            z_old = features(prev, head, new_imgs, device, args.batch_size).double()
            z_cur = z_tr[y_tr >= per * t]
            maps = {r: ridge_map(z_old, z_cur, r) for r in args.ridges}
            log = {'task': t, 'maps': [m[3] for m in maps.values()]}
            if args.adapter_epochs > 0:
                adapter = drift_adapter(prev, backbone, head, new_imgs, z_old, z_cur, args, device, seed)
                log['adapter'] = adapter_info(adapter, z_old, z_cur)
            maps_log.append(log)
        prev = backbone
        for fam in args.families:
            proj, err = project(covs, fam, args)
            fit_err[fam].append(err)
            new = (mus[per * t:], proj[per * t:])
            stored[fam] = new if t == 0 else tuple(torch.cat([a, b]) for a, b in zip(stored[fam], new))
            sources = [('oracle', None, (mus, proj)), ('stored', None, stored[fam])]
            for r in args.ridges:
                for kind in ('shift', 'transport'):
                    key = (kind, fam, r)
                    if t == 0:
                        moved[key] = new
                    else:
                        a, b, res, _ = maps[r]
                        m_old, c_old = moved[key]
                        if kind == 'transport':
                            c_old = a @ c_old @ a.t() + res
                            c_old = project(0.5 * (c_old + c_old.transpose(-1, -2)), fam, args)[0]
                        moved[key] = (torch.cat([m_old @ a.t() + b, new[0]]), torch.cat([c_old, new[1]]))
                    sources.append((kind, r, moved[key]))
            if args.adapter_epochs > 0:
                key = ('adapter', fam, None)
                if t == 0:
                    moved[key] = new
                else:
                    gen = torch.Generator(device=device).manual_seed(10 * seed + FAMILIES.index(fam))
                    m_old, c_old = adapt(adapter, *moved[key], args.adapter_samples, gen)
                    c_old = project(0.5 * (c_old + c_old.transpose(-1, -2)), fam, args)[0]
                    moved[key] = (torch.cat([m_old, new[0]]), torch.cat([c_old, new[1]]))
                sources.append(('adapter', None, moved[key]))
                for i, r in enumerate(args.ridges):   # means by the ridge map, covariances by the adapter
                    key = ('mix', fam, r)
                    if t == 0:
                        moved[key] = new
                    else:
                        a, b, res, _ = maps[r]
                        m_old, c_old = moved[key]
                        gen = torch.Generator(device=device).manual_seed(10 * seed + FAMILIES.index(fam) + 100 * (i + 1))
                        c_old = adapt(adapter, m_old, c_old, args.adapter_samples, gen)[1]
                        c_old = project(0.5 * (c_old + c_old.transpose(-1, -2)), fam, args)[0]
                        moved[key] = (torch.cat([m_old @ a.t() + b, new[0]]), torch.cat([c_old, new[1]]))
                    sources.append(('mix', r, moved[key]))
            for src, r, (m, c) in sources:
                if fam == args.families[0]:   # the means do not depend on the family
                    record(('ncm', None, src, r, None), nearest(z_te, m))
                for g in args.shrinks:
                    w, logdet = whiteners(c, g)
                    maha, qda = gaussian(z_te, m, w, logdet)
                    record(('maha', fam, src, r, g), maha)
                    record(('qda', fam, src, r, g), qda)
                    record(('nmaha', fam, src, r, g), normalized_mahalanobis(z_n, m, c, g))
                    if fam == 'full':
                        ws = whiteners(c.mean(0), g)[0]
                        record(('lda', 'shared', src, r, g), nearest(z_te @ ws.t(), m @ ws.t()))
                if fam != 'full':
                    continue
                for target in args.targets:   # correlations shrunk towards a structure fitted when classifying
                    if target == 'diag':
                        tgt = torch.diag_embed(torch.diagonal(c, dim1=-2, dim2=-1))
                    else:
                        tgt = project(c, target, args)[0]
                    for g in args.shrinks:
                        blend = (1 - g) * c + g * tgt
                        w, logdet = whiteners(blend, 0.0)
                        maha, qda = gaussian(z_te, m, w, logdet)
                        record(('maha', 'full>' + target, src, r, g), maha)
                        record(('qda', 'full>' + target, src, r, g), qda)
                        record(('nmaha', 'full>' + target, src, r, g), normalized_mahalanobis(z_n, m, blend, 0.0))
                if t > 0 and src != 'oracle':   # old classes against the oracle, as AdaGauss's adaptation check
                    o = per * t
                    dist_log.append({'task': t, 'source': src, 'ridge': r,
                                     'mean_err': float(torch.linalg.norm(m[:o] - mus[:o], dim=1).mean()),
                                     'cov_err': float((torch.linalg.norm(c[:o] - covs[:o], dim=(-2, -1))
                                                       / torch.linalg.norm(covs[:o], dim=(-2, -1))).mean())})
        data = per_class(z_fit, y_fit, n_seen) if args.mf_families else None
        roots = {r: psd_root(m[2]) for r, m in maps.items()} if args.mf_families else {}
        del z_fit, y_fit
        for fam in args.mf_families:   # no D x D matrix of a class below
            name, base = 'mf-' + fam, 10 * seed + 4 + MF_FAMILIES.index(fam)
            oracle, curve = mf_fit(fam, data, args, mf_state.get(('oracle', fam)), base)
            mf_state[('oracle', fam)] = oracle
            mf_log.append({'task': t, 'family': fam, 'source': 'oracle', 'ridge': None, 'nll': curve})
            new = {k: v[per * t:] for k, v in oracle.items()}
            mf_state[('stored', fam)] = new if t == 0 else mf_cat(mf_state[('stored', fam)], new)
            sources = [('oracle', None, oracle), ('stored', None, mf_state[('stored', fam)])]
            chains = [(kind, r) for r in args.ridges for kind in ('shift', 'transport')]
            chains += [('adapter', None)] + [('mix', r) for r in args.ridges] if args.adapter_epochs > 0 else []
            for i, (kind, r) in enumerate(chains):
                key = (kind, fam, r)
                if t == 0:
                    mf_state[key] = new
                else:
                    old = mf_state[key]
                    p = old
                    if kind != 'shift':   # samples of the old Gaussians through the drift map, then a new fit
                        gen = torch.Generator(device=device).manual_seed(base + 100 * (i + 1))
                        x = mf_sample(fam, old, args.adapter_samples, gen)
                        if kind == 'transport':
                            x = x @ maps[r][0].t() + maps[r][1] + torch.randn(
                                x.shape, generator=gen, dtype=x.dtype, device=x.device) @ roots[r].t()
                        else:
                            x = through(adapter, x)
                        p, curve = mf_fit(fam, x, args, old, base)
                        mf_log.append({'task': t, 'family': fam, 'source': kind, 'ridge': r, 'nll': curve})
                        del x
                    if kind != 'adapter':   # the ridge map's means
                        p = dict(p, mu=old['mu'] @ maps[r][0].t() + maps[r][1])
                    mf_state[key] = mf_cat(p, new)
                sources.append((kind, r, mf_state[key]))
            for src, r, p in sources:
                for g in args.shrinks:
                    maha, qda = mf_heads(fam, mf_shrunk(fam, p, g), z_te)
                    record(('maha', name, src, r, g), maha)
                    record(('qda', name, src, r, g), qda)
                    record(('nmaha', name, src, r, g), mf_heads(fam, mf_shrunk(fam, p, g, unit=True), z_n)[0])
        del data
        line = 'task {} ({:.0f} s): linear {:.2f}'.format(t, time.time() - start, np.mean(results['linear']['accs'][-1]))
        for src in SOURCES:
            names = [n for n, e in results.items() if e['source'] == src]
            if names:
                best = max(names, key=lambda n: np.mean(results[n]['accs'][-1]))
                line += ' | {} {:.2f} ({})'.format(src, np.mean(results[best]['accs'][-1]), best)
        print(line, flush=True)
        del z_tr, z_te
    for entry in results.values():
        entry['all'] = [float(np.mean(a)) for a in entry['accs']]
        entry['final'], entry['avg_inc'] = entry['all'][-1], float(np.mean(entry['all']))
    check = None
    if reference is not None:
        check = max(abs(a - b) for mine, ref in zip(results['linear']['accs'], reference) for a, b in zip(mine, ref))
        print('trained head vs accs.pkl: max |difference| {:.4f} (accuracy points)'.format(check))
    out = {'run_dir': os.path.abspath(args.run_dir), 'seed': args.seed, 'tasks': args.tasks, 'dim': int(dim),
           'families': args.families, 'targets': args.targets if 'full' in args.families else [],
           'mf_families': args.mf_families, 'mf_steps': args.mf_steps, 'mf_lr': args.mf_lr, 'mf_order': args.mf_order,
           'mf_fits': mf_log,
           'shrinks': args.shrinks, 'ridges': args.ridges, 'rank': args.rank, 'flip_stats': args.flip_stats,
           'lcm_epochs': args.lcm_epochs, 'adapter': {k[len('adapter_'):]: v for k, v in vars(args).items()
                                                       if k.startswith('adapter_')},
           'linear_vs_accs_pkl': check, 'oracle_fit_err': dict(fit_err),
           'maps': maps_log, 'distances': dist_log, 'configs': results}
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, 'bayes_head_seed_{}.json'.format(args.seed))
    with open(path, 'w') as fw:
        json.dump(out, fw)
    print('Wrote', path)


# ------------------------------------------------------------------------------------------------
# summary over seeds
# ------------------------------------------------------------------------------------------------
def numbers(head, family, dim, rank):
    if head in ('linear', 'ncm'):
        return str(dim)
    if head == 'lda':
        return '{} + {} shared'.format(dim, dim * (dim + 1) // 2)
    sizes = {'diag': 2 * dim, 'lcm': 5 * dim, 'lowrank': (2 + rank) * dim, 'full': dim + dim * (dim + 1) // 2,
             'mf-diag': 2 * dim, 'mf-lcm': 4 * dim, 'mf-lowrank': (2 + rank) * dim}
    return str(sizes['full' if family.startswith('full') else family])


def mean_sd(values):
    v = np.asarray(values, dtype=float)
    return '{:.2f}'.format(v.mean()) if len(v) == 1 else '{:.2f} ± {:.2f}'.format(v.mean(), v.std(ddof=1))


def paired(a, b):
    """Paired difference a - b over the seeds of both: 'mean ± sd (p)', paired t-test."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    if len(d) < 2:
        return '{:+.2f}'.format(d.mean()) if len(d) else '–'
    try:
        from scipy import stats
        p = ' (p {:.3f})'.format(stats.ttest_rel([a[s] for s in seeds], [b[s] for s in seeds]).pvalue)
    except ImportError:
        p = ''
    return '{:+.2f} ± {:.2f}{}'.format(d.mean(), d.std(ddof=1), p)


def summarize_tag(tag, runs, tune_seed):
    seeds = sorted(runs)
    tune = tune_seed if tune_seed in runs else seeds[0]
    first = runs[tune]
    cfgs, dim, rank = first['configs'], first['dim'], first['rank']
    groups = defaultdict(list)
    for name, c in cfgs.items():
        groups[(c['head'], c['family'], c['source'])].append(name)
    chosen = {k: max(names, key=lambda n: (cfgs[n]['final'], -names.index(n))) for k, names in groups.items()}

    def values(key, metric):
        return {s: runs[s]['configs'][chosen[key]][metric] for s in seeds if chosen[key] in runs[s]['configs']}

    lin = ('linear', None, None)
    targets = ['full>' + x for x in first.get('targets', [])]
    mf = ['mf-' + x for x in first.get('mf_families', [])]
    rows = [('ncm', None), ('lda', 'shared')] + [(h, f) for h in ('maha', 'nmaha', 'qda')
                                                 for f in first['families'] + targets + mf]
    srcs = [s for s in SOURCES if any(k[2] == s for k in groups)]
    checks = [r['linear_vs_accs_pkl'] for r in runs.values() if r['linear_vs_accs_pkl'] is not None]
    lines = ['## {} (seeds {}; hyperparameters selected on seed {})'.format(tag, ' '.join(map(str, seeds)), tune), '',
             'Trained linear head: final {}, avg. inc. {} (recomputed from the checkpoints; max difference from '
             'accs.pkl {})'.format(mean_sd(list(values(lin, 'final').values())),
                                   mean_sd(list(values(lin, 'avg_inc').values())),
                                   '{:.2f}'.format(max(checks)) if checks else 'n/a'), '']
    errs = ['{} {:.3f}'.format(f, np.mean([np.mean(r['oracle_fit_err'][f]) for r in runs.values()]))
            for f in ('lcm', 'lowrank') if f in first['families']]
    if errs:
        lines += ['Correlation fit error of the families (oracle statistics, mean over tasks and seeds; 0: exact, '
                  '1: no better than diagonal): ' + ', '.join(errs), '']
    fits = [(rec['maps'], rec['adapter']) for r in runs.values() for rec in r['maps'] if 'adapter' in rec]
    if fits:
        ridge = {m['ridge']: np.mean([[x for x in maps if x['ridge'] == m['ridge']][0]['unexplained'] for maps, _ in fits])
                 for m in fits[0][0]}
        lrs = sorted({a['lr'] for _, a in fits})
        lines += ['Share of the new features\' variance a drift map leaves unexplained on the new task\'s images (in '
                  'sample, mean over tasks and seeds): adapter {:.3f}; ridge maps {}. Adapter outputs below the '
                  'anti-collapse threshold: {:.2f} of the Cholesky diagonal entries. Adapter learning rate{}: {}.'.format(
                      np.mean([a['unexplained'] for _, a in fits]),
                      ', '.join('r {:g} {:.3f}'.format(k, v) for k, v in ridge.items()),
                      np.mean([a['chol_below_threshold'] for _, a in fits]), 's' if len(lrs) > 1 else '',
                      ', '.join('{:g}'.format(x) for x in lrs)), '']
    curves = [(f['family'], f['nll']) for r in runs.values() for f in r.get('mf_fits', []) if f['nll']]
    if curves:
        parts = []
        for fam in first['mf_families']:
            v = np.array([c for f, c in curves if f == fam])
            if len(v):
                parts.append('{} {:.4f} -> {:.4f} ({:+.5f} in the last 10% of the steps)'.format(
                    fam, v[:, 0].mean(), v[:, 2].mean(), (v[:, 2] - v[:, 1]).mean()))
        lines += ['Matrix-free likelihood fits ({} steps, lr {:g}, new LCMs from the {} order): mean negative '
                  'log-likelihood per dimension of the fitted features or samples (standardised), start -> end: '
                  '{}.'.format(first['mf_steps'], first['mf_lr'], first['mf_order'], '; '.join(parts)), '']
    header = '| Head | Covariance | Numbers per class | ' + ' | '.join(SOURCE_NAME[s] for s in srcs) + ' |'
    rule = '|---|---|---|' + '---|' * len(srcs)

    def name_of(head, fam):
        return FAMILY_NAME.get(fam, '–').format(rank) if fam else '–'

    def table(title, cell):
        out = ['**{}**'.format(title), '', header, rule]
        for head, fam in rows:
            cells = [cell(head, fam, s) if (head, fam, s) in chosen else '–' for s in srcs]
            out.append('| {} | {} | {} | {} |'.format(head, name_of(head, fam), numbers(head, fam, dim, rank),
                                                     ' | '.join(cells)))
        return out + ['']

    lines += table('Final accuracy (mean ± sd over seeds)',
                   lambda h, f, s: mean_sd(list(values((h, f, s), 'final').values())))
    lines += table('Final accuracy minus the trained linear head (paired over seeds: mean ± sd, paired t-test p)',
                   lambda h, f, s: paired(values((h, f, s), 'final'), values(lin, 'final')))
    lines += table('Average incremental accuracy (mean ± sd over seeds)',
                   lambda h, f, s: mean_sd(list(values((h, f, s), 'avg_inc').values())))

    def hp(h, f, s):
        c = cfgs[chosen[(h, f, s)]]
        return ', '.join(x for x in ('g {:g}'.format(c['shrink']) if c['shrink'] is not None else '',
                                     'r {:g}'.format(c['ridge']) if c['ridge'] is not None else '') if x) or '–'

    lines += table('Selected shrinkage g and ridge r (seed {})'.format(tune), hp)
    others = [f for f in first['families'] if f != 'diag']
    if 'diag' in first['families'] and others:
        lines += ['**Final accuracy minus the diagonal covariance (paired over seeds)**', '',
                  '| Head | Statistics | ' + ' | '.join('{} − diagonal'.format(name_of('maha', f)) for f in others) + ' |',
                  '|---|---|' + '---|' * len(others)]
        for head in ('maha', 'nmaha', 'qda'):
            for s in srcs:
                lines.append('| {} | {} | {} |'.format(head, SOURCE_NAME[s], ' | '.join(
                    paired(values((head, f, s), 'final'), values((head, 'diag', s), 'final')) for f in others)))
        lines.append('')
    if targets:
        lines += ['**Full covariance shrunk towards a structure instead of the scaled identity: final accuracy, paired '
                  'difference to the full covariance**', '',
                  '| Head | Statistics | ' + ' | '.join(name_of('qda', f).replace('full, shrunk to its ', 'towards ')
                                                         for f in targets) + ' |',
                  '|---|---|' + '---|' * len(targets)]
        for head in ('maha', 'nmaha', 'qda'):
            for s in srcs:
                lines.append('| {} | {} | {} |'.format(head, SOURCE_NAME[s], ' | '.join(
                    paired(values((head, f, s), 'final'), values((head, 'full', s), 'final')) for f in targets)))
        lines.append('')
    pairs = [(a, b) for a, b in (('mf-lcm', 'lcm'), ('mf-lowrank', 'lowrank'), ('mf-diag', 'diag'),
                                 ('mf-lcm', 'mf-diag'), ('mf-lcm', 'mf-lowrank'), ('mf-lcm', 'full'))
             if a in mf and b in mf + first['families']]
    if pairs:
        lines += ['**Matrix-free families (likelihood fit): final accuracy, paired differences**', '',
                  '| Head | Statistics | ' + ' | '.join('{} − {}'.format(SHORT_NAME[a], SHORT_NAME[b])
                                                         for a, b in pairs) + ' |',
                  '|---|---|' + '---|' * len(pairs)]
        for head in ('maha', 'nmaha', 'qda'):
            for s in srcs:
                lines.append('| {} | {} | {} |'.format(head, SOURCE_NAME[s], ' | '.join(
                    paired(values((head, a, s), 'final'), values((head, b, s), 'final'))
                    if (head, a, s) in chosen and (head, b, s) in chosen else '–' for a, b in pairs)))
        lines.append('')
    dists = defaultdict(list)
    for r in runs.values():
        for d in r.get('distances', []):
            dists[(d['source'], d['ridge'])].append((d['mean_err'], d['cov_err']))
    if dists:
        order = sorted(dists, key=lambda k: (SOURCES.index(k[0]), -1 if k[1] is None else k[1]))
        lines += ['**Distance of the old classes\' statistics to the oracle (full covariance; mean over tasks 1-{} and '
                  'seeds)**'.format(first['tasks'] - 1), '',
                  '| Statistics | Mean error (L2) | Covariance error (relative Frobenius) |', '|---|---|---|']
        for k in order:
            v = np.array(dists[k])
            lines.append('| {}{} | {:.3f} | {:.3f} |'.format(SOURCE_NAME[k[0]], '' if k[1] is None else
                                                             ', r {:g}'.format(k[1]), v[:, 0].mean(), v[:, 1].mean()))
        lines.append('')
    return lines


def summarize(args):
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(args.root, '**', 'bayes_head_seed_*.json'), recursive=True)):
        with open(path) as fr:
            res = json.load(fr)
        runs[os.path.basename(os.path.dirname(path))][int(res['seed'])] = res
    if not runs:
        raise SystemExit('No bayes_head_seed_*.json under {}'.format(args.root))
    lines = []
    for tag in sorted(runs):
        lines += summarize_tag(tag, runs[tag], args.tune_seed)
    lines += ['Every Bayesian head uses equal class priors and the means of its statistics source; shrinkage g and, for '
              'moved statistics, the ridge r of the drift map were selected per cell by final accuracy on the tuning '
              'seed, which is also reported (this favours the Bayesian heads slightly; the trained head has no '
              'hyperparameters here). oracle: real images of all seen classes under the current backbone (not '
              'exemplar-free, a ceiling). stored: each class from its own task, under the backbone of that task. '
              'means moved / moved: stored, carried to every later backbone by a ridge map fitted on the new task\'s '
              'images only. moved by adapter: AdaGauss\'s adaptation step (an MLP from the old to the new features '
              'trained on the new task\'s images, then samples of each stored Gaussian mapped through it). means '
              'moved, covariances by adapter: the ridge map\'s means with the adapter\'s covariances. full, shrunk to '
              'its X: (1 - g) Sigma + g X, X fitted to Sigma when classifying (same storage as full). maha: '
              'Mahalanobis distance (AdaGauss\'s classifier is maha with g = 0.75); nmaha: the same with L2-normalised '
              'features and means and the covariance scaled to a correlation matrix (AdaGauss --normalize). '
              'matrix-free: no D x D matrix of a class is formed; the family is fitted by maximum likelihood to the '
              'class\'s features (oracle, stored) or to samples of its moved Gaussian (moved: samples through the ridge '
              'map plus its residual noise; adapter: samples through the adapter), from its previous parameters. '
              'Numbers per class: stored floats (D = {} features).'.format(
                  next(iter(next(iter(runs.values())).values()))['dim'])]
    text = '\n'.join(lines)
    with open(os.path.join(args.root, 'bayes_head_summary.md'), 'w') as fw:
        fw.write(text + '\n')
    print(text)
    print('\nWrote', os.path.join(args.root, 'bayes_head_summary.md'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', help='run directory with backbone_<t>.pkl, head_<t>.pkl and accs.pkl')
    parser.add_argument('--seed', type=int, help='seed of that run (label)')
    parser.add_argument('--out_dir')
    parser.add_argument('--summarize', action='store_true', help='tables over every bayes_head_seed_*.json under --root')
    parser.add_argument('--root')
    parser.add_argument('--tune_seed', type=int, default=1)
    parser.add_argument('--tasks', type=int, default=10)
    parser.add_argument('--class_order_file', default=os.path.join(ROOT, 'class_order_cifar100.txt'))
    parser.add_argument('--data_path', default='/raid/NFS_SHARE/datasets')
    parser.add_argument('--batch_size', type=int, default=100)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--families', nargs='*', default=FAMILIES, choices=FAMILIES)
    parser.add_argument('--mf_families', nargs='*', default=MF_FAMILIES, choices=MF_FAMILIES,
                        help='matrix-free families, fitted by maximum likelihood (no value: none)')
    parser.add_argument('--mf_steps', type=int, default=300, help='Adam steps (lcm) and EM iterations (lowrank)')
    parser.add_argument('--mf_lr', type=float, default=0.05, help='Adam learning rate of the matrix-free LCM')
    parser.add_argument('--mf_order', default='chain', choices=['chain', 'raster'],
                        help='start of a new matrix-free LCM: greedy correlation chain or raster order')
    parser.add_argument('--targets', nargs='*', default=TARGETS, choices=TARGETS,
                        help='structures the full covariance is also shrunk towards')
    parser.add_argument('--shrinks', nargs='+', type=float, default=[0.01, 0.1, 0.5, 0.75, 0.9])
    parser.add_argument('--flip_stats', type=int, default=1, help='class statistics also from flipped images')
    parser.add_argument('--ridges', nargs='+', type=float, default=[0.0, 0.1, 1.0])
    parser.add_argument('--rank', type=int, default=3)
    parser.add_argument('--lcm_epochs', type=int, default=200, help='as REMIX (utils.fit_lcm_correlation)')
    parser.add_argument('--adapter_epochs', type=int, default=100, help='AdaGauss adapter; 0: no adapter source')
    parser.add_argument('--adapter_views', type=int, default=10, help='augmented views of the task images; 0: none')
    parser.add_argument('--adapter_samples', type=int, default=10000, help='samples per class (AdaGauss: 10000)')
    parser.add_argument('--adapter_ac', type=float, default=1.0, help='weight of the anti-collapse loss (AdaGauss: 1)')
    parser.add_argument('--adapter_mult', type=int, default=32, help='hidden width / S')
    parser.add_argument('--adapter_lr', type=float, default=0.01)
    parser.add_argument('--adapter_batch', type=int, default=256)
    parser.add_argument('--adapter_residual', type=int, default=0, help='1: psi(z) = z + MLP(z) (not AdaGauss)')
    parser.add_argument('--adapter_mode', default='calibrated', choices=['calibrated', 'code'],
                        help="calibrated: standardised features (default); code: exactly AdaGauss's code settings")
    args = parser.parse_args()
    if args.summarize:
        if not args.root:
            parser.error('--summarize needs --root')
        summarize(args)
    else:
        if not (args.run_dir and args.out_dir and args.seed is not None):
            parser.error('--run_dir, --seed and --out_dir are required')
        run(args)


if __name__ == '__main__':
    main()
