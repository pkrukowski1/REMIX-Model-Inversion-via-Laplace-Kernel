# -*-coding:utf8-*-
"""Class-conditional REMIX statistics (main_cov_ablation.py --class_cond 1, cov_type lcm or diag).

REMIX keeps one correlation per BatchNorm input, merged across tasks, and takes means and variances from the
teacher's BatchNorm running statistics. Here every class keeps its own Gaussian per BatchNorm input instead
(mean, variance, and an LCM correlation or the identity for cov_type=diag), estimated on the real data of the
task that introduces the class with the model trained on that task, and never merged. With --cc_momentum m > 0,
the old classes' statistics are refreshed after every task like BatchNorm running statistics: re-estimated from
their replayed samples under the newly trained model and blended in with weight m (m = 0: frozen). During
inversion the NLL of each sample is taken under the Gaussian of its target class. Everything else is unchanged.
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from continual_runner import task_contrastive_cl_runner as runner_module
from inversion import class_wise_image_for_contrastive as generator_module

_ORIG = {}
_CTX = {'labels': None, 'offset': 0, 'current': None}
JITTER = 1e-5   # as in DeepInversionLaplaceHook


class BatchedLCM(torch.nn.Module):
    """n independent LCMs (inversion/lcm.py) of the same dimension, with the same parameters and initialisation."""

    def __init__(self, n, dim, eps=1e-6):
        super().__init__()
        self.dim, self.eps = dim, eps
        self.u_raw = torch.nn.Parameter(torch.zeros(n, dim))
        self.w = torch.nn.Parameter(torch.ones(n, dim) * 0.1)
        self.a = torch.nn.Parameter(torch.linspace(-1, 1, dim).repeat(n, 1))

    def correlation(self):
        u = F.softplus(self.u_raw) + self.eps
        kernel = torch.exp(-torch.abs(self.a[:, :, None] - self.a[:, None, :]))
        sigma = torch.diag_embed(u) + kernel * (self.w[:, :, None] * self.w[:, None, :])
        std = torch.sqrt(torch.diagonal(sigma, dim1=1, dim2=2))
        corr = sigma / torch.clamp(std[:, :, None] * std[:, None, :], min=self.eps)
        eye = torch.eye(self.dim, device=corr.device, dtype=corr.dtype)
        return corr * (1 - eye) + eye

    def fit(self, target, epochs=200, lr=0.01):
        # utils.fit_lcm_correlation for each model; the summed per-model losses do not interact under Adam
        self.train()
        opt = torch.optim.Adam([self.a, self.w, self.u_raw], lr=lr)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((self.correlation() - target) ** 2).mean((1, 2)).sum()
            loss.backward()
            opt.step()
        self.eval()
        return self


class ClassConditionalHook(object):
    """Replaces DeepInversionLaplaceHook: NLL of every sample's BatchNorm input under its class's Gaussian."""

    def __init__(self, module, stats):
        self.module, self.stats = module, stats
        self.value, self._cache = None, None
        self.markov_hook = module.register_forward_hook(self.hook_fn)

    @property
    def nll(self):
        if self.value is None:
            return None
        if self._cache is not None and self._cache[0] is self.value:   # the loop reads .nll twice per step
            return self._cache[1]
        y = _CTX['current']
        if y is None:
            raise RuntimeError('class-conditional statistics need the labels of the inverted samples (layer_wise=1)')
        x = self.value
        b, c = x.shape[:2]
        if y.shape[0] != b:
            raise RuntimeError('{} labels for a batch of {} inverted samples'.format(y.shape[0], b))
        y = y.to(x.device)
        diff = (x - self.stats['mu'][y].view(b, c, *([1] * (x.dim() - 2)))).reshape(b, c, -1)
        second = torch.bmm(diff, diff.transpose(1, 2)) / diff.shape[2]
        maha = (self.stats['prec'][y] * second).sum((1, 2))
        loss = 0.5 * (c * math.log(2 * math.pi) + self.stats['logdet'][y] + maha).mean() / c
        self._cache = (self.value, loss)
        return loss

    def hook_fn(self, module, input, output):
        self.value = input[0]

    def close(self):
        self.value, self._cache = None, None
        self.markov_hook.remove()


def install(cfg):
    if _ORIG:
        return
    if cfg.cov_type not in ('lcm', 'diag'):
        raise SystemExit('--class_cond 1 supports --cov_type lcm or diag (got {})'.format(cfg.cov_type))
    momentum = float(getattr(cfg, 'cc_momentum', 0.0))
    if not 0.0 <= momentum <= 1.0:
        raise SystemExit('--cc_momentum must be in [0, 1] (got {})'.format(momentum))
    runner_cls = runner_module.TaskClassContrastiveRunner
    gen_cls = generator_module.ClassWiseContrastiveInversion
    _ORIG.update(update_buffer_params=runner_cls.update_buffer_params,
                 layer_wise=gen_cls.layer_wise_inversion_for_cl, inversion=gen_cls.inversion)

    def update_buffer_params(self, train_loader, start_class, end_class):
        alpha = self.inversion_params['alpha_frob']
        if alpha > 0.0:
            fit_class_stats(self, train_loader, start_class, end_class, cfg.cov_type, momentum)
        self.inversion_params['alpha_frob'] = 0.0   # skip the shared statistics merged across tasks
        try:
            _ORIG['update_buffer_params'](self, train_loader, start_class, end_class)
        finally:
            self.inversion_params['alpha_frob'] = alpha
        if alpha > 0.0:
            self.inv_buffer.generator.alpha_frob = alpha
            self.inv_buffer.generator.class_stats = self.class_stats

    def layer_wise_inversion_for_cl(self, batch_size, target_feats, target, *args, **kwargs):
        _CTX.update(labels=target.long(), offset=0, current=None)
        try:
            return _ORIG['layer_wise'](self, batch_size, target_feats, target, *args, **kwargs)
        finally:
            _CTX.update(labels=None, offset=0, current=None)

    def inversion(self, *args, **kwargs):
        labels = _CTX['labels']
        if labels is not None:
            inputs = kwargs['inputs'] if 'inputs' in kwargs else args[0]
            model = kwargs['model'] if 'model' in kwargs else (args[4] if len(args) > 4 else None)
            if model is None:   # full-model stage: consecutive chunks of the batch
                start = _CTX['offset']
                _CTX['offset'] = start + inputs.shape[0]
                _CTX['current'] = labels[start:start + inputs.shape[0]]
            else:               # layer-wise stage: the whole batch
                _CTX['current'] = labels
        return _ORIG['inversion'](self, *args, **kwargs)

    def get_lcm_map(self):
        stats = getattr(self, 'class_stats', None)
        if not stats:
            return {}
        bns = [m for m in self.model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        return dict(zip(bns, stats))

    runner_cls.update_buffer_params = update_buffer_params
    gen_cls.layer_wise_inversion_for_cl = layer_wise_inversion_for_cl
    gen_cls.inversion = inversion
    gen_cls._get_lcm_map = get_lcm_map
    generator_module.DeepInversionLaplaceHook = ClassConditionalHook
    print('==> class-conditional statistics: cov_type={}, {}'.format(
        cfg.cov_type, 'old classes refreshed from replayed samples after every task, momentum {}'.format(momentum)
        if momentum > 0 else 'frozen once the class is learned'))


def class_moments(backbone, loader, start_class, n_classes, device):
    """Per BatchNorm input and class: number of pixels, sum and sum of outer products (pixels as rows), float64."""
    bns = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    acc = [None] * len(bns)
    current = {}

    def make_hook(i):
        def hook(module, inp, out):
            x = inp[0].detach().double()
            b, c = x.shape[:2]
            x = x.reshape(b, c, -1)
            y = current['y']
            if acc[i] is None:
                acc[i] = [torch.zeros(n_classes, dtype=torch.float64, device=x.device),
                          torch.zeros(n_classes, c, dtype=torch.float64, device=x.device),
                          torch.zeros(n_classes, c, c, dtype=torch.float64, device=x.device)]
            acc[i][0].index_add_(0, y, torch.full((b,), float(x.shape[2]), dtype=torch.float64, device=x.device))
            acc[i][1].index_add_(0, y, x.sum(2))
            acc[i][2].index_add_(0, y, torch.bmm(x, x.transpose(1, 2)))
        return hook

    handles = [m.register_forward_hook(make_hook(i)) for i, m in enumerate(bns)]
    was_training = backbone.training
    backbone.eval()
    try:
        with torch.no_grad():
            for x, y in loader:
                current['y'] = (y.to(device) - start_class).long()
                backbone(x.to(device))
    finally:
        for h in handles:
            h.remove()
        backbone.train(was_training)
    return acc


def estimates(n, s, ss):
    """Mean, variance and correlation per class from pixel moments (correlation as in update_buffer_params)."""
    c = s.shape[1]
    eye = torch.eye(c, dtype=torch.float64, device=s.device)
    n = n.clamp_min(1.0)
    mean = s / n[:, None]
    cov = ss / n[:, None, None] - mean[:, :, None] * mean[:, None, :] + 1e-6 * eye
    var = torch.diagonal(cov, dim1=1, dim2=2)
    std = torch.sqrt(var)
    corr = (cov / (std[:, :, None] * std[:, None, :])) * (1 - eye) + eye
    return mean.float(), var.float(), corr.float()


def gaussians(mean, var, corr, cov_type):
    """Precision and log-determinant of N(mean, R * sd sd^T) per class; R = LCM fitted to corr (identity for diag)."""
    c = mean.shape[1]
    eye = torch.eye(c, device=mean.device)
    if cov_type == 'lcm':
        with torch.enable_grad():
            fitted = BatchedLCM(corr.shape[0], c).to(corr.device).fit(corr).correlation().detach()
    else:
        fitted = eye.expand_as(corr).clone()
    off = (corr - eye).flatten(1).norm(dim=1).clamp_min(1e-12)
    fit_err = float(((fitted - corr).flatten(1).norm(dim=1) / off).mean())
    sd = torch.sqrt(var + JITTER)
    sigma = fitted * (sd[:, :, None] * sd[:, None, :]) + JITTER * eye
    chol = torch.linalg.cholesky(sigma)
    logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=1, dim2=2)).sum(1)
    prec = torch.cholesky_solve(eye.expand_as(sigma).contiguous(), chol)
    return prec, logdet, fit_err


def fit_class_stats(runner, train_loader, start_class, end_class, cov_type, momentum=0.0):
    """New classes: statistics of their real training data under the trained model. With momentum > 0, the old
    classes' statistics are also re-estimated from their replayed samples under the trained model and blended in
    as a running average, like BatchNorm's: stat <- (1 - momentum) * stat + momentum * re-estimate."""
    start = time.time()
    device = next(runner.backbone.parameters()).device
    new = class_moments(runner.backbone, train_loader, start_class, end_class - start_class, device)
    old = None
    if momentum > 0.0 and start_class > 0 and getattr(runner.inv_buffer, 'train_samples', None) is not None:
        old = class_moments(runner.backbone, runner.inv_buffer.make_data_loader(), 0, start_class, device)
    if getattr(runner, 'class_stats', None) is None:
        runner.class_stats = [{} for _ in new]
    record = {'classes': [start_class, end_class], 'cov_type': cov_type, 'momentum': momentum, 'layers': []}
    for i, layer in enumerate(runner.class_stats):
        if layer and layer['mean'].shape[0] != start_class:
            raise RuntimeError('class statistics for {} classes, but this task starts at class {}'.format(
                layer['mean'].shape[0], start_class))
        mean, var, corr = estimates(*new[i])
        info = {'dim': int(mean.shape[1])}
        if layer:
            o_mean, o_var, o_corr = layer['mean'], layer['var'], layer['corr']
            if old is not None:
                seen = old[i][0] > 0   # old classes with replayed samples
                r_mean, r_var, r_corr = estimates(*old[i])
                if bool(seen.any()):
                    shift = (r_mean - o_mean).norm(dim=1) / o_mean.norm(dim=1).clamp_min(1e-12)
                    info['old_mean_shift'] = float(shift[seen].mean())
                m = momentum * seen.float()
                o_mean = (1 - m[:, None]) * o_mean + m[:, None] * r_mean
                o_var = (1 - m[:, None]) * o_var + m[:, None] * r_var
                o_corr = (1 - m[:, None, None]) * o_corr + m[:, None, None] * r_corr
                info['refreshed'] = int(seen.sum())
            mean, var, corr = torch.cat([o_mean, mean]), torch.cat([o_var, var]), torch.cat([o_corr, corr])
        first = start_class if (layer and old is None) else 0   # frozen old classes keep their Gaussians
        prec, logdet, fit_err = gaussians(mean[first:], var[first:], corr[first:], cov_type)
        if first:
            prec, logdet = torch.cat([layer['prec'], prec]), torch.cat([layer['logdet'], logdet])
        layer.update(mean=mean, var=var, corr=corr, mu=mean, prec=prec, logdet=logdet)
        info['rel_offdiag_err'] = fit_err
        record['layers'].append(info)
    record['seconds'] = round(time.time() - start, 1)
    shifts = [l['old_mean_shift'] for l in record['layers'] if 'old_mean_shift' in l]
    print('==> class-conditional statistics for classes {}-{}{} ({} layers, {:.1f}s)'.format(
        start_class, end_class - 1,
        '; classes 0-{} refreshed from replayed samples (momentum {}, mean shift {:.3f})'.format(
            start_class - 1, momentum, sum(shifts) / len(shifts)) if shifts else '',
        len(new), record['seconds']))
    with open(os.path.join(runner.local_path, 'class_cond_log.jsonl'), 'a') as fw:
        fw.write(json.dumps(record) + '\n')
