# -*-coding:utf8-*-
"""--cov_type flat_lcm: REMIX's NLL term with one Laplace covariance model over the whole flattened input map of
every BatchNorm layer (inversion/flat_lcm.py, D = C H W up to 16384 for ResNet-32) instead of one over its C
channels. Everything else is REMIX's: the same layers, the BatchNorm running mean and variance as the marginals,
the term divided by the number of dimensions and weighted by alpha_frob, and the merge of the old correlation with
the new task's one in proportion to the number of classes. With R = I the term equals REMIX's diagonal control.

After every task, the input maps of each BatchNorm layer on the task's images (--flat_images, under the trained
model, standardised per coordinate: the task's own correlation, as REMIX's R_curr) are fitted by maximum likelihood,
starting from the previous parameters; from the second task on, the objective is the mixture with weight
(old classes / seen classes) on samples of the previous correlation (REMIX's T = alpha R_old + beta R_curr, with
the KL divergence in place of the Frobenius distance). A new layer starts from the raster order (gaps -log|corr| of
neighbouring coordinates, as tools/heldout_likelihood.py). Per layer and task: flat_fit_log.jsonl (in-sample
negative log-likelihood per dimension of the new maps under the merged correlation and under R = I)."""
import copy
import json
import os
import time

import torch

from continual_runner import task_contrastive_cl_runner as runner_module
from inversion import class_wise_image_for_contrastive as generator_module
from inversion.flat_lcm import FlatLCM, FlatLaplaceHook

_ORIG = {}
_CTX = {}


def install(cfg):
    if _ORIG:
        return
    _CTX.update(cfg=cfg, task=-1)
    _ORIG['update_buffer_params'] = runner_module.TaskClassContrastiveRunner.update_buffer_params
    _ORIG['hook'] = generator_module.DeepInversionLaplaceHook

    def make_hook(module, model):
        if isinstance(model, FlatLCM):
            return FlatLaplaceHook(module, model)
        return _ORIG['hook'](module, model)

    generator_module.DeepInversionLaplaceHook = make_hook
    runner_module.TaskClassContrastiveRunner.update_buffer_params = update_buffer_params
    print('==> covariance ablation: cov_type=flat_lcm (images {}, steps {}, batch {}, lr {})'.format(
        cfg.flat_images, cfg.flat_steps, cfg.flat_batch, cfg.flat_lr))


def update_buffer_params(self, train_loader, start_class, end_class):
    """The flattened models are fitted first; PMI's buffer update then runs with REMIX's per-channel part switched
    off, and the generator receives the flattened models."""
    _CTX['task'] += 1
    alpha = self.inversion_params['alpha_frob']
    if alpha > 0.0:
        fit_flat(self, train_loader, start_class, end_class)
    self.inversion_params['alpha_frob'] = 0.0
    try:
        _ORIG['update_buffer_params'](self, train_loader, start_class, end_class)
    finally:
        self.inversion_params['alpha_frob'] = alpha
    if alpha > 0.0:
        self.inv_buffer.generator.lcms = copy.deepcopy(self.flat_lcms).eval()
        self.inv_buffer.generator.alpha_frob = alpha


@torch.no_grad()
def collect(backbone, loader, limit, use_cuda):
    """Flattened input maps (n, D) of every BatchNorm2d layer, in backbone.modules() order, for the first `limit`
    images of the loader (float16, CPU), and their shapes (C, H, W)."""
    bns = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    store, shapes = [[] for _ in bns], [None] * len(bns)

    def make(i):
        def hook(module, inp, out):
            shapes[i] = tuple(inp[0].shape[1:])
            store[i].append(inp[0].detach().flatten(1).half().cpu())
        return hook

    hooks = [m.register_forward_hook(make(i)) for i, m in enumerate(bns)]
    seen = 0
    was_training = backbone.training
    backbone.eval()
    try:
        for x, _ in loader:
            if seen >= limit:
                break
            x = x[:limit - seen]
            backbone(x.cuda() if use_cuda else x)
            seen += len(x)
    finally:
        for h in hooks:
            h.remove()
        backbone.train(was_training)
    return [torch.cat(s) for s in store], shapes


def fit_flat(self, train_loader, start_class, end_class):
    cfg, task = _CTX['cfg'], _CTX['task']
    device = next(self.backbone.parameters()).device
    maps, shapes = collect(self.backbone, train_loader, cfg.flat_images, self.train_params['use_cuda'])
    if getattr(self, 'flat_lcms', None) is None:
        self.flat_lcms = torch.nn.ModuleList([FlatLCM(s) for s in shapes]).to(device)
        _write_config(self, cfg)
    ratio_old = start_class / end_class if start_class > 0 else 0.0
    base = torch.initial_seed() % (2 ** 31) + 1000 * task
    records = []
    print('\n==> flat_lcm: fitting {} layers on {} images (old classes {:.2f})'.format(
        len(maps), len(maps[0]), ratio_old))
    for layer, (model, x) in enumerate(zip(self.flat_lcms, maps)):
        start = time.time()
        x = x.float()
        z = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
        del x
        old = None
        if not model.started:
            model.start(z)
        elif ratio_old > 0.0:
            gen = torch.Generator(device=device).manual_seed(base + layer)
            old = torch.cat([model.sample(min(1000, len(z) - i), gen).cpu() for i in range(0, len(z), 1000)])
        info = model.fit(z, old=old, ratio_old=ratio_old if old is not None else 0.0, steps=cfg.flat_steps,
                         batch=cfg.flat_batch, lr=cfg.flat_lr, seed=base + layer)
        with torch.no_grad():
            ev = z[:512].to(device=device, dtype=torch.float64)
            nll = float(model.nll(ev, unit=True))
            nll_diag = float(0.5 * (ev ** 2).mean())
        records.append({'task': task, 'layer': layer, 'shape': list(model.shape), 'dim': model.dim,
                        'n_images': len(z), 'ratio_old': ratio_old, 'steps': cfg.flat_steps,
                        'loss_start': info['loss_start'], 'loss_end': info['loss_end'], 'nll_new': nll,
                        'nll_new_diag': nll_diag, 'gain_vs_diag': nll_diag - nll,
                        'fit_sec': round(time.time() - start, 2)})
        del z, old
    with open(os.path.join(self.local_path, 'flat_fit_log.jsonl'), 'a') as fw:
        for r in records:
            fw.write(json.dumps(r) + '\n')
    gains = [r['gain_vs_diag'] for r in records]
    print('==> flat_lcm: task {} fitted in {:.0f}s; NLL gain over R = I on the new maps (nats per dimension): '
          'mean {:.4f}, min {:.4f}, max {:.4f}'.format(task, sum(r['fit_sec'] for r in records),
                                                       sum(gains) / len(gains), min(gains), max(gains)))
    with open(os.path.join(self.local_path, 'memory_comparison.txt'), 'a') as fw:
        fw.write('cov_type=flat_lcm task={} layers={} free parameters={} (3 per dimension; dense correlation: {})\n'.format(
            task, len(records), sum(3 * r['dim'] for r in records), sum(r['dim'] * (r['dim'] - 1) // 2 for r in records)))


def _write_config(runner, cfg):
    config = {'cov_type': 'flat_lcm', 'alpha_frob': runner.inversion_params.get('alpha_frob'),
              'flat_images': cfg.flat_images, 'flat_steps': cfg.flat_steps, 'flat_batch': cfg.flat_batch,
              'flat_lr': cfg.flat_lr, 'stat_loss': 'nll'}
    with open(os.path.join(runner.local_path, 'cov_config.json'), 'w') as fw:
        json.dump(config, fw, indent=2)
