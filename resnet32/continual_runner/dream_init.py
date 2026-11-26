# -*-coding:utf8-*-
"""--init_cov chan|diag|lcm: PMI's layer-wise inversion started from samples of the real block inputs instead of white
noise. PMI starts the input of block i > 0 from N(bias, weight^2) of the previous block's last BatchNorm, per
channel (init_layer_input), and the images from N(0, I). Here every block input, the images included, starts from a
Gaussian fitted to that block's inputs on the real data under the model being inverted:
  chan  mean and variance per channel (PMI's initialisation with the real statistics);
  diag  mean and variance per coordinate (D = C H W), independent coordinates;
  lcm   the same marginals, and the Laplace covariance model over the whole flattened map as the correlation
        (inversion/flat_lcm.py; a draw is noise plus loadings times an Ornstein-Uhlenbeck path, O(D)).

--init_kl: PMI's KL input loss of the blocks. 'pmi' keeps it as it is: targets N(bias, weight^2) of the previous
block's last BatchNorm (which ignores the skip connection), and KLDivergence broadcasts its (1, C, 1, 1) targets
against the (C,) batch statistics, so it averages the KL over all C x C channel pairs, whose minimiser gives every
channel about the harmonic mean of the target variances. 'real' compares channel by channel (ChannelKL) with the
fitted per-channel mean and variance of the real inputs. Same weight and schedule as PMI's.

After every task but the last (no dreams follow it), the block inputs of --flat_images images of the task are
collected under the trained model, one block at a time (before the ReLU for a block that follows one, block 1; the
ReLU is applied to the draws). The new moments are
merged with the previous ones as a mixture with weight (old classes / seen classes) on the old Gaussian, the
proportions of REMIX's merge; for lcm, the correlation is refitted by maximum likelihood (Adam from the previous
parameters) to the mixture standardised by the merged moments: the new maps and as many draws of the previous
Gaussian. Per block and task: init_fit_log.jsonl.

--inv_space noise (init_cov diag or lcm; as clip/inversion/dream_init.py): the inputs with a fitted start are inverted
in the noise that drives their Gaussian instead of in the input itself. A draw is x = mu + L eps with L L^T = Sigma
(diag: S; lcm: S [diag(sqrt(u)), diag(w) P], P the map from white noise to the Ornstein-Uhlenbeck path), and gradient
descent on eps moves x along Sigma grad_x (NoisePrecond applies Sigma in O(D)). NoiseAdam takes these steps with Adam's
momentum and one second moment per dream, so every iterate stays in x_0 + Sigma span(grad_x): from x_0, the start, an
exact fit of a linear block A x = t ends at Matheron's rule x_0 + Sigma A^T (A Sigma A^T)^-1 (t - A x_0), a sample of
the inputs given the target under the Gaussian (randomize-then-optimize for the nonlinear blocks). Block 1, whose draw
passes a ReLU (not affine in the noise), and the full-model tuning keep PMI's Adam on the input."""
import json
import os
import time

import torch
import torch.nn.functional as F

from backbone import resnet_cifar
from continual_runner import task_contrastive_cl_runner as runner_module
from inversion import class_wise_image_for_contrastive as generator_module
from inversion.flat_lcm import FlatLCM, apply_filter, default_chunk, filter_mats

_ORIG = {}
_CTX = {}
ROWS = 1000   # draws per FlatLCM.sample call, fewer for maps above 2^24 / ROWS coordinates (float64 temporaries)


def install(cfg):
    if _ORIG:
        return
    gen = generator_module.ClassWiseContrastiveInversion
    _CTX.update(cfg=cfg, task=-1)
    _ORIG.update(update=runner_module.TaskClassContrastiveRunner.update_buffer_params,
                 layer=gen.init_layer_input, image=gen.init_image_input)
    runner_module.TaskClassContrastiveRunner.update_buffer_params = update_buffer_params
    gen.init_layer_input = init_layer_input
    gen.init_image_input = init_image_input
    if getattr(cfg, 'inv_space', 'input') == 'noise':
        _ORIG.update(inversion=gen.inversion)
        gen.inversion = inversion
        print('==> dream initialisation: the inputs with a fitted start are inverted in its noise (NoiseAdam; not '
              'block 1, whose draw passes a ReLU)')
    print('==> dream initialisation: init_cov={}, init_kl={} (images {}, steps {}, batch {}, lr {})'.format(
        cfg.init_cov, cfg.init_kl, cfg.flat_images, cfg.flat_steps, cfg.flat_batch, cfg.flat_lr))


def mix(mean_old, var_old, mean, var, ratio_old):
    """Mean and variance of the mixture (1 - ratio_old) N(mean, var) + ratio_old N(mean_old, var_old)."""
    m = ratio_old * mean_old + (1.0 - ratio_old) * mean
    return m, ratio_old * (var_old + (mean_old - m) ** 2) + (1.0 - ratio_old) * (var + (mean - m) ** 2)


class BlockSampler(object):
    """The Gaussian of every block input: mean and variance per coordinate, for 'lcm' a FlatLCM correlation, and the
    per-channel mean and variance of the inputs themselves (after the ReLU), the targets of ChannelKL."""

    def __init__(self, kind, shapes, relus, device, kl='pmi'):
        self.kind, self.kl, self.shapes, self.relus = kind, kl, [tuple(s) for s in shapes], list(relus)
        self.mean, self.var = [None] * len(shapes), [None] * len(shapes)
        self.cmean, self.cvar = [None] * len(shapes), [None] * len(shapes)
        self.lcms = torch.nn.ModuleList([FlatLCM(s) for s in shapes]).to(device) if kind == 'lcm' else None

    def merge(self, k, mean, var, cmean, cvar, ratio_old):
        if self.mean[k] is not None and ratio_old > 0.0:
            mean, var = mix(self.mean[k], self.var[k], mean, var, ratio_old)
            cmean, cvar = mix(self.cmean[k], self.cvar[k], cmean, cvar, ratio_old)
        self.mean[k], self.var[k], self.cmean[k], self.cvar[k] = mean, var, cmean, cvar

    def channel_moments(self, k):
        """Per-channel mean and variance of the modelled quantity (before the ReLU), pooled over positions."""
        m, v = self.mean[k].view(self.shapes[k][0], -1), self.var[k].view(self.shapes[k][0], -1)
        cm = m.mean(1)
        return cm, (v + (m - cm[:, None]) ** 2).mean(1)

    @torch.no_grad()
    def standard(self, k, n, generator=None):
        """n draws (n, D) of block k's Gaussian in standardised units."""
        if self.lcms is None:
            return torch.randn(n, self.mean[k].numel(), generator=generator, device=self.mean[k].device)
        rows = max(1, min(ROWS, (1 << 24) // self.mean[k].numel()))
        return torch.cat([self.lcms[k].sample(min(rows, n - i), generator) for i in range(0, n, rows)])

    @torch.no_grad()
    def draw(self, k, n, generator=None, relu=True):
        """n draws (n, C, H, W) of block k's input."""
        shape = self.shapes[k]
        if self.kind == 'chan':
            cm, cv = self.channel_moments(k)
            z = torch.randn(n, *shape, generator=generator, device=cm.device)
            x = cm.view(-1, 1, 1) + cv.sqrt().view(-1, 1, 1) * z
        else:
            x = self.mean[k].view(shape) + self.var[k].sqrt().view(shape) * self.standard(k, n, generator).view(n, *shape)
        return F.relu(x) if relu and self.relus[k] else x


class ChannelKL(object):
    """PMI's KL input loss (KLDivergence) with every channel compared with its own target N(mean_c, var_c)."""

    def __init__(self, mean, var):
        self.mean, self.var = mean, var

    def compute_loss(self, x):
        c = x.shape[1]
        v = x.transpose(0, 1).reshape(c, -1)
        mean = v.mean(1)
        var = ((v - mean[:, None]) ** 2).mean(1) + 1e-8
        r = torch.log(self.var) - torch.log(var + 1e-8) - (1 - (var + (mean - self.mean) ** 2) / self.var)
        return 0.5 * r.mean()


class NoisePrecond(object):
    """Sigma g for a gradient g of block k's input [n, C, H, W] (the images for k = 0), Sigma = S R S the block's
    Gaussian: S the standard deviations, R the LCM's correlation diag(u) + diag(w) K diag(w), K_ij = exp(-|a_i - a_j|)
    applied by one forward and one backward pass of its filter (O(D)), or R = I (diag); the coordinates of x.flatten(1),
    the LCM's."""
    batch_dim = 0

    def __init__(self, sampler, k, dtype=torch.float32):
        self.std = sampler.var[k].sqrt().to(dtype)
        self.noise_dims = 2 * self.std.numel()   # per dream, the LCM's eps; the same for diag (the LCM with w = 0)
        self.u = None
        if sampler.lcms is not None:
            lcm = sampler.lcms[k]
            with torch.no_grad():
                u, w = lcm.unit()
                self.perm = torch.argsort(lcm.a.detach())
                dt = lcm.a.double()[self.perm].diff()
                chunk = default_chunk(lcm.dim)
                self.fwd = filter_mats(-dt, torch.exp(-dt), chunk, dtype)
                self.bwd = filter_mats(-dt.flip(0), torch.exp(-dt.flip(0)), chunk, dtype)
                self.u, self.w = u.to(dtype), w.to(dtype)

    def kernel(self, v):
        """K v for rows v (n, D) in the order of a: itself, and the decaying sums before and after each coordinate."""
        return v + apply_filter(v, self.fwd) + apply_filter(v.flip(1), self.bwd).flip(1)

    def __call__(self, g):
        r = g.reshape(g.shape[0], -1).to(self.std.dtype) * self.std
        if self.u is not None:
            wr = (self.w * r)[:, self.perm]
            kr = torch.empty_like(wr)
            kr[:, self.perm] = self.kernel(wr)
            r = self.u * r + self.w * kr
        return (r * self.std).to(g.dtype).view_as(g)


class NoiseAdam(torch.optim.Optimizer):
    """Adam on the noise eps of x = mu + L eps, written in x (as clip/inversion/dream_init.py): grad_eps = L^T q with
    q = grad_x, its image in x is Sigma q (NoisePrecond), the step direction, with Adam's momentum; one second moment
    per dream, the mean square of grad_eps (q^T Sigma q over the dream's noise coordinates), so that every iterate stays
    in x_0 + Sigma span(grad_x)."""

    def __init__(self, x, precond, lr, betas=(0.9, 0.999), eps=1e-8):
        super().__init__([x], dict(lr=lr))
        self.x, self.precond, self.betas, self.eps = x, precond, betas, eps
        self.m, self.v, self.t = None, None, 0

    @torch.no_grad()
    def step(self, closure=None):
        g = self.x.grad
        if g is None:
            return None
        b1, b2 = self.betas
        lr = self.param_groups[0]['lr']
        self.t += 1
        d = self.precond(g)                                               # Sigma g: grad_eps in x
        dims = [i for i in range(g.dim()) if i != self.precond.batch_dim]
        msq = (g * d).sum(dims, keepdim=True).clamp_min_(0.0) / self.precond.noise_dims   # mean square of grad_eps
        self.m = d if self.m is None else self.m.mul_(b1).add_(d)          # sum of b1^(t-s) d_s
        self.v = (1.0 - b2) * msq if self.v is None else self.v.mul_(b2).add_(msq, alpha=1.0 - b2)
        vh = self.v / (1.0 - b2 ** self.t)
        self.x.sub_(lr * (1.0 - b1) / (1.0 - b1 ** self.t) / (vh.sqrt() + self.eps) * self.m)   # Adam's bias corrections
        return None


def inversion(self, inputs, target_feats, opt, scheduler, *args, **kwargs):
    """--inv_space noise: NoiseAdam, with the runner's learning rate, in place of its optimiser for an input started
    from its fitted Gaussian (the layer's scheduler, if any, rebuilt on it); the runner's otherwise."""
    precond = getattr(inputs, '_noise_precond', None)
    if precond is not None:
        noise_opt = NoiseAdam(inputs, precond, opt.param_groups[0]['lr'])
        if scheduler is not None:
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                noise_opt, milestones=sorted(scheduler.milestones.elements()), gamma=scheduler.gamma)
        opt = noise_opt
    return _ORIG['inversion'](self, inputs, target_feats, opt, scheduler, *args, **kwargs)


def noise_space(sampler, k):
    """Whether block k's input is inverted in the noise of its Gaussian: --inv_space noise, a diag or LCM Gaussian, and a
    draw affine in its noise (no ReLU after it, as for block 1)."""
    return (getattr(_CTX['cfg'], 'inv_space', 'input') == 'noise' and sampler.kind in ('diag', 'lcm')
            and not sampler.relus[k])


def update_buffer_params(self, train_loader, start_class, end_class):
    _CTX['task'] += 1
    n_tasks = len(self.task_dic) if hasattr(self, 'task_dic') else None
    if getattr(self, 'init_sampler', None) is not None and n_tasks is not None and _CTX['task'] == n_tasks - 1:
        print('\n==> dream init: last task, no dreams follow; the block inputs are not refitted')
    else:
        fit_sampler(self, train_loader, start_class, end_class)
    _ORIG['update'](self, train_loader, start_class, end_class)
    self.inv_buffer.generator.init_sampler = self.init_sampler


def init_layer_input(self, all_blocks, idx, input_shape, bid2stat=None):
    """PMI's initialisation (its KL input loss kept with --init_kl pmi) with the input replaced by a draw of the block's
    Gaussian; with --init_kl real the loss compares every channel with the real inputs' statistics."""
    inputs, input_loss = _ORIG['layer'](self, all_blocks, idx, input_shape, bid2stat)
    sampler = getattr(self, 'init_sampler', None)
    if sampler is None:
        return inputs, input_loss
    x = sampler.draw(idx, input_shape[0]).to(inputs.device)
    if x.shape != inputs.shape:
        raise ValueError('block {}: draws {} for inputs {}'.format(idx, tuple(x.shape), tuple(inputs.shape)))
    if sampler.kl == 'real':
        input_loss = ChannelKL(sampler.cmean[idx].to(inputs.device), sampler.cvar[idx].clamp_min(1e-6).to(inputs.device))
    x.requires_grad_(True)
    if noise_space(sampler, idx):
        x._noise_precond = NoisePrecond(sampler, idx)   # inversion(): NoiseAdam
    return x, input_loss


def init_image_input(self, input_shape, device):
    sampler = getattr(self, 'init_sampler', None)
    if sampler is None:
        return _ORIG['image'](self, input_shape, device)
    x = sampler.draw(0, input_shape[0]).to(device)
    if list(x.shape) != list(input_shape):
        raise ValueError('images: draws {} for inputs {}'.format(tuple(x.shape), tuple(input_shape)))
    x.requires_grad_(True)
    if noise_space(sampler, 0):
        x._noise_precond = NoisePrecond(sampler, 0)   # inversion(): NoiseAdam
    return x, None


def block_structure(backbone):
    """The blocks of resnet_cifar.get_all_blocks (as layer_wise_inversion_for_cl splits the model) and, per block,
    whether its input follows a ReLU (block 1: the input is modelled before it)."""
    blocks = resnet_cifar.get_all_blocks(resnet_model=backbone)
    return blocks, [False] + [isinstance(b, torch.nn.Sequential) and isinstance(b[-1], torch.nn.ReLU) for b in blocks[:-1]]


def _forward_to(blocks, relus, x, k):
    """Input of block k for images x, before the ReLU for a block that follows one."""
    h, pre = x, None
    for j in range(k):
        if relus[j + 1]:
            pre = blocks[j][:-1](h)
            h = blocks[j][-1](pre)
        else:
            h = blocks[j](h)
    return pre if relus[k] else h


@torch.no_grad()
def collect_images(loader, limit):
    """The first `limit` images of the loader (CPU), as one pass over it."""
    out, seen = [], 0
    for x, _ in loader:
        if seen >= limit:
            break
        out.append(x[:limit - seen])
        seen += len(out[-1])
    return torch.cat(out)


@torch.no_grad()
def block_inputs(backbone, blocks, relus, images, k, use_cuda, batch=500):
    """Inputs (n, D) of block k for the images (rounded to float16, as stored; float32 on the CPU) and their shape."""
    was_training = backbone.training
    backbone.eval()
    try:
        out = []
        for i in range(0, len(images), batch):
            x = images[i:i + batch]
            v = _forward_to(blocks, relus, x.cuda() if use_cuda else x, k)
            out.append(v.flatten(1).half().cpu())
    finally:
        backbone.train(was_training)
    return torch.cat(out).float(), tuple(v.shape[1:])


def collect(backbone, loader, limit, use_cuda):
    """All block inputs at once (float16, CPU), their shapes, ReLU flags and the blocks."""
    images = collect_images(loader, limit)
    blocks, relus = block_structure(backbone)
    maps, shapes = zip(*[block_inputs(backbone, blocks, relus, images, k, use_cuda) for k in range(len(blocks))])
    return [m.half() for m in maps], list(shapes), relus, blocks


def pmi_input_losses(prev_block, mean, var):
    """PMI's KL input loss of a block's real inputs, from their per-channel mean and variance (C,), against
    N(bias, weight^2) of the previous block's last BatchNorm: as KLDivergence computes it (all C x C channel pairs)
    and channel by channel."""
    bn = [m for m in prev_block.modules() if isinstance(m, torch.nn.BatchNorm2d)][-1]
    rm, rv = bn.bias.detach().float().cpu(), bn.weight.detach().float().cpu() ** 2
    var = var + 1e-8
    r = (torch.log(rv)[:, None] - torch.log(var + 1e-8)[None, :]
         - (1 - (var[None, :] + (mean[None, :] - rm[:, None]) ** 2) / rv[:, None]))   # [target i, input j]
    return float(0.5 * r.mean()), float(0.5 * torch.diagonal(r).mean())


def fit_sampler(self, train_loader, start_class, end_class):
    cfg, task = _CTX['cfg'], _CTX['task']
    device = next(self.backbone.parameters()).device
    use_cuda = self.train_params['use_cuda']
    images = collect_images(train_loader, cfg.flat_images)
    blocks, relus = block_structure(self.backbone)
    shapes = [block_inputs(self.backbone, blocks, relus, images[:1], k, use_cuda)[1] for k in range(len(blocks))]
    sampler = getattr(self, 'init_sampler', None)
    if sampler is None:
        sampler = self.init_sampler = BlockSampler(cfg.init_cov, shapes, relus, device, kl=cfg.init_kl)
        _write_config(self, cfg)
    ratio_old = start_class / end_class if start_class > 0 else 0.0
    base = torch.initial_seed() % (2 ** 31) + 1000 * task
    records = []
    print('\n==> dream init ({}, KL {}): fitting {} block inputs on {} images (old classes {:.2f})'.format(
        sampler.kind, sampler.kl, len(blocks), len(images), ratio_old))
    for k in range(len(blocks)):
        start = time.time()
        x = block_inputs(self.backbone, blocks, relus, images, k, use_cuda)[0]
        mean = x.mean(0)
        var = ((x - mean) ** 2).mean(0)
        v = (F.relu(x) if relus[k] else x).view(len(x), shapes[k][0], -1)
        cmean = v.mean((0, 2))
        cvar = ((v - cmean[None, :, None]) ** 2).mean((0, 2))
        del v
        rec = {'task': task, 'block': k, 'shape': list(shapes[k]), 'dim': x.shape[1], 'relu': relus[k],
               'n_images': len(x), 'ratio_old': ratio_old}
        if k > 0:
            rec['pmi_input_loss'], rec['pmi_input_kl'] = pmi_input_losses(blocks[k - 1], cmean, cvar)
        old = None
        if sampler.lcms is not None and sampler.mean[k] is not None and ratio_old > 0.0:
            gen = torch.Generator(device=device).manual_seed(base + k)
            old = sampler.draw(k, len(x), gen, relu=False).flatten(1).cpu()
        sampler.merge(k, mean.to(device), var.to(device), cmean.to(device), cvar.to(device), ratio_old)
        rec['std_mean'] = float(sampler.var[k].sqrt().mean())
        if sampler.lcms is not None:
            m, s = sampler.mean[k].cpu(), sampler.var[k].sqrt().clamp_min(1e-6).cpu()
            z = (x - m) / s
            old = None if old is None else (old - m) / s
            model = sampler.lcms[k]
            if not model.started:
                model.start(z)
            info = model.fit(z, old=old, ratio_old=ratio_old if old is not None else 0.0, steps=cfg.flat_steps,
                             batch=cfg.flat_batch, lr=cfg.flat_lr, seed=base + k)
            with torch.no_grad():
                ev = z[:512].to(device=device, dtype=torch.float64)
                nll = float(model.nll(ev, unit=True))
                nll_diag = float(0.5 * (ev ** 2).mean())
            rec.update(steps=cfg.flat_steps, loss_start=info['loss_start'], loss_end=info['loss_end'], nll_new=nll,
                       nll_new_diag=nll_diag, gain_vs_diag=nll_diag - nll)
            del z
        rec['fit_sec'] = round(time.time() - start, 2)
        records.append(rec)
        del x, old
    with open(os.path.join(self.local_path, 'init_fit_log.jsonl'), 'a') as fw:
        for r in records:
            fw.write(json.dumps(r) + '\n')
    losses = [r['pmi_input_loss'] for r in records if 'pmi_input_loss' in r]
    kls = [r['pmi_input_kl'] for r in records if 'pmi_input_kl' in r]
    line = ('==> dream init ({}): task {} fitted in {:.0f}s; real inputs under PMI\'s input loss: mean {:.4g} '
            '(per-channel KL to its targets: mean {:.4g}, max {:.4g})').format(
        sampler.kind, task, sum(r['fit_sec'] for r in records), sum(losses) / len(losses), sum(kls) / len(kls), max(kls))
    if sampler.lcms is not None:
        gains = [r['gain_vs_diag'] for r in records]
        line += '; NLL gain over independent coordinates (nats per dimension): mean {:.4f}, min {:.4f}, max {:.4f}'.format(
            sum(gains) / len(gains), min(gains), max(gains))
    print(line)


def _write_config(runner, cfg):
    config = {'init_cov': cfg.init_cov, 'init_kl': cfg.init_kl, 'inv_space': getattr(cfg, 'inv_space', 'input'),
              'alpha_frob': runner.inversion_params.get('alpha_frob'),
              'flat_images': cfg.flat_images, 'flat_steps': cfg.flat_steps, 'flat_batch': cfg.flat_batch,
              'flat_lr': cfg.flat_lr}
    with open(os.path.join(runner.local_path, 'init_config.json'), 'w') as fw:
        json.dump(config, fw, indent=2)
