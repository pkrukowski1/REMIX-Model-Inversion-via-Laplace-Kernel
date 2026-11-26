# -*-coding:utf8-*-
"""--init_cov diag|lcm: PMI's layer-wise inversion of the CLIP ViT started from samples of the real block inputs, with
MoE-Adapter (models/moe_adapter.py), CODA-Prompt and VPT (models/codaprompt_inv.py).

PMI starts the input of every transformer block, and of the projection block after them, from N(mean_t, var_t) per
token t, one mean and variance for all 768 features (init_layer_input, block_input_stats<i>.pkl), and the replayed
patch-embedding map (the start block's input) from N(mean_c, var_c) per channel, at 2 x 2 before it grows to 14 x 14.
Here each of the token inputs ([L tokens, n, 768 features]; L = 197, more after the first block with prompt tokens)
starts from a Gaussian fitted to that block's inputs on the real data under the model being inverted (with
CODA-Prompt, each image with the prompts its own query selects, as in the forward pass):
  diag  mean and variance per coordinate (D = 768 L), independent coordinates;
  lcm   the same marginals, and the Laplace covariance model over the whole flattened input as the correlation
        (inversion/flat_lcm.py; feature-major, the L tokens of a feature consecutive; a draw is noise plus loadings
        times an Ornstein-Uhlenbeck path, O(D)).
--init_map: the replayed map starts from its own fitted Gaussian too, so every inverted input starts from the real
data, as the images do in the ResNet-32 runs, with PMI's schedule unchanged: the map starts at 2 x 2 and grows to
14 x 14, so the Gaussian is fitted to the real 14 x 14 maps reduced to 2 x 2 by the least-squares inverse of PMI's
enlargement (functions.Scale, bicubic): the 2 x 2 maps whose enlargement, what the block sees, is closest to the real
ones ([n, 768, 2, 2], the positions of a channel consecutive).
--first_layer full (main.py; also for PMI, its control): the replayed map is inverted at 14 x 14 for all the first
layer's iterations, without PMI's growth from 2 x 2, and starts from its fitted Gaussian ([n, 768, 14, 14]).
Otherwise (neither) the map keeps PMI's start.
--init_kl real (as in the ResNet-32 runs): PMI's KL input loss of the blocks with a fitted start compares every
channel, pooled over the positions (tokens, or map positions) and images, with the per-channel moments of the fitted
Gaussian (ChannelKL), instead of one pooled mean and variance per token (per channel for the map, PMI's statistics);
for the map, the moments of the real 14 x 14 maps, whatever size it starts at (PMI's targets are full-size statistics
too); same weight and schedule. --init_kl pmi keeps PMI's loss.
--inv_space noise: the blocks with a fitted start are inverted in the noise that drives their Gaussian instead of in
the input itself. A draw is x = mu + L eps with L L^T = Sigma (diag: S; lcm: S [diag(sqrt(u)), diag(w) P], P the map
from white noise to the Ornstein-Uhlenbeck path, eps standard normal), and gradient descent on eps moves x along
Sigma grad_x, the image of grad_eps = L^T grad_x (NoisePrecond applies Sigma in O(D)). NoiseAdam takes these steps with
Adam's momentum and one second moment per dream (eps is already white), so every iterate stays in
x_0 + Sigma span(grad_x): from x_0, the start, an exact fit of a linear block A x = t ends at Matheron's rule,
x_0 + Sigma A^T (A Sigma A^T)^-1 (t - A x_0), a sample of the inputs given the target under the Gaussian, where
descent on x ends at x_0 + A^T (A A^T)^-1 (t - A x_0), right only for Sigma proportional to the identity.
--noise_anchor lambda adds lambda ||eps - eps_0||^2 / 2, a pull back to the start, so that a linear block ends at
x_0 + Sigma A^T (A Sigma A^T + lambda I)^-1 (t - A x_0) (lambda relative to the scale of the fitting loss): over starts,
the posterior's mean for a target with noise of variance lambda, with a covariance smaller by lambda K K^T
(K = Sigma A^T (A Sigma A^T + lambda I)^-1); exact perturb-and-MAP would also add N(0, lambda I) to the target.
For nonlinear blocks all of this is randomize-then-optimize. The map is inverted in its noise when it does not grow (--first_layer full); while it grows
(PMI's schedule), in the input, as the end-to-end tuning.

After every task but the last (no dreams follow it), the block inputs of --flat_images images of the task are
computed under the trained model, one block at a time. The new moments are merged with the previous ones as a mixture
with weight (old classes / seen classes) on the old Gaussian, the proportions of REMIX's merge; for lcm, the
correlation is refitted by maximum likelihood (Adam from the previous parameters) to the mixture standardised by the
merged moments: the new inputs and as many draws of the previous Gaussian. The fit and the draws have their own
random generators, so the run's other randomness (data order, augmentations, dream targets) stays that of PMI with the
same seed. Per block and task: <local_path>/init_fit_log.jsonl, with two diagnostics of PMI's statistics
(block_input_stats<i>.pkl, the targets of its start and of its KL input loss): its KL input loss of the real inputs
(pmi_input_kl) and the KL from the real per-coordinate marginals to its start (pmi_start_kl, nats per coordinate)."""
import json
import os
import pickle
import time

import torch
import torch.nn.functional as F

from inversion import utils as inversion_utils
from inversion.flat_lcm import FlatLCM, apply_filter, default_chunk, filter_mats

_ORIG = {}
_CTX = {}
ROWS = 1000   # draws per FlatLCM.sample call, fewer above 2^24 / ROWS coordinates (float64 temporaries)


def install(args):
    if _ORIG:
        return
    name = args['model_name'].lower()
    if ('codaprompt' in name or name.startswith('vpt')) and 'inv' in name:
        from models import codaprompt_inv
        from inversion import layer_wise_clip_inversion_prompt as runner_module
        _ORIG.update(build=codaprompt_inv.Learner._build_inv_data)
        codaprompt_inv.Learner._build_inv_data = build_inv_data
    elif 'moe_adapter' in name and 'inv' in name and 'openset' not in name:
        from models import moe_adapter
        from inversion import layer_wise_clip_inversion as runner_module
        _ORIG.update(update=moe_adapter.Learner.update_buffer_params)
        moe_adapter.Learner.update_buffer_params = update_buffer_params
    else:
        raise SystemExit('--init_cov is implemented for model_name moe_adapter_inv (models/moe_adapter.py), '
                         'codaprompt_inv and vpt_inv (models/codaprompt_inv.py)')
    _CTX.update(cfg=args)
    _ORIG.update(layer=runner_module.LayerWiseCLIPInversion.init_layer_input)
    runner_module.LayerWiseCLIPInversion.init_layer_input = init_layer_input
    if args.get('inv_space') == 'noise':
        _ORIG.update(opt=runner_module.LayerWiseCLIPInversion.build_optimizer)
        runner_module.LayerWiseCLIPInversion.build_optimizer = build_optimizer
        print('==> dream initialisation: the blocks with a fitted start are inverted in its noise (NoiseAdam), '
              'anchor {}'.format(args.get('noise_anchor') or 0.0))
    print('==> dream initialisation: init_cov={}, init_kl={}, first layer {}, map start {} (images {}, steps {}, batch {}, '
          'lr {})'.format(args['init_cov'], args.get('init_kl') or 'pmi', args.get('first_layer') or 'grow',
                          'fitted' if args.get('init_map') or args.get('first_layer') == 'full' else 'PMI\'s',
                          args['flat_images'], args['flat_steps'], args['flat_batch'], args['flat_lr']))


def mix(mean_old, var_old, mean, var, ratio_old):
    """Mean and variance of the mixture (1 - ratio_old) N(mean, var) + ratio_old N(mean_old, var_old)."""
    m = ratio_old * mean_old + (1.0 - ratio_old) * mean
    return m, ratio_old * (var_old + (mean_old - m) ** 2) + (1.0 - ratio_old) * (var + (mean - m) ** 2)


def to_rows(x, batch_dim=1):
    """A block input as rows, features first: token inputs [L, n, C] as (n, C L), the tokens of a feature consecutive;
    the patch-embedding map [n, C, H, W] (batch_dim 0) as (n, C H W)."""
    if batch_dim == 0:
        return x.reshape(x.shape[0], -1)
    l, n, c = x.shape
    return x.permute(1, 2, 0).reshape(n, c * l)


def by_channel(mean, var, c):
    """Per-channel mean and variance, pooled over the positions, from the moments per coordinate of channel-major rows."""
    m, v = mean.view(c, -1), var.view(c, -1)
    cm = m.mean(1)
    return cm, (v + (m - cm[:, None]) ** 2).mean(1)


def coarse_projection(size, full):
    """(size^2, full^2): the least-squares inverse of PMI's enlargement of a size x size map to full x full
    (functions.Scale: bicubic): the coarse map whose enlargement is closest to a full-size one."""
    eye = torch.eye(size * size, dtype=torch.float64).view(-1, 1, size, size)
    up = F.interpolate(eye, size=(full, full), mode='bicubic').view(size * size, full * full).t()
    return torch.linalg.pinv(up).float()


class BlockSampler(object):
    """The Gaussian of every block input: mean and variance per coordinate of its rows, for 'lcm' a FlatLCM correlation
    over them; kl 'real': ChannelKL targets from its per-channel moments. Shapes: (tokens L, features C) for a token
    input [L, n, C], (C, H, W) for the patch-embedding map [n, C, H, W]."""

    def __init__(self, kind, shapes, device, seed, kl='pmi'):
        self.kind, self.kl, self.shapes = kind, kl, dict(shapes)
        self.mean, self.var = {}, {}
        self.coarse, self.target = {}, {}   # the map started below full size: its projection, its ChannelKL targets
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.lcms = (torch.nn.ModuleDict({str(k): FlatLCM(self.features_first(k)) for k in self.shapes}).to(device)
                     if kind == 'lcm' else None)

    def features_first(self, k):
        """The coordinates of block k's rows: (C, L) for a token input, (C, H, W) for the map."""
        s = self.shapes[k]
        return (s[1], s[0]) if len(s) == 2 else tuple(s)

    def channel_moments(self, k):
        """Per-channel mean and variance of block k's Gaussian, pooled over its positions."""
        return by_channel(self.mean[k], self.var[k], self.features_first(k)[0])

    def channel_targets(self, k):
        """The targets of ChannelKL: the per-channel moments of the real inputs at full size."""
        return self.target[k] if k in self.target else self.channel_moments(k)

    def merge_target(self, k, mean, var, ratio_old):
        if k in self.target and ratio_old > 0.0:
            mean, var = mix(self.target[k][0], self.target[k][1], mean, var, ratio_old)
        self.target[k] = (mean, var)

    def merge(self, k, mean, var, ratio_old):
        if k in self.mean and ratio_old > 0.0:
            mean, var = mix(self.mean[k], self.var[k], mean, var, ratio_old)
        self.mean[k], self.var[k] = mean, var

    @torch.no_grad()
    def rows(self, k, n, generator=None):
        """n draws (n, C L) of block k's input."""
        dim = self.mean[k].numel()
        if self.lcms is None:
            z = torch.randn(n, dim, generator=generator, device=self.mean[k].device)
        else:
            step = max(1, min(ROWS, (1 << 24) // dim))
            z = torch.cat([self.lcms[str(k)].sample(min(step, n - i), generator) for i in range(0, n, step)])
        return self.mean[k] + self.var[k].sqrt() * z

    def draw(self, k, n, generator=None):
        """n draws of block k's input, [L, n, C] or [n, C, H, W] (with the sampler's own generator by default)."""
        rows = self.rows(k, n, self.generator if generator is None else generator)
        if len(self.shapes[k]) == 3:
            return rows.view(n, *self.shapes[k])
        l, c = self.shapes[k]
        return rows.view(n, c, l).permute(2, 0, 1).contiguous()


class ChannelKL(object):
    """PMI's KL input loss (KLDivergence) with every channel, pooled over positions and images, compared with its own
    target N(mean_c, var_c); channel_dim 2 for token inputs [L, n, C], 1 for the map [n, C, H, W]."""

    def __init__(self, mean, var, channel_dim):
        self.mean, self.var, self.channel_dim = mean, var, channel_dim

    def compute_loss(self, x):
        v = x.movedim(self.channel_dim, 0).reshape(x.shape[self.channel_dim], -1)
        mean = v.mean(1)
        var = ((v - mean[:, None]) ** 2).mean(1) + 1e-8
        r = torch.log(self.var) - torch.log(var + 1e-8) - (1 - (var + (mean - self.mean) ** 2) / self.var)
        return 0.5 * r.mean()


class NoisePrecond(object):
    """Sigma g for a gradient g of block k's input (in the block's layout: [L, n, C], or [n, C, H, W] for the map),
    Sigma = S R S the block's Gaussian: S the standard deviations, R the LCM's correlation diag(u) + diag(w) K diag(w),
    K_ij = exp(-|a_i - a_j|) applied by one forward and one backward pass of its filter (O(D)), or R = I (diag)."""

    def __init__(self, sampler, k, batch_dim, dtype=torch.float32):
        self.shape, self.batch_dim = sampler.shapes[k], batch_dim
        self.std = sampler.var[k].sqrt().to(dtype)
        self.noise_dims = 2 * self.std.numel()   # per dream, the LCM's eps; the same for diag, so that the two give
        # the same steps for the same covariance (the LCM with w = 0 is the diagonal Gaussian)
        self.u = None
        if sampler.lcms is not None:
            lcm = sampler.lcms[str(k)]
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
        if len(self.shape) == 3:
            r = g.reshape(g.shape[0], -1)
        else:
            l, c = self.shape
            r = g.permute(1, 2, 0).reshape(g.shape[1], c * l)
        r = r.to(self.std.dtype) * self.std
        if self.u is not None:
            wr = (self.w * r)[:, self.perm]
            kr = torch.empty_like(wr)
            kr[:, self.perm] = self.kernel(wr)
            r = self.u * r + self.w * kr
        r = (r * self.std).to(g.dtype)
        if len(self.shape) == 3:
            return r.view_as(g)
        return r.view(g.shape[1], self.shape[1], self.shape[0]).permute(2, 0, 1)


class NoiseAdam(torch.optim.Optimizer):
    """Adam on the noise eps of x = mu + L eps, written in x: grad_eps = L^T q with q = grad_x (+ anchor c), and its
    image in x is Sigma q (NoisePrecond), the step direction, with Adam's momentum; the second moment is one per dream,
    the mean square of grad_eps, q^T Sigma q over the dream's noise coordinates, instead of one per coordinate, so that
    every iterate stays in x_0 + Sigma span(grad_x) (Matheron's rule at an exact fit of a linear block). anchor: the
    gradient anchor (eps - eps_0) of anchor ||eps - eps_0||^2 / 2, tracked through c with x - x_0 = Sigma c, so that
    eps - eps_0 = L^T c (the iterates' eps never leave x_0's + range(L^T)): its image in x is anchor (x - x_0), and it
    counts in the second moment. adaptive False: plain gradient descent on eps with momentum betas[0]."""

    def __init__(self, x, precond, lr, betas=(0.9, 0.999), eps=1e-8, anchor=0.0, adaptive=True):
        super().__init__([x], dict(lr=lr))
        self.x, self.precond, self.betas, self.eps = x, precond, betas, eps
        self.anchor, self.adaptive = anchor, adaptive
        self.c = torch.zeros_like(x) if anchor else None
        self.m, self.mc, self.v, self.t = None, None, None, 0

    @torch.no_grad()
    def step(self, closure=None):
        g = self.x.grad
        if g is None:
            return None
        b1, b2 = self.betas
        lr = self.param_groups[0]['lr']
        self.t += 1
        q = g + self.anchor * self.c if self.anchor else g
        d = self.precond(q)                                               # Sigma q: grad_eps in x
        dims = [i for i in range(g.dim()) if i != self.precond.batch_dim]
        msq = (q * d).sum(dims, keepdim=True).clamp_min_(0.0) / self.precond.noise_dims   # mean square of grad_eps
        self.m = d if self.m is None else self.m.mul_(b1).add_(d)          # sum of b1^(t-s) d_s
        if self.anchor:
            self.mc = q.clone() if self.mc is None else self.mc.mul_(b1).add_(q)
        if self.adaptive:
            self.v = (1.0 - b2) * msq if self.v is None else self.v.mul_(b2).add_(msq, alpha=1.0 - b2)
            vh = self.v / (1.0 - b2 ** self.t)
            step = lr * (1.0 - b1) / (1.0 - b1 ** self.t) / (vh.sqrt() + self.eps)   # Adam's bias corrections
        else:
            step = lr
        self.x.sub_(step * self.m)
        if self.anchor:
            self.c.sub_(step * self.mc)
        return None


def build_optimizer(self, inputs, layer_wise, is_input, lr, milestones):
    """--inv_space noise: NoiseAdam for an input started from its fitted Gaussian; the runner's optimiser otherwise."""
    precond = getattr(inputs, '_noise_precond', None)
    if precond is None:
        return _ORIG['opt'](self, inputs, layer_wise, is_input, lr, milestones)
    return NoiseAdam(inputs, precond, lr, anchor=float(_CTX['cfg'].get('noise_anchor') or 0.0)), None


def update_buffer_params(self, train_loader, start_class, end_class, batch_dims_map=None):
    """MoE-Adapter: the fit under the inversion model (the trained network's visual encoder), then the original."""
    blocks, batch_dims = inversion_utils.split_clip_blocks(
        model=self.inv_model, normalize=False, split_cnn=self.args['start_block'] > 0)
    fit_sampler(self, train_loader, start_class, end_class, self.inv_model, blocks, batch_dims)
    return _ORIG['update'](self, train_loader, start_class, end_class, batch_dims_map)


def build_inv_data(self):
    """CODA-Prompt: the fit under the frozen copy of the trained network (its blocks as the inversion splits them, the
    prompts of each image chosen by its own query), then the dreams."""
    model = self.old_model
    blocks, batch_dims, use_prompt = inversion_utils.split_vit_blocks_prompt(
        model=model.clip_model.visual, prompt=model.prompt, normalize=False, split_cnn=True)
    fit_sampler(self, getattr(self, 'stat_loader', self.train_loader), self._known_classes, self._total_classes, model,
                blocks, batch_dims, query_fn=model.query, use_prompt=use_prompt)
    return _ORIG['build'](self)


def init_layer_input(self, idx, input_shape, batch_dim):
    """PMI's initialisation with the input replaced by a draw of the block's Gaussian; its KL input loss kept with
    --init_kl pmi, every channel compared with the fitted Gaussian's with --init_kl real (ChannelKL)."""
    inputs, input_loss = _ORIG['layer'](self, idx, input_shape, batch_dim)
    sampler = getattr(self, 'init_sampler', None)
    if sampler is None or idx not in sampler.shapes:
        return inputs, input_loss
    x = sampler.draw(idx, input_shape[batch_dim]).to(inputs.device)
    if list(x.shape) != list(input_shape):
        raise ValueError('block {}: draws {} for inputs {}'.format(idx, tuple(x.shape), tuple(input_shape)))
    if sampler.kl == 'real':
        cm, cv = sampler.channel_targets(idx)
        input_loss = ChannelKL(cm.to(inputs.device), cv.clamp_min(1e-6).to(inputs.device), 1 if batch_dim == 0 else 2)
    x.requires_grad_(True)
    cfg = _CTX['cfg']
    if cfg.get('inv_space') == 'noise' and idx not in sampler.coarse and (
            idx != self.start_block or cfg.get('first_layer') == 'full'):
        x._noise_precond = NoisePrecond(sampler, idx, batch_dim)   # build_optimizer: NoiseAdam
    return x, input_loss


@torch.no_grad()
def collect_images(loader, limit):
    """The first `limit` images of the loader (CPU); its batches are (index, image, label). The global random state
    is restored afterwards (iterating the loader draws from it)."""
    out, seen = [], 0
    with torch.random.fork_rng(devices=[]):
        for batch in loader:
            x = batch[1][:limit - seen]
            out.append(x.float())
            seen += len(x)
            if seen >= limit:
                break
    return torch.cat(out)


@torch.no_grad()
def advance(blocks, batch_dims, h, start, stop, device, queries=None, use_prompt=None, batch=100):
    """Inputs of block `stop` from the inputs h of block `start` (CPU, float32), batch by batch on the device; with
    prompts (CODA-Prompt), the prompted blocks get the queries (n, d) of the batch's images."""
    if start == stop:
        return h
    seq = torch.nn.Sequential(*blocks[start:stop])
    prompted = [blocks[j] for j in range(start, stop) if use_prompt is not None and use_prompt[j]]
    dim_in, dim_out = batch_dims[start], batch_dims[stop]
    n = h.shape[dim_in]
    out = []
    for i in range(0, n, batch):
        for block in prompted:
            block.set_query(query=queries[i:i + batch].to(device))
        out.append(seq(h.narrow(dim_in, i, min(batch, n - i)).to(device)).float().cpu())
    return torch.cat(out, dim_out)


def pmi_diagnostics(path, mean, var, shape):
    """PMI's targets of the block (block_input_stats<i>.pkl: N(rm, rv) per token for a token input, per channel for the
    map) against the real inputs, from their per-coordinate moments: its KL input loss of the real inputs
    (KLDivergence on all of them) and the mean KL from the real marginals to its start (real variances clamped at
    1e-6)."""
    if not os.path.exists(path):
        return {}
    with open(path, 'rb') as fr:
        stats = pickle.load(fr)['total']
    rm, rv = stats[0].double().flatten(), stats[1].double().flatten()
    if len(shape) == 3:   # the map (C, H, W): per channel, pooled over its positions
        m, v = mean.double().view(shape[0], -1), var.double().view(shape[0], -1)
        tm = m.mean(1)
        tv = (v + (m - tm[:, None]) ** 2).mean(1) + 1e-8
        rm_c, rv_c = rm[:, None], rv[:, None]
    else:                 # tokens (L, C): per token, pooled over the features
        l, c = shape
        m, v = mean.double().view(c, l), var.double().view(c, l)
        tm = m.mean(0)
        tv = (v + (m - tm) ** 2).mean(0) + 1e-8
        rm_c, rv_c = rm[None, :], rv[None, :]
    r = torch.log(rv) - torch.log(tv + 1e-8) - (1 - (tv + (tm - rm) ** 2) / rv)
    v = v.clamp_min(1e-6)
    kl = 0.5 * (torch.log(rv_c / v) + (v + (m - rm_c) ** 2) / rv_c - 1)
    return {'pmi_input_kl': float(0.5 * r.mean()), 'pmi_start_kl': float(kl.mean())}


@torch.no_grad()
def mean_nll(lcm, z, device, rows=512, chunk=128):
    """NLL per dimension of the first `rows` rows of z under the LCM correlation and under independent coordinates."""
    total, total_diag, count = 0.0, 0.0, 0
    for i in range(0, min(rows, len(z)), chunk):
        ev = z[i:min(i + chunk, rows)].to(device=device, dtype=torch.float64)
        total += float(lcm.nll(ev, unit=True)) * len(ev)
        total_diag += float(0.5 * (ev ** 2).mean()) * len(ev)
        count += len(ev)
    return total / count, total_diag / count


def fit_sampler(self, train_loader, start_class, end_class, model, blocks, batch_dims, query_fn=None, use_prompt=None):
    """Fits (task 0) or updates the block-input Gaussians of the blocks after the start block (and of the start block's
    input, the replayed map, with --init_map or --first_layer full, at the size the first layer starts at), sets them
    on the inversion runner. query_fn: the query of a batch of images for the prompted blocks (CODA-Prompt)."""
    cfg, task = _CTX['cfg'], self._cur_task
    device = next(model.parameters()).device
    first = self.args['start_block']
    ids = [k for k in range(first + 1, len(blocks)) if batch_dims[k] == 1]
    if cfg.get('first_layer') == 'full' or cfg.get('init_map'):
        ids = [first] + ids
    was_training = model.training
    model.eval()
    images = collect_images(train_loader, cfg['flat_images'])
    queries = None
    if query_fn is not None:
        with torch.no_grad():
            queries = torch.cat([query_fn(images[i:i + 100].to(device)).float().cpu()
                                 for i in range(0, len(images), 100)])
    sampler = getattr(self, 'init_sampler', None)
    if sampler is None:
        h, prev, shapes, q1 = images[:1], 0, {}, None if queries is None else queries[:1]
        for k in ids:
            h, prev = advance(blocks, batch_dims, h, prev, k, device, queries=q1, use_prompt=use_prompt), k
            shapes[k] = tuple(h.shape[1:]) if batch_dims[k] == 0 else (h.shape[0], h.shape[2])
        coarse = {}
        if first in shapes:   # the map's size when the first layer starts (2 with PMI's growth, 14 with full)
            c, full = shapes[first][0], shapes[first][-1]
            with torch.no_grad():
                size = blocks[first - 1](images.new_zeros([1] + list(self.inversion_runner.image_size)).to(device)).shape[-1]
            if size != full:
                shapes[first], coarse[first] = (c, size, size), coarse_projection(size, full)
        sampler = BlockSampler(cfg['init_cov'], shapes, device, seed=torch.initial_seed() % (2 ** 31) + 1,
                               kl=cfg.get('init_kl') or 'pmi')
        sampler.coarse = coarse
        self.init_sampler = sampler
        _write_config(self, cfg, shapes)
    ratio_old = start_class / end_class if start_class > 0 else 0.0
    base = torch.initial_seed() % (2 ** 31) + 1000 * task
    stat_dir = self.inversion_runner.local_path
    print('\n==> dream init ({}): fitting {} block inputs on {} images (old classes {:.2f})'.format(
        sampler.kind, len(ids), len(images), ratio_old))
    records, h, prev = [], images, 0
    del images
    for k in ids:
        start = time.time()
        h, prev = advance(blocks, batch_dims, h, prev, k, device, queries=queries, use_prompt=use_prompt), k
        x = to_rows(h, batch_dims[k])
        mean = x.mean(0)
        var = (x - mean).pow_(2).mean(0)
        if k in sampler.coarse:   # the map, started below full size: ChannelKL targets at full size, rows reduced
            sampler.merge_target(k, *[t.to(device) for t in by_channel(mean, var, h.shape[1])], ratio_old)
            x = torch.matmul(x.view(len(x), h.shape[1], -1), sampler.coarse[k].t()).reshape(len(x), -1)
            mean = x.mean(0)
            var = (x - mean).pow_(2).mean(0)
        rec = {'task': task, 'block': k, 'shape': list(sampler.shapes[k]), 'dim': x.shape[1], 'n_images': len(x),
               'ratio_old': ratio_old}
        rec.update(pmi_diagnostics(os.path.join(stat_dir, 'block_input_stats{}.pkl'.format(k)), mean, var,
                                   sampler.shapes[k]))
        old = None
        if sampler.lcms is not None and k in sampler.mean and ratio_old > 0.0:
            gen = torch.Generator(device=device).manual_seed(base + k)
            old = torch.cat([sampler.rows(k, min(500, len(x) - i), gen) for i in range(0, len(x), 500)])
        sampler.merge(k, mean.to(device), var.to(device), ratio_old)
        rec['std_mean'] = float(sampler.var[k].sqrt().mean())
        if sampler.lcms is not None:   # the standardised rows on the device for the fit
            m, s = sampler.mean[k], sampler.var[k].sqrt().clamp_min(1e-6)
            z = (x.to(device) - m).div_(s)
            old = None if old is None else old.sub_(m).div_(s)
            lcm = sampler.lcms[str(k)]
            if not lcm.started:
                lcm.start(z)
            info = lcm.fit(z, old=old, ratio_old=ratio_old if old is not None else 0.0, steps=cfg['flat_steps'],
                           batch=cfg['flat_batch'], lr=cfg['flat_lr'], seed=base + k)
            nll, nll_diag = mean_nll(lcm, z, device)
            rec.update(steps=cfg['flat_steps'], loss_start=info['loss_start'], loss_end=info['loss_end'], nll_new=nll,
                       nll_new_diag=nll_diag, gain_vs_diag=nll_diag - nll)
            del z
        rec['fit_sec'] = round(time.time() - start, 2)
        records.append(rec)
        del x, old
    del h
    model.train(was_training)
    self.inversion_runner.init_sampler = sampler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with open(os.path.join(self.local_path, 'init_fit_log.jsonl'), 'a') as fw:
        for r in records:
            fw.write(json.dumps(r) + '\n')
    line = '==> dream init ({}): task {} fitted in {:.0f}s'.format(
        sampler.kind, task, sum(r['fit_sec'] for r in records))
    kls = [r['pmi_start_kl'] for r in records if 'pmi_start_kl' in r]
    if kls:
        line += '; PMI\'s start against the real marginals: KL per coordinate mean {:.4g} (blocks {:.4g} to {:.4g})'.format(
            sum(kls) / len(kls), min(kls), max(kls))
    if sampler.lcms is not None:
        gains = [r['gain_vs_diag'] for r in records]
        line += '; NLL gain over independent coordinates (nats per dimension): mean {:.4f}, min {:.4f}, max {:.4f}'.format(
            sum(gains) / len(gains), min(gains), max(gains))
    print(line)


def _write_config(learner, cfg, shapes):
    config = {'init_cov': cfg['init_cov'], 'init_kl': cfg.get('init_kl') or 'pmi',
              'first_layer': cfg.get('first_layer') or 'grow', 'init_map': bool(cfg.get('init_map')),
              'inv_space': cfg.get('inv_space') or 'input', 'noise_anchor': float(cfg.get('noise_anchor') or 0.0),
              'alpha_frob': cfg.get('alpha_frob'),
              'flat_images': cfg['flat_images'],
              'flat_steps': cfg['flat_steps'], 'flat_batch': cfg['flat_batch'], 'flat_lr': cfg['flat_lr'],
              'blocks': {str(k): list(s) for k, s in shapes.items()}}
    with open(os.path.join(learner.local_path, 'init_config.json'), 'w') as fw:
        json.dump(config, fw, indent=2)
