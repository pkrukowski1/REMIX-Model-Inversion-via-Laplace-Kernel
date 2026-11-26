# -*-coding:utf8-*-
"""Which model of the inputs of the CLIP ViT's blocks captures their correlation best? Held-out likelihood on real
images, no training.

For every block: the real inputs of --images training images of the first task (the config's classes in the order of
--order_seed) and of --heldout other ones, standardised per coordinate on the first set. Each model is fitted on the
first set and scored on the second: the held-out log-likelihood gain over independent coordinates, in nats per
dimension, on the patch tokens (the class token is left out, so that every model is scored on the same coordinates).
The gain is also how much the KL divergence from the real inputs to the model is below the one to independent
coordinates (per dimension). LCMs, fitted as in the runs (FlatLCM.start, then FlatLCM.fit with --steps, --batch images
per step, --lr):
  feature_major  the LCM of the runs (inversion/dream_init.py): one chain through the tokens of a channel, then the
                 next channel
  token_major    one chain through the channels of a patch, then the next patch (channels ordered by similarity)
  per_patch      one LCM over the 768 channels, shared by all patches (channels ordered by similarity); patches
                 independent
  per_patch_raw  the same with the channels in their own order
  pca_lcm        the LCM of the runs on the channels' principal components: the 768 channels of every token rotated
                 by one rotation (the eigenvectors of channels_full's correlation), the rotated coordinates
                 standardised, then one chain through the tokens of a component, then the next component; the
                 rotation takes up the correlation inside a token, the chains the one across tokens
  pca_diag       the rotation alone: the rotated coordinates independent (pca_lcm without its chains)
References with full matrices instead of an LCM, the most each kind of model can gain:
  channels_full  one 768 x 768 correlation shared by all patches; patches independent
  patches_full   one 196 x 196 correlation shared by all channels; channels independent
  tokens_full    one full 196 x 196 covariance per channel, shrunk towards patches_full's (the weight of its own,
                 tokens_full_weight in the json, by cross-validation on the fit set); channels independent: about the
                 most that chains through the tokens of each channel can gain, whatever their number or orderings
                 (feature_major's kind of model with more chains)
  kron_full     both at once, multiplied (matrix normal: cov = U kron V, U across the patches, V across the channels,
                 maximum likelihood by alternating the two): the most a product of the two kinds can gain
  global_local   the mean of an image's patches, shared by all of them, and the deviations from it, each with a full
                 768 x 768 covariance (the mean's shrunk as Ledoit and Wolf): a part of the image shared by its patches
                 with its own correlation across channels, which a product cannot express
The backbone is CLIP's pre-trained ViT-B/16 without prompts or adapters, the part all the methods share. Block 1 is
the replayed patch-embedding map, blocks 2-13 the transformer blocks' inputs, block 14 the input of the projection.

  python3 tools/lcm_fit_check.py --config ./configs/codaprompt/cf100_inv.yaml     # or: sbatch scripts/lcm_fit_check.sh
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inversion import utils as inversion_utils
from inversion.dream_init import advance, to_rows
from inversion.flat_lcm import FlatLCM, lcm_quad

MODELS = ('feature_major', 'token_major', 'per_patch', 'per_patch_raw', 'pca_lcm', 'pca_diag', 'channels_full',
          'patches_full', 'tokens_full', 'kron_full', 'global_local')


def load(cfg, order_seed, n, device):
    """CLIP's visual encoder split into the inversion's blocks, and n images of the first task (CLIP's test transform),
    in a random order."""
    from torch.utils.data import DataLoader, Subset
    from clip_backbones.myclip import create_model_and_transforms
    from utils.data_manager import DataManager
    design = {'trainer': 'IVLP', 'vision_depth': 0, 'language_depth': 0, 'vision_ctx': 0, 'language_ctx': 0}
    clip_model, _, test_trfm, _ = create_model_and_transforms(cfg['backbone_type'], pretrained=cfg['pretrained_weight'],
                                                              design_details=design)
    visual = clip_model.visual.float().eval().to(device)
    for p in visual.parameters():
        p.requires_grad_(False)
    blocks, batch_dims, _ = inversion_utils.split_vit_blocks_prompt(model=visual, prompt=None, normalize=False,
                                                                     split_cnn=True)
    args = dict(cfg, seed=order_seed, order_seed=order_seed)
    args.setdefault('gadi', False)   # main.py's default; the CUB, ImageNet-R and DomainNet loaders read it
    dm = DataManager(cfg['dataset'], cfg['shuffle'], order_seed, cfg['init_cls'], cfg['increment'], args)
    ds = dm.get_dataset(np.arange(0, cfg['init_cls']), source='train', mode='test', trfm=test_trfm)
    if len(ds) < n:
        raise SystemExit('the first task has {} training images, fewer than --images + --heldout = {}'.format(len(ds), n))
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:n].tolist()
    loader = DataLoader(Subset(ds, idx), batch_size=100, num_workers=4)
    return blocks, batch_dims, torch.cat([b[1] for b in loader]).float()


def seriation(r):
    """An order of the channels with strongly correlated ones next to each other: the Fiedler vector of the
    normalised Laplacian of |r| (spectral seriation)."""
    s = r.abs()
    d = s.sum(1)
    lap = torch.eye(len(s), dtype=s.dtype, device=s.device) - s / torch.sqrt(d[:, None] * d[None, :])
    return torch.argsort(torch.linalg.eigh(lap)[1][:, 1] / d.sqrt())


def correlation(z, device, shrink=1e-3, chunk=65536):
    """The second moment of standardised rows (n, d) in float64 on the device, shrunk towards the identity."""
    r = torch.zeros(z.shape[1], z.shape[1], dtype=torch.float64, device=device)
    for i in range(0, len(z), chunk):
        zc = z[i:i + chunk].to(device=device, dtype=torch.float64)
        r += zc.T @ zc
    r /= len(z)
    return (1.0 - shrink) * r + shrink * torch.eye(len(r), dtype=r.dtype, device=device)


def gauss_gain(r, z, chunk=4096):
    """Held-out gain (nats per dimension) of N(0, r) over N(0, I) on standardised rows z (n, d)."""
    chol = torch.linalg.cholesky(r)
    logdet = 2.0 * torch.log(torch.diagonal(chol)).sum()
    quad, base = 0.0, 0.0
    for i in range(0, len(z), chunk):
        zc = z[i:i + chunk].to(device=r.device, dtype=torch.float64)
        quad += float(torch.linalg.solve_triangular(chol, zc.T, upper=False).pow(2).sum())
        base += float(zc.pow(2).sum())
    n, d = z.shape
    return 0.5 * (base - quad) / (n * d) - 0.5 * float(logdet) / d


@torch.no_grad()
def lcm_gain(lcm, z, sel=None, chunk=100):
    """Held-out gain (nats per dimension) of the LCM's correlation over N(0, I) on standardised rows z (n, D, on the
    CPU), on the coordinates sel only (the LCM's marginal on them is the LCM with their parameters)."""
    u, w, a = (t.double() for t in (*lcm.unit(), lcm.a))
    if sel is not None:
        u, w, a = (t[sel.to(t.device)] for t in (u, w, a))
    total, base, count = 0.0, 0.0, 0
    for i in range(0, len(z), chunk):
        zc = z[i:i + chunk] if sel is None else z[i:i + chunk][:, sel.cpu()]
        zc = zc.to(device=a.device, dtype=torch.float64)
        quad, logdet = lcm_quad(zc, u, w, a)
        total += float(0.5 * (logdet * len(zc) + quad.sum()))
        base += float(0.5 * zc.pow(2).sum())
        count += len(zc)
    return (base - total) / (count * len(u))


def fit_lcm(shape, z, steps, batch, lr, seed, device):
    lcm = FlatLCM(shape).to(device)
    start = time.time()
    lcm.start(z.to(device))
    info = lcm.fit(z, steps=steps, batch=batch, lr=lr, seed=seed)
    return lcm, round(time.time() - start, 1), info


def rotate(z, q, c, l, device, chunk=256):
    """Feature-major rows z (n, C L) with the channels of every token rotated: v -> q^T v (CPU, float32)."""
    qt = q.t().to(device=device, dtype=torch.float32)
    out = torch.empty_like(z)
    for i in range(0, len(z), chunk):
        zc = z[i:i + chunk].to(device).view(-1, c, l)
        out[i:i + chunk] = torch.matmul(qt, zc).reshape(len(zc), -1).cpu()
    return out


def rotated_gain(z, y, s, sel, chunk=256):
    """Held-out gain of independent rotated coordinates over N(0, I) on the coordinates sel (whole tokens) of the
    standardised rows z: y the rotated z divided by s, per coordinate. The rotation acts inside each token, so it keeps
    the norm of a token: the likelihood of z is that of y / s divided by the product of s."""
    base, quad, n = 0.0, 0.0, 0
    for i in range(0, len(z), chunk):
        base += float(z[i:i + chunk][:, sel].double().pow(2).sum())
        quad += float(y[i:i + chunk][:, sel].double().pow(2).sum())
        n += len(z[i:i + chunk])
    return (0.5 * (base - quad) - n * float(torch.log(s[sel].double()).sum())) / (n * len(sel))


def shrunk(m, shrink):
    """m shrunk towards its mean diagonal times the identity."""
    return (1.0 - shrink) * m + shrink * m.diagonal().mean() * torch.eye(len(m), dtype=m.dtype, device=m.device)


def lw_shrink(s, q4, n):
    """Ledoit and Wolf's (2004) shrinkage towards a multiple of the identity of second moments s (..., d, d) of n
    zero-mean rows; q4: the sum over the rows of |x|^4 (...)."""
    eye = torch.eye(s.shape[-1], dtype=s.dtype, device=s.device)
    mu = s.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
    d2 = (s - mu * eye).pow(2).sum((-2, -1))
    b2 = torch.clamp(q4 / n ** 2 - s.pow(2).sum((-2, -1)) / n, min=0.0)
    alpha = (torch.minimum(b2, d2) / d2.clamp_min(1e-300))[..., None, None]
    return alpha * mu * eye + (1.0 - alpha) * s


def ledoit_wolf(x):
    """The second moment of the rows of x (n, d), zero mean, shrunk as Ledoit and Wolf."""
    return lw_shrink(x.T @ x / len(x), x.pow(2).sum(1).pow(2).sum(), len(x))


def patch_blocks(z, c, l, first, device, chunk=200):
    """The patches of feature-major rows z (n, C L), images chunk by chunk: (b, C, P) in float64 on the device."""
    for i in range(0, len(z), chunk):
        yield z[i:i + chunk].view(-1, c, l)[:, :, first:].to(device=device, dtype=torch.float64)


def kron_fit(z, c, l, first, device, iters=5, shrink=1e-3):
    """Matrix normal of the patches Z (C, P) of the standardised rows z: cov = U kron V, U (P, P) across the patches,
    V (C, C) across the channels, by maximum likelihood, alternating the two from U = I (U's mean diagonal kept at 1)."""
    p, n = l - first, len(z)

    def channels(u):   # V = sum Z U^-1 Z^T / (n P)
        lu = torch.linalg.cholesky(u)
        v = torch.zeros(c, c, dtype=torch.float64, device=device)
        for zc in patch_blocks(z, c, l, first, device):
            b = torch.linalg.solve_triangular(lu, zc.transpose(1, 2), upper=False)   # L_U^-1 Z^T
            v += torch.einsum('bpc,bpd->cd', b, b)
        return shrunk(v / (n * p), shrink)

    def patches(v):    # U = sum Z^T V^-1 Z / (n C)
        lv = torch.linalg.cholesky(v)
        u = torch.zeros(p, p, dtype=torch.float64, device=device)
        for zc in patch_blocks(z, c, l, first, device):
            b = torch.linalg.solve_triangular(lv, zc, upper=False)                    # L_V^-1 Z
            u += torch.einsum('bcp,bcq->pq', b, b)
        u = shrunk(u / (n * c), shrink)
        return u / u.diagonal().mean()

    u = torch.eye(p, dtype=torch.float64, device=device)
    v = channels(u)
    for _ in range(iters):
        u = patches(v)
        v = channels(u)
    return u, v


def kron_gain(u, v, z, c, l, first, device):
    """Held-out gain (nats per dimension) of the matrix normal U kron V over N(0, I) on the patches of the rows z."""
    p = l - first
    lu, lv = torch.linalg.cholesky(u), torch.linalg.cholesky(v)
    logdet = 2.0 * float(c * torch.log(lu.diagonal()).sum() + p * torch.log(lv.diagonal()).sum())
    base, quad, n = 0.0, 0.0, 0
    for zc in patch_blocks(z, c, l, first, device):
        b = torch.linalg.solve_triangular(lv, zc, upper=False)                        # L_V^-1 Z
        e = torch.linalg.solve_triangular(lu, b.transpose(1, 2), upper=False)        # L_U^-1 (L_V^-1 Z)^T
        base += float(zc.pow(2).sum())
        quad += float(e.pow(2).sum())
        n += len(zc)
    return 0.5 * (base - quad - n * logdet) / (n * c * p)


def tokens_moments(z, c, l, first, device):
    """Second moments of the patches per channel (C, P, P) of the standardised rows z."""
    p = l - first
    s = torch.zeros(c, p, p, dtype=torch.float64, device=device)
    for zc in patch_blocks(z, c, l, first, device):
        s += torch.einsum('bcp,bcq->cpq', zc, zc)
    return s / len(z)


def tokens_scores(s, z, c, l, first, device):
    """On the patches of the rows z: the summed NLL under N(0, I), and under the per-channel covariances s (C, P, P),
    both without log(2 pi) / 2, and the number of rows."""
    chol = torch.linalg.cholesky(s)
    logdet = 2.0 * float(torch.log(chol.diagonal(dim1=1, dim2=2)).sum())
    base, quad, n = 0.0, 0.0, 0
    for zc in patch_blocks(z, c, l, first, device):
        e = torch.linalg.solve_triangular(chol, zc.permute(1, 2, 0), upper=False)   # (C, P, b)
        base += float(zc.pow(2).sum())
        quad += float(e.pow(2).sum())
        n += len(zc)
    return 0.5 * base, 0.5 * (quad + n * logdet), n


def tokens_fit(z, target, c, l, first, device, weights=(0.0, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95)):
    """One covariance of the patches per channel (C, P, P): w S_c + (1 - w) target, S_c the channel's second moment,
    target the correlation shared by all channels (patches_full's), w from `weights` by two-fold cross-validation
    on the images of z (S_c alone is too noisy: n images for P (P + 1) / 2 entries). Returns it and w."""
    half = len(z) // 2
    folds = ((z[:half], z[half:]), (z[half:], z[:half]))
    moments = [tokens_moments(a, c, l, first, device) for a, _ in folds]
    best = None
    for w in weights:
        loss = sum(tokens_scores(w * m + (1.0 - w) * target, b, c, l, first, device)[1]
                   for m, (_, b) in zip(moments, folds))
        if best is None or loss < best[0]:
            best = (loss, w)
    w = best[1]
    return w * tokens_moments(z, c, l, first, device) + (1.0 - w) * target, w


def tokens_gain(s, z, c, l, first, device):
    """Held-out gain (nats per dimension) of per-channel covariances s over N(0, I) on the patches of the rows z."""
    base, nll, n = tokens_scores(s, z, c, l, first, device)
    return (base - nll) / (n * c * (l - first))


def global_local_fit(z, c, l, first, device, shrink=1e-3):
    """The patches of an image as a part they share plus deviations: Z = g 1^T + E, g ~ N(0, G), the columns of E
    ~ N(0, S_e) independent. Their mean times sqrt(P), m = Z 1 / sqrt(P), is N(0, P G + S_e), independent of the
    deviations, whose P - 1 orthogonal components are N(0, S_e) each (together Z Z^T - m m^T): the maximum
    likelihood covariances S_m of m (shrunk as Ledoit and Wolf: one m per image) and S_e."""
    p = l - first
    ms, e = [], torch.zeros(c, c, dtype=torch.float64, device=device)
    for zc in patch_blocks(z, c, l, first, device):
        m = zc.sum(2) / math.sqrt(p)
        e += torch.einsum('bcp,bdp->cd', zc, zc) - m.T @ m
        ms.append(m)
    m = torch.cat(ms)
    return ledoit_wolf(m), shrunk(e / (len(m) * (p - 1)), shrink)


def global_local_gain(s_m, s_e, z, c, l, first, device):
    """Held-out gain (nats per dimension) of global_local_fit's model over N(0, I) on the patches of the rows z."""
    p = l - first
    lm, le = torch.linalg.cholesky(s_m), torch.linalg.cholesky(s_e)
    logdet = 2.0 * float(torch.log(lm.diagonal()).sum() + (p - 1) * torch.log(le.diagonal()).sum())
    base, quad, n = 0.0, 0.0, 0
    for zc in patch_blocks(z, c, l, first, device):
        m = (zc.sum(2) / math.sqrt(p)).T
        quad += float(torch.linalg.solve_triangular(lm, m, upper=False).pow(2).sum()
                      + torch.linalg.solve_triangular(le, zc, upper=False).pow(2).sum()
                      - torch.linalg.solve_triangular(le, m, upper=False).pow(2).sum())
        base += float(zc.pow(2).sum())
        n += len(zc)
    return 0.5 * (base - quad - n * logdet) / (n * c * p)


def compare(fit, hold, c, l, cls, steps, batch, lr, device, seed=0):
    """Gains of every model on one block: fit and hold are the rows (n, C L) of the block's input, feature-major (the
    l tokens of a channel consecutive); cls: whether token 0 is the class token (left out of the scores)."""
    mean = fit.mean(0)
    std = (fit - mean).pow_(2).mean(0).sqrt_().clamp_min_(1e-6)
    zf, zh = (fit - mean) / std, (hold - mean) / std
    first = 1 if cls else 0
    p = l - first   # patches
    out, secs = {}, {}

    def patches(z):   # (n, C L) feature-major -> (n, P, C): the patch vectors
        return z.view(len(z), c, l)[:, :, first:].transpose(1, 2)

    pf, ph = patches(zf).reshape(-1, c), patches(zh).reshape(-1, c)
    r = correlation(pf, device)
    out['channels_full'] = gauss_gain(r, ph)
    order = seriation(r).cpu()
    axes = torch.linalg.eigh(r)[1].flip(1)   # the channels' principal axes, the largest variance first
    rp = correlation(zf.view(len(zf), c, l)[:, :, first:].reshape(-1, p), device)
    out['patches_full'] = gauss_gain(rp, zh.view(len(zh), c, l)[:, :, first:].reshape(-1, p))

    for name, perm in (('per_patch', order), ('per_patch_raw', None)):
        rows_f, rows_h = (pf, ph) if perm is None else (pf[:, perm], ph[:, perm])
        lcm, secs[name], _ = fit_lcm((c,), rows_f.to(device), steps, batch * p, lr, seed, device)
        out[name] = lcm_gain(lcm, rows_h, chunk=4096)
        del lcm
    del pf, ph, rows_f, rows_h

    start = time.time()
    u, v = kron_fit(zf, c, l, first, device)
    out['kron_full'] = kron_gain(u, v, zh, c, l, first, device)
    s_m, s_e = global_local_fit(zf, c, l, first, device)
    out['global_local'] = global_local_gain(s_m, s_e, zh, c, l, first, device)
    s_t, out['tokens_full_weight'] = tokens_fit(zf, rp, c, l, first, device)
    out['tokens_full'] = tokens_gain(s_t, zh, c, l, first, device)
    secs['full'] = round(time.time() - start, 1)
    del u, v, s_m, s_e, s_t

    sel = torch.arange(c * l).view(c, l)[:, first:].reshape(-1)
    yf, yh = rotate(zf, axes, c, l, device), rotate(zh, axes, c, l, device)
    sy = yf.pow(2).mean(0).sqrt_().clamp_min_(1e-6)   # the rotated rows have mean 0 too
    yf.div_(sy)
    yh.div_(sy)
    out['pca_diag'] = rotated_gain(zh, yh, sy, sel)
    lcm, secs['pca_lcm'], _ = fit_lcm((c, l), yf.to(device), steps, batch, lr, seed, device)
    out['pca_lcm'] = out['pca_diag'] + lcm_gain(lcm, yh, sel)   # the chains' gain over the rotated coordinates
    del lcm, yf, yh

    lcm, secs['feature_major'], _ = fit_lcm((c, l), zf.to(device), steps, batch, lr, seed, device)
    out['feature_major'] = lcm_gain(lcm, zh, sel)
    del lcm

    def token_major(z):   # (n, L, C), the channels in the similarity order
        return z.view(len(z), c, l)[:, order, :].transpose(1, 2).reshape(len(z), l * c)

    lcm, secs['token_major'], _ = fit_lcm((l, c), token_major(zf).to(device), steps, batch, lr, seed, device)
    out['token_major'] = lcm_gain(lcm, token_major(zh), torch.arange(first * c, l * c))
    del lcm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, secs


def run(blocks, batch_dims, images, ids, n_fit, steps, batch, lr, device, report=print):
    records, h, prev = [], images, 0
    for k in sorted(ids):
        h, prev = advance(blocks, batch_dims, h, prev, k, device), k
        x = to_rows(h, batch_dims[k])
        c, l, cls = (h.shape[1], x.shape[1] // h.shape[1], False) if batch_dims[k] == 0 else (h.shape[2], h.shape[0], True)
        start = time.time()
        gains, secs = compare(x[:n_fit], x[n_fit:], c, l, cls, steps, batch, lr, device, seed=k)
        rec = {'block': k, 'channels': c, 'tokens': l, 'gain': gains, 'fit_sec': secs,
               'sec': round(time.time() - start, 1)}
        records.append(rec)
        report(rec)
        del x
    return records


def table(records):
    lines = ['| Block | ' + ' | '.join(MODELS) + ' |', '|---' * (len(MODELS) + 1) + '|']
    for r in records:
        lines.append('| {} | '.format(r['block']) + ' | '.join('{:.4f}'.format(r['gain'][m]) for m in MODELS) + ' |')
    lines.append('| mean | ' + ' | '.join('{:.4f}'.format(float(np.mean([r['gain'][m] for r in records])))
                                         for m in MODELS) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', default='./configs/codaprompt/cf100_inv.yaml')
    parser.add_argument('--order_seed', type=int, default=1993)
    parser.add_argument('--images', type=int, default=2000, help='fit set (as --flat_images in the runs)')
    parser.add_argument('--heldout', type=int, default=500)
    parser.add_argument('--blocks', default='1-14', help='e.g. 1-14 (all) or 1,2,8,14')
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch', type=int, default=128, help='images per step')
    parser.add_argument('--lr', type=float, default=0.02)
    parser.add_argument('--out', default='lcm_fit_check.json')
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(args.config) as fr:
        cfg = yaml.safe_load(fr)
    ids = sorted({int(v) for part in args.blocks.split(',') for v in
                  (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [part])})
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    blocks, batch_dims, images = load(cfg, args.order_seed, args.images + args.heldout, device)
    if max(ids) >= len(blocks) or min(ids) < 1:
        raise SystemExit('blocks 1 to {}'.format(len(blocks) - 1))
    print('{}: {} images of the first task ({} to fit, {} held out), blocks {}, LCM fit: {} steps of {} images, '
          'lr {}; gains in nats per dimension over independent coordinates, on held-out images'.format(
              args.config, len(images), args.images, args.heldout, ids, args.steps, args.batch, args.lr), flush=True)

    def report(rec):
        print('block {:2d} ({} x {}): '.format(rec['block'], rec['channels'], rec['tokens']) +
              ', '.join('{} {:+.4f}'.format(m, rec['gain'][m]) for m in MODELS) +
              ' ({:.0f}s)'.format(rec['sec']), flush=True)

    records = run(blocks, batch_dims, images, ids, args.images, args.steps, args.batch, args.lr, device, report)
    print('\n' + table(records))
    with open(args.out, 'w') as fw:
        json.dump({'config': args.config, 'order_seed': args.order_seed, 'images': args.images,
                   'heldout': args.heldout, 'steps': args.steps, 'batch': args.batch, 'lr': args.lr,
                   'records': records}, fw, indent=1)
    print('\nWrote ' + args.out)


if __name__ == '__main__':
    main()
