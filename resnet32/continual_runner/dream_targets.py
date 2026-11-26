# -*-coding:utf8-*-
"""Dream targets with the class's correlation, and a log of how diverse the dreams are.

PMI makes every dream invert towards its own target feature at the penultimate layer (the 64 pooled features):
targets are drawn around the class mean with the class's standard deviations, independently per dimension, kept
by the contrastive selection when they are dissimilar, and rescaled to the class mean and standard deviation
(contrastive_selection). With --target_cov lcm or full the noise is drawn with the class's correlation R_c
instead, estimated from the same features PMI uses for the class mean and standard deviation (the teacher's
features of the class's real images when the class is new, of its dreams afterwards, see prepare_out_features):
'full' uses R_c itself (eigenvalues floored at 1e-3, as the dense models of the covariance ablation), 'lcm' an LCM
fitted to R_c by REMIX's fit. The marginal spread, the selection and the rescaling are unchanged, and the same random
numbers are drawn, so everything else stays paired with PMI or REMIX. contrastive_selection below is a copy of
class_wise_contrastive_buffer.contrastive_selection; the added lines end with '# target_cov'.

--log_dreams 1 appends one record to dream_stats.jsonl after every generation of dreams (no effect on training):
the teacher's statistics of the new dreams per BatchNorm input (pixels as rows): mean absolute off-diagonal
correlation, log-determinant of the correlation per channel and mean variance relative to the running variance,
with REMIX's target correlation for comparison; and at the penultimate layer, averaged over classes, the mean
absolute off-diagonal correlation and the mean pairwise cosine similarity of the dreams, of their targets and of
the class's real images (from the task that introduced the class).
"""
import json
import os
import pickle

import numpy as np
import torch

import utils
from continual_runner import class_wise_contrastive_buffer as buffer_module
from continual_runner import cov_ablation
from continual_runner.class_wise_contrastive_buffer import SelectContrastiveLoss
from inversion.cov_models import psd_correlation
from inversion.lcm import LCM

TARGET_COVS = ('diag', 'lcm', 'full')
_CFG = {}
_ORIG = {}
_CTX = {'corr': {}, 'real_corr': {}, 'real_cos': {}, 'chols': {}, 'ids': {}, 'targets': None}


def install(cfg):
    if _ORIG:
        return
    _CFG.update(target_cov=cfg.target_cov, log=bool(cfg.log_dreams))
    buf = buffer_module.ClassWiseContrastiveBuffer
    _ORIG.update(prepare_out_features=buffer_module.prepare_out_features, update_buffer=buf.update_buffer,
                 generate_features=buf.generate_features, generate=buf.generate_data_by_selection,
                 contrastive_selection=buffer_module.contrastive_selection)
    buffer_module.prepare_out_features = prepare_out_features
    buf.update_buffer = update_buffer
    buf.generate_features = generate_features
    if _CFG['target_cov'] != 'diag':
        buffer_module.contrastive_selection = contrastive_selection
    if _CFG['log']:
        buf.generate_data_by_selection = generate_data_by_selection
    print('==> dream targets: {} correlation{}'.format(_CFG['target_cov'], ', logging dream statistics' if _CFG['log'] else ''))


def read_features(path):
    feats = []
    with open(path, 'rb') as fr:
        while True:
            try:
                feat, _ = pickle.load(fr)
            except EOFError:
                break
            feats.append(np.asarray(feat, dtype=np.float64))
    return np.stack(feats) if feats else np.zeros((0, 0))


def class_stats(x):
    """Correlation (float64) and mean pairwise cosine similarity of the rows of x (n, D)."""
    x = torch.as_tensor(x, dtype=torch.float64)
    n, d = x.shape
    if n < 3:
        return torch.eye(d, dtype=torch.float64), float('nan')
    xc = x - x.mean(0)
    cov = xc.t() @ xc / (n - 1)
    std = torch.sqrt(torch.diagonal(cov).clamp(min=1e-12))
    corr = cov / (std[:, None] * std[None, :])
    corr.fill_diagonal_(1.0)
    u = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
    cos = float(((u.sum(0) ** 2).sum() - n) / (n * (n - 1)))
    return corr, cos


def summary(corr):
    """Mean absolute off-diagonal correlation and log-determinant of the correlation per dimension."""
    corr = corr.double().cpu()
    d = corr.shape[0]
    off = ~torch.eye(d, dtype=torch.bool)
    ev = torch.linalg.eigvalsh(0.5 * (corr + corr.t())).clamp(min=1e-12)
    return float(corr[off].abs().mean()), float(torch.log(ev).sum() / d)


def write_log(buf, name, record):
    with open(os.path.join(os.path.dirname(buf.local_path), name), 'a') as fw:
        fw.write(json.dumps(record) + '\n')


def prepare_out_features(teacher_model, data_loader, out_path, on_cuda, target_class, ori_teacher_model=None):
    out = _ORIG['prepare_out_features'](teacher_model, data_loader, out_path, on_cuda, target_class, ori_teacher_model)
    real = ori_teacher_model is None   # update_buffer: the old classes' dreams first (with the previous teacher), then real images
    for lab, path in out[0].items():
        corr, cos = class_stats(read_features(path))
        _CTX['corr'][int(lab)] = corr
        if real:
            _CTX['real_corr'][int(lab)], _CTX['real_cos'][int(lab)] = corr, cos
    return out


def class_cholesky(corrs, kind):
    """Cholesky factors of the correlation used for every class's targets, and a log record."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fit = cov_ablation._ORIG.get('fit', utils.fit_lcm_correlation)   # REMIX's fit, never the ablation wrapper
    chols, errs, abs_corr = {}, [], []
    for c, r in sorted(corrs.items()):
        d = r.shape[0]
        off = ~torch.eye(d, dtype=torch.bool)
        abs_corr.append(float(r[off].abs().mean()))
        if kind == 'full':
            target = psd_correlation(r)
        else:
            lcm = LCM(d).to(device)
            fit(lcm, r.float().to(device))
            target = lcm.correlation().detach().double().cpu()
        errs.append(float(torch.linalg.norm((target - r)[off]) / torch.linalg.norm(r[off]).clamp(min=1e-12)))
        chols[c] = torch.linalg.cholesky(target + 1e-6 * torch.eye(d, dtype=target.dtype)).float()
    return chols, {'target_cov': kind, 'classes': len(chols), 'mean_abs_corr': float(np.mean(abs_corr)),
                   'fit_err': float(np.mean(errs))}


def update_buffer(self, teacher_model, train_loader):
    _CTX['corr'] = {}
    _ORIG['update_buffer'](self, teacher_model, train_loader)
    if _CFG['target_cov'] != 'diag':
        _CTX['chols'], record = class_cholesky(_CTX['corr'], _CFG['target_cov'])
        record['task'] = self.seen_tasks - 1
        print('==> dream targets for the next task:', record)
        write_log(self, 'dream_targets_log.jsonl', record)


def generate_features(self, samples):
    _CTX['ids'] = {id(m): c for c, m in self.cls2mean.items()}   # contrastive_selection gets self.cls2mean[c] itself
    feats, labs = _ORIG['generate_features'](self, samples)
    _CTX['targets'] = (feats, labs)
    return feats, labs


def generate_data_by_selection(self, selection_agent, samples):
    _ORIG['generate'](self, selection_agent, samples)
    record = dream_stats(self)
    print('==> dream statistics:', {k: v for k, v in record.items() if k != 'layers'})
    write_log(self, 'dream_stats.jsonl', record)


@torch.no_grad()
def dream_stats(buf):
    teacher = buf.teacher_model
    backbone = teacher.backbone
    bns = [m for m in backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    mom = [[0, 0.0, 0.0] for _ in bns]

    def hook(i):
        def fn(module, inp, out):
            x = inp[0].permute(0, 2, 3, 1).reshape(-1, inp[0].shape[1]).double()
            mom[i][0] += x.shape[0]
            mom[i][1] = mom[i][1] + x.sum(0)
            mom[i][2] = mom[i][2] + x.t() @ x
        return fn

    modes = [m.training for m in teacher.modules()]
    teacher.eval()
    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(bns)]
    pool = torch.nn.AdaptiveAvgPool2d(1)
    feats = []
    try:
        for start in range(0, buf.train_samples.shape[0], 500):
            feats.append(pool(backbone(buf.train_samples[start:start + 500]))[:, :, 0, 0].double().cpu())
    finally:
        for h in handles:
            h.remove()
        for m, mode in zip(teacher.modules(), modes):
            m.training = mode
    lcms = getattr(buf.generator, 'lcms', None) if getattr(buf.generator, 'alpha_frob', 0.0) > 0 else None
    layers = []
    for i, bn in enumerate(bns):
        n, s, ss = mom[i]
        mean = s / n
        cov = ((ss - n * torch.outer(mean, mean)) / (n - 1)).cpu()
        var = torch.diagonal(cov)
        std = torch.sqrt(var.clamp(min=1e-12))
        rec = {'bn': i, 'C': int(cov.shape[0]),
               'var_ratio': float((var / bn.running_var.double().cpu().clamp(min=1e-12)).mean())}
        rec['dream_abs_corr'], rec['dream_logdet'] = summary(cov / (std[:, None] * std[None, :]))
        if lcms is not None:
            rec['target_abs_corr'], rec['target_logdet'] = summary(lcms[i].correlation().detach())
        layers.append(rec)
    z, y = torch.cat(feats), buf.train_labels.cpu().long()
    pen = {}
    sources = [('dream', z, y)]
    if _CTX['targets'] is not None and _CTX['targets'][0].shape[0] == z.shape[0]:
        sources.append(('target', _CTX['targets'][0], _CTX['targets'][1].long()))
    classes = sorted(set(y.tolist()))
    for name, x, lab in sources:
        stats = [class_stats(x[lab == c]) for c in classes]
        pen[name + '_abs_corr'] = float(np.mean([summary(r)[0] for r, _ in stats]))
        pen[name + '_logdet'] = float(np.mean([summary(r)[1] for r, _ in stats]))
        pen[name + '_cos'] = float(np.nanmean([cos for _, cos in stats]))
    real = [c for c in classes if c in _CTX['real_corr']]
    if real:
        pen['real_abs_corr'] = float(np.mean([summary(_CTX['real_corr'][c])[0] for c in real]))
        pen['real_logdet'] = float(np.mean([summary(_CTX['real_corr'][c])[1] for c in real]))
        pen['real_cos'] = float(np.nanmean([_CTX['real_cos'][c] for c in real]))
    record = {'task': buf.seen_tasks, 'dreams': int(z.shape[0]), 'target_cov': _CFG['target_cov'],
              'bn_dream_abs_corr': float(np.mean([l['dream_abs_corr'] for l in layers])),
              'bn_dream_logdet': float(np.mean([l['dream_logdet'] for l in layers])),
              'bn_var_ratio': float(np.mean([l['var_ratio'] for l in layers]))}
    if lcms is not None:
        record['bn_target_abs_corr'] = float(np.mean([l['target_abs_corr'] for l in layers]))
        record['bn_target_logdet'] = float(np.mean([l['target_logdet'] for l in layers]))
    record.update({'pen_' + k: v for k, v in pen.items()})
    record['layers'] = layers
    return record


def contrastive_selection(cont_model, cls_mean, cls_std, samples, batch_size, slt_rate, feat_dim, on_cuda,
                          tau=1.0, cur_feats=None):
    # mean and std are torch.Tensor
    chol = _CTX['chols'].get(_CTX['ids'].get(id(cls_mean)))  # target_cov
    all_feats = cur_feats
    cur_num = 0
    if cur_feats is not None:  # add function for reference features
        cur_num = cur_feats.shape[0]
    # iterative selection
    steps = int(samples // batch_size)
    if samples % batch_size != 0:
        steps += 1
    cont_loss = SelectContrastiveLoss(tau=tau)
    if slt_rate > 0:
        sup_batch = int(batch_size / slt_rate)
    else:
        sup_batch = batch_size
    mean_cont_loss = 0
    slt_cont_loss = 0
    # build loss function
    for i in range(steps):
        if all_feats is None:
            eps = torch.randn([min(batch_size, samples), feat_dim], dtype=torch.float32, requires_grad=False)
        else:
            eps = torch.randn([sup_batch, feat_dim], dtype=torch.float32, requires_grad=False)
        if chol is not None:  # target_cov
            eps = eps @ chol.t()  # target_cov
        feats = eps * cls_std + cls_mean
        if all_feats is None:
            all_feats = feats
            continue
        # rand_ids = random.sample(list(range(all_feats.shape[0])), min(int(samples * 0.5), all_feats.shape[0]))
        # other_feats = all_feats[np.array(rand_ids), :]
        other_feats = all_feats
        if on_cuda:
            feats = feats.cuda()
            other_feats = other_feats.cuda()
        with torch.no_grad():
            cont_out = cont_model(feats)
            other_out = cont_model(other_feats)
            losses = cont_loss(cont_out, other_out).detach().cpu().numpy()
        mean_cont_loss += np.sum(losses)
        slt_ids = np.argsort(losses)[:min(batch_size, samples - all_feats.shape[0])]
        slt_cont_loss += np.sum(losses[slt_ids])
        if on_cuda:
            feats = feats.cpu()
            all_feats = all_feats.cpu()
        slt_feats = feats[slt_ids, :]
        all_feats = torch.cat([all_feats, slt_feats], dim=0)
        if all_feats.shape[0] == samples:
            break
    all_feats = all_feats[cur_num:, :]
    # add function for compensating mean and std
    # aims to ensure selected feature have same statistics as real feature
    feats_mean = torch.mean(all_feats, dim=0)
    feats_std = torch.std(all_feats, dim=0)
    bias = cls_mean - feats_mean
    scale = cls_std / (feats_std + 1e-8)
    all_feats = (all_feats + bias) * scale
    return all_feats
