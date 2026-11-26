# -*-coding:utf8-*-
"""Stage 2: closed-form propagation of old-class Gaussians through the classifier (the ISDA bound, Wang et al.,
NeurIPS 2019; for old classes in class-incremental learning cf. IL2A, Zhu et al., NeurIPS 2021).

For a dreamed sample of old class c with pooled feature z, the cross-entropy averaged over z' ~ N(z, lam Sigma_c) is
at most (Jensen's inequality and the Gaussian moment-generating function) the cross-entropy of the shifted logits
    l~_y = w_y^T z + b_y + (lam / 2) (w_y - w_c)^T Sigma_c (w_y - w_c)      (no shift for y = c),
    L = log sum_y exp(l~_y) - l~_c,
an upper bound of the expected cross-entropy of N(z, Sigma_c) for lam = 1. Sigma_c is the covariance of the class's
dreamed features under the backbone at the start of each task (the dreams are images, so their features are those
of the current backbone), modelled as diagonal ('diag'), LCM ('lcm': diag(s) R diag(s), R fitted to the class's
correlation by REMIX's fit) or full sample covariance ('full'); 'none' is the same term with Sigma_c = 0, the control.
L is added as a separate term to every Stage-2 loss that replays dreams (head training, training with the backbone,
fine-tuning), weighted by --isda_weight times the cross-entropy weight of that stage. Features are detached, so it
trains only the classifier. The training loops below are copies of TaskClassContrastiveRunner.train_head,
TaskClassContrastiveRunner.train_with_backbone and finetuning.finetuning; the added lines end with '# isda'.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import utils
from continual_runner import cov_ablation
from continual_runner import finetuning as finetuning_module
from continual_runner import task_contrastive_cl_runner as runner_module
from inversion.lcm import LCM

COV_TYPES = ('none', 'diag', 'lcm', 'full')
_CFG = {}
_ORIG = {}
_STATE = {'sigma': None, 'shift': 0.0}


def install(cfg):
    if _ORIG:
        return
    _CFG.update(cov=cfg.isda_cov, lam=cfg.isda_lambda, weight=cfg.isda_weight)
    runner = runner_module.TaskClassContrastiveRunner
    _ORIG.update(prepare=runner.prepare_before_training, train_head=runner.train_head,
                 train_with_backbone=runner.train_with_backbone, finetuning=finetuning_module.finetuning)
    runner.prepare_before_training = prepare_before_training
    runner.train_head = train_head
    runner.train_with_backbone = train_with_backbone
    finetuning_module.finetuning = finetuning
    print('==> Stage-2 propagation of old-class Gaussians: Sigma_c {cov}, lambda = {lam}, weight = {weight}'.format(
        **_CFG))


def prepare_before_training(self, task_id):
    _ORIG['prepare'](self, task_id)
    _STATE['sigma'] = class_covariances(self, task_id)


def class_covariances(runner, task_id):
    """(old classes, D, D) covariance model of the pooled features of every old class's dreams under the backbone."""
    backbone, head, buf = runner.backbone, runner.head, runner.inv_buffer
    n_old = head.num_classes
    device = next(backbone.parameters()).device
    modes = [m.training for m in backbone.modules()]
    backbone.eval()
    n, s, ss = 0.0, 0.0, 0.0   # per-class counts, sums and sums of outer products (one-hot products: deterministic)
    with torch.no_grad():
        for i in range(0, buf.train_samples.shape[0], 500):
            z = head.neck(head.pool(backbone(buf.train_samples[i:i + 500].to(device)))[:, :, 0, 0]).double()
            onehot = F.one_hot(buf.train_labels[i:i + 500].to(device).long(), n_old).double()
            n = n + onehot.sum(0)
            s = s + onehot.t() @ z
            ss = ss + onehot.t() @ (z[:, :, None] * z[:, None, :]).flatten(1)
    for m, mode in zip(backbone.modules(), modes):
        m.training = mode
    dim = s.shape[1]
    mean = s / n.clamp(min=1.0)[:, None]
    cov = (ss.view(n_old, dim, dim) - n[:, None, None] * mean[:, :, None] * mean[:, None, :]) \
        / (n - 1.0).clamp(min=1.0)[:, None, None]
    cov = torch.where((n < 2)[:, None, None], torch.zeros_like(cov), cov)
    std = torch.sqrt(torch.diagonal(cov, dim1=1, dim2=2).clamp(min=1e-12))
    corr = cov / (std[:, :, None] * std[:, None, :])
    off = ~torch.eye(cov.shape[1], dtype=torch.bool, device=device)
    record = {'task': task_id, 'cov': _CFG['cov'], 'lambda': _CFG['lam'], 'weight': _CFG['weight'],
              'old_classes': n_old, 'dreams': int(n.sum()), 'dreams_per_class_min': int(n.min()),
              'mean_variance': float(torch.diagonal(cov, dim1=1, dim2=2).mean()),
              'mean_abs_corr': float(corr[:, off].abs().mean())}
    if _CFG['cov'] == 'none':
        sigma = torch.zeros_like(cov)
    elif _CFG['cov'] == 'diag':
        sigma = torch.diag_embed(torch.diagonal(cov, dim1=1, dim2=2))
    elif _CFG['cov'] == 'full':
        sigma = cov
    else:
        fit = cov_ablation._ORIG.get('fit', utils.fit_lcm_correlation)   # REMIX's fit, never the ablation wrapper
        sigma, errs = torch.zeros_like(cov), []
        for c in range(n_old):
            if n[c] < 2:
                continue
            target = corr[c].float().clone()
            target.fill_diagonal_(1.0)
            lcm = LCM(cov.shape[1]).to(device)
            fit(lcm, target)
            r = lcm.correlation().detach().double()
            errs.append(float(torch.linalg.norm((r - corr[c])[off]) / torch.linalg.norm(corr[c][off]).clamp(min=1e-12)))
            sigma[c] = r * std[c][:, None] * std[c][None, :]
        record['lcm_fit_err'] = float(np.mean(errs)) if errs else float('nan')
    print('==> old-class Gaussians for the propagated cross-entropy:', record)
    with open(os.path.join(runner.local_path, 'isda_log.jsonl'), 'a') as fw:
        fw.write(json.dumps(record) + '\n')
    return sigma.float()


def propagated_ce(head, feat_inv, inv_lab):
    """log sum_y exp(l~_y) - l~_c for the dreamed features of old classes inv_lab (detached), mean over the batch."""
    z = head.neck(head.pool(feat_inv.detach())[:, :, 0, 0])
    logits = head.classify(z)
    sigma = _STATE['sigma']
    if _CFG['cov'] != 'none' and _CFG['lam'] != 0:
        w = head.embeddings
        d = w[None, :, :] - w[:sigma.shape[0], None, :]           # (old class c, class y, D): w_y - w_c
        quad = torch.einsum('cyd,cde,cye->cy', d, sigma, d)      # (w_y - w_c)^T Sigma_c (w_y - w_c)
        shift = 0.5 * _CFG['lam'] * (F.one_hot(inv_lab, sigma.shape[0]).to(quad.dtype) @ quad)
        _STATE['shift'] = shift.detach().mean()
        logits = logits + shift
    return F.cross_entropy(logits, inv_lab)


def train_head(self, optimizer, data_loader, test_loaders, epoch, loss_fn, ft_loss_fn, ce_factor, ft_factor,
               hkd_loss_fn, hkd_factor, start_class, cls_count):
    for e in range(epoch):
        step = 0
        for data in data_loader:
            sp, lab = data
            if self.train_params['use_cuda']:
                sp = sp.cuda()
                lab = lab.cuda()
            feat = self.backbone(sp)
            out_logit = self.head(feat)
            l_ce = loss_fn(out_logit, lab)
            inv_data = self.inv_buffer.get_data(batch_size=sp.shape[0])
            inv_sp, inv_lab, teacher_logit = inv_data
            target_all = torch.cat([lab, inv_lab])
            feat_inv = self.backbone(inv_sp)
            inv_out = self.head(feat_inv)
            l_hkd = hkd_loss_fn(inv_out[:, :start_class], teacher_logit)
            # compute fine-tuning loss
            feat_detach = feat.detach()
            feat_inv_detach = feat_inv.detach()
            out_ft = self.head(torch.cat([feat_detach, feat_inv_detach], dim=0))
            lab_ft = target_all
            l_ft = ft_loss_fn(out_ft, lab_ft)
            loss = ce_factor * l_ce + hkd_factor * l_hkd * ft_factor * l_ft
            l_prop = propagated_ce(self.head, feat_inv, inv_lab)  # isda
            loss = loss + _CFG['weight'] * ce_factor * l_prop  # isda
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            indices, counts = target_all.cpu().unique(return_counts=True)
            cls_count[indices] += counts
            if step % 100 == 0:
                print('CE loss at step', step, 'is:', l_ce.item(), 'HKD loss is:', l_hkd.item(),
                      'FT loss:', l_ft.item())
                print('propagated CE:', l_prop.item(), 'mean logit shift:', float(_STATE['shift']))  # isda
            step += 1
        if (e + 1) % 40 == 0 and test_loaders is not None:
            accs = self.evaluation(test_loaders=test_loaders, backbone=self.backbone, head=self.head)
            print('accuracies at epoch', e + 1, 'is:', accs)
            print('all:', np.mean(accs), 'new:', accs[-1], 'old:', np.mean(accs[:-1]))


def train_with_backbone(self, optimizer, train_loader, test_loaders, epoch, ce_loss_fn, hkd_loss_fn, ft_loss_fn,
                        start_class, ce_factor, ft_factor, hkd_factor, rkd_factor, task_id, cls_count,
                        scheduler=None):
    for e in range(epoch):
        step = 0
        for data in train_loader:
            sp, lab = data
            if self.train_params['use_cuda']:
                sp = sp.cuda()
                lab = lab.cuda()
            feat = self.backbone(sp)
            out = self.head(feat)
            if task_id > 0:
                inv_data = self.inv_buffer.get_data(batch_size=sp.shape[0])
                inv_sp, inv_lab, teacher_logit = inv_data
                target_all = torch.cat([lab, inv_lab])
                # compute CE loss
                feat_inv = self.backbone(inv_sp)
                out_inv = self.head(feat_inv)
                if self.ce_mode == 'local':
                    l_ce = ce_loss_fn(out, lab)
                    loss = ce_factor * l_ce
                else:
                    l_ce = ce_loss_fn(torch.cat([out, out_inv], dim=0), target_all)
                    loss = ce_factor * l_ce
                # compute hard knowledge distillation loss
                l_hkd = hkd_loss_fn(out_inv[:, :start_class], teacher_logit)
                # compute relation knowledge distillation loss
                feat_new = self.feature_pool(feat)[:, :, 0, 0]
                self.old_model.head.feature_mode = True
                feat_old = self.old_model(sp).clone().detach()
                self.old_model.head.feature_mode = False
                l_rkd = self.rkd_loss(feat_new, feat_old)
                # compute fine-tuning loss
                feat_detach = feat.detach()
                feat_inv_detach = feat_inv.detach()
                out_ft = self.head(torch.cat([feat_detach, feat_inv_detach], dim=0))
                lab_ft = target_all
                l_ft = ft_loss_fn(out_ft, lab_ft)
                loss = loss + hkd_factor * l_hkd + rkd_factor * l_rkd * ft_factor * l_ft
                l_prop = propagated_ce(self.head, feat_inv, inv_lab)  # isda
                loss = loss + _CFG['weight'] * ce_factor * l_prop  # isda
                if step % 100 == 0:
                    print('ce loss:', l_ce.item(), 'hkd loss:', l_hkd.item(), 'rkd loss:', l_rkd.item(),
                          'ft loss:', l_ft.item())
                    print('propagated CE:', l_prop.item(), 'mean logit shift:', float(_STATE['shift']))  # isda
            else:
                l_ce = ce_loss_fn(out, lab)
                loss = ce_factor * l_ce
                target_all = lab
            if step % 100 == 0:
                print('total loss at step', step, 'is:', loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            indices, counts = target_all.cpu().unique(return_counts=True)
            cls_count[indices] += counts
            step += 1
        if scheduler is not None:
            scheduler.step()
        # evaluation
        if (e + 1) % self.train_params['eval_epoch'] == 0 and test_loaders is not None:
            accs = self.evaluation(test_loaders=test_loaders, backbone=self.backbone, head=self.head)
            print('accuracies at epoch', e + 1, 'is:', accs)
            if task_id > 0:
                print('Task:', task_id, 'all:', np.mean(accs), 'new:', accs[-1], 'old:', np.mean(accs[:-1]))
    return cls_count


def finetuning(backbone, head, model_old, class_count, optimizer, scheduler, train_loader, epochs, loss_factor,
               hkd_factor, start_class, hkd_loss_fn, generator=None, use_cuda=True, loss_dic=None, train_params=None):
    print('\t === start finetuning ===')
    # freeze backbone
    # finetuning_state = {}
    # finetuning_state["backbone"] = functions.freeze(backbone)
    # TODO: add feature-kd when backbone training is included.
    for e in range(epochs):
        class_weights = class_count.sum() / class_count.clamp(min=1)
        class_weights = class_weights.div(class_weights.min())
        if use_cuda:
            class_weights = class_weights.cuda()
        step = 0
        for data in train_loader:
            sp, lab = data
            if use_cuda:
                sp = sp.cuda()
                lab = lab.cuda()
            feat = backbone(sp)
            out = head(feat)
            target_all = lab
            if generator is not None:
                inv_data = generator.get_data(batch_size=sp.shape[0])
                inv_sp, inv_lab, logit = inv_data
                feat_inv = backbone(inv_sp)
                out_inv = head(feat_inv)
                target_all = torch.cat([lab, inv_lab])
                out = torch.cat([out, out_inv], dim=0)
                ce_loss = torch.nn.functional.cross_entropy(out, target_all, class_weights)
                if (loss_dic is not None and 'hkd_loss' in loss_dic) or hkd_loss_fn is not None:
                    l_hkd = hkd_loss_fn(out_inv[:, :start_class], logit)
                    loss = loss_factor * ce_loss + hkd_factor * l_hkd
                    if step % 100 == 0:
                        print('finetuning loss at step', step, 'is:', loss.item(),
                              'ce loss:', ce_loss.item(), 'hkd loss:', l_hkd.item())
                else:
                    loss = loss_factor * ce_loss
                    if step % 100 == 0:
                        print('finetuning loss at step', step, 'is:', ce_loss.item())
                l_prop = propagated_ce(head, feat_inv, inv_lab)  # isda
                loss = loss + _CFG['weight'] * loss_factor * l_prop  # isda
                if step % 100 == 0:  # isda
                    print('propagated CE:', l_prop.item(), 'mean logit shift:', float(_STATE['shift']))  # isda
            else:
                loss = loss_factor * torch.nn.functional.cross_entropy(out, target_all, class_weights)
                if step % 100 == 0:
                    print('finetuning loss at step', step, 'is:', loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            indices, counts = target_all.cpu().unique(return_counts=True)
            class_count[indices] += counts
            step += 1
        scheduler.step()
    # unfreeze backbone
    # functions.unfreeze(backbone, finetuning_state.pop("backbone", {}))
    return backbone, head
