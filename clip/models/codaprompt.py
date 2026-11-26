import logging
import math
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from torch.nn import functional as F
from torch.utils.data import DataLoader
from models.base import BaseLearner
from utils.toolkit import tensor2numpy, cosine_lr
from clip_backbones.vit_codaprompt import get_vl_codaprompt


def epoch_cosine(optimizer, init_lr, epochs, iters_per_epoch):
    # the official schedule: its CosineSchedule (utils/schedulers.py), stepped at the start of every epoch but the first,
    # init_lr * cos(99 pi t / (200 (K - 1))) with t = max(epoch - 1, 0), as the scheduler restarts its count at t = 0
    def step(iteration):
        t = max(iteration // iters_per_epoch - 1, 0)
        lr = init_lr if epochs == 1 else init_lr * math.cos(99 * math.pi * t / (200 * (epochs - 1)))
        for group in optimizer.param_groups:
            group['lr'] = lr
    return step


class Learner(BaseLearner):
    def __init__(self, args):
        super().__init__(args)

        self._network, self.train_trfm, self.test_trfm, self.stat_trfm = get_vl_codaprompt(args, args['n_classes'])

        # coda_recipe official: as the official code, the per-epoch cosine schedule, drop_last, and the epochs of its
        # config for the dataset (official_epochs; its transforms and prefix prompts: clip_backbones/vit_codaprompt.py)
        self.official = args.get('coda_recipe') == 'official'
        self.batch_size = args["batch_size"]
        self.epochs = (args.get('official_epochs') or args['tuned_epoch']) if self.official else args['tuned_epoch']
        self.init_lr = args["init_lr"]
        self.weight_decay = args["weight_decay"] if args.get("weight_decay") is not None else 0.0
        self.args = args

    def _net(self):
        return self._network.module if isinstance(self._network, nn.DataParallel) else self._network

    def after_task(self):
        self._known_classes = self._total_classes

    def incremental_train(self, data_manager, tb_logger=None):
        self._cur_task += 1
        self._total_classes = self._known_classes + data_manager.get_task_size(self._cur_task)
        if self._cur_task > 0:
            # new prompt components for this task (Gram-Schmidt init); earlier ones are frozen in the forward pass
            self._net().prompt.process_task_count()
        logging.info("Learning on {}-{}".format(self._known_classes, self._total_classes))

        if self._memory_size > 0:
            logging.info(f"Rehearsal mode: training with memory size {self._memory_size}, fixed memory {self._fixed_memory}, {self._memory_per_class} per class")
            train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train", appendent=self._get_memory(), trfm=self.train_trfm)
        else:
            logging.info("Rehearsal free mode")
            train_dataset = data_manager.get_dataset(np.arange(self._known_classes, self._total_classes), source="train", mode="train", trfm=self.train_trfm)
        self.train_dataset = train_dataset
        self.data_manager = data_manager
        drop_last = self.official and len(train_dataset) >= self.batch_size
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=8,
                                       pin_memory=True, drop_last=drop_last)
        test_dataset = data_manager.get_dataset(np.arange(0, self._total_classes), source="test", mode="test", trfm=self.test_trfm)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=8, pin_memory=True)

        if len(self._multiple_gpus) > 1:
            print('Multiple GPUs')
            self._network = nn.DataParallel(self._network, self._multiple_gpus)
        self._train(self.train_loader, self.test_loader, tb_logger)
        if self._memory_size > 0:
            self.build_rehearsal_memory(data_manager, self.samples_per_class)
        if len(self._multiple_gpus) > 1:
            self._network = self._network.module

    def _build_optimizer(self):
        params = [p for p in self._network.parameters() if p.requires_grad]
        if str(self.args.get('optimizer', 'adam')).lower() == 'sgd':
            return torch.optim.SGD(params, lr=self.init_lr, momentum=0.9, weight_decay=self.weight_decay)
        return torch.optim.Adam(params, lr=self.init_lr, betas=(0.9, 0.999), weight_decay=self.weight_decay)

    def _train(self, train_loader, test_loader, tb_logger):
        self._network.to(self._device)

        enabled = set()
        for name, param in self._network.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        logging.info(f"Parameters to be updated: {enabled}")

        optimizer = self._build_optimizer()
        if self.official:
            scheduler = epoch_cosine(optimizer, self.init_lr, self.epochs, len(train_loader))
        else:
            scheduler = cosine_lr(optimizer, self.init_lr, 0, len(train_loader) * self.epochs)
        self._init_train(train_loader, test_loader, optimizer, scheduler, tb_logger)

    def _batch_loss(self, inputs, targets):
        output, prompt_loss = self._network(inputs, task_id=self._cur_task, train=True)
        logits = output[:, :self._total_classes]
        if self._mask_old_classes():
            logits[:, :self._known_classes] = float('-inf')
        loss_ce = F.cross_entropy(logits, targets.long())
        return loss_ce + prompt_loss.sum(), logits

    def _mask_old_classes(self):
        # without a memory, the current task's data is classified among the current task's classes only
        return self._memory_size == 0

    def _init_train(self, train_loader, test_loader, optimizer, scheduler, logger=None):
        prog_bar = tqdm(range(self.epochs))
        for _, epoch in enumerate(prog_bar):
            self._network.train()

            losses = 0.0
            correct, total = 0, 0
            for iteration, (_, inputs, targets) in enumerate(train_loader, start=len(train_loader) * epoch):
                scheduler(iteration)
                inputs, targets = inputs.to(self._device), targets.to(self._device)

                loss, logits = self._batch_loss(inputs, targets)

                if logger:
                    total_iterations = len(train_loader) * self.epochs
                    logger.add_scalar("loss/train", loss, iteration + self._cur_task * total_iterations)
                    logger.add_scalar('Lr', optimizer.param_groups[0]['lr'], iteration + self._cur_task * total_iterations)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses += loss.item()

                _, preds = torch.max(logits, dim=1)
                correct += preds.eq(targets.expand_as(preds)).cpu().sum()
                total += len(targets)

            train_acc = np.around(tensor2numpy(correct) * 100 / total, decimals=2)
            info = "Task {}, Epoch {}/{} => Loss {:.3f}, Train_accy {:.2f}".format(
                self._cur_task,
                epoch + 1,
                self.epochs,
                losses / len(train_loader),
                train_acc,
            )
            logging.info(info)

    def _eval_cnn(self, loader):
        self._network.eval()
        y_pred, y_true, logits = [], [], []
        for _, (_, inputs, targets) in enumerate(loader):
            inputs = inputs.to(self._device)
            with torch.no_grad():
                outputs = self._network(inputs, task_id=self._cur_task)[:, :self._total_classes]
            predicts = torch.topk(outputs, k=self.topk, dim=1, largest=True, sorted=True)[1]
            y_pred.append(predicts.cpu().numpy())
            y_true.append(targets.cpu().numpy())
            logits.append(outputs.float().cpu().numpy())
        y_true = np.concatenate(y_true)
        self._log_task_errors(np.concatenate(logits), y_true)
        return np.concatenate(y_pred), y_true

    def _log_task_errors(self, logits, y_true):
        # accuracy among each task's own classes (comparable to the training accuracy when old classes are masked)
        # and the share of each task's test samples predicted into an older or a newer task
        starts = np.arange(self.args['init_cls'], self._total_classes, self.args['increment'])
        bounds = np.concatenate([[0], starts, [self._total_classes]])
        t_true = np.searchsorted(starts, y_true, side='right')
        t_pred = np.searchsorted(starts, logits.argmax(1), side='right')
        aware, older, newer = [], [], []
        for t in range(len(bounds) - 1):
            m = t_true == t
            within = bounds[t] + logits[m, bounds[t]:bounds[t + 1]].argmax(1)
            aware.append(round(100 * float((within == y_true[m]).mean()), 2))
            older.append(round(100 * float((t_pred[m] < t).mean()), 2))
            newer.append(round(100 * float((t_pred[m] > t).mean()), 2))
        logging.info('Accuracy within each task: {}'.format(aware))
        logging.info('Predicted into an older task (%): {}'.format(older))
        logging.info('Predicted into a newer task (%): {}'.format(newer))
        return aware, older, newer

    def _extract_vectors(self, loader):
        self._network.eval()
        vectors, targets = [], []
        with torch.no_grad():
            for _, _inputs, _targets in loader:
                _vectors = self._net()(_inputs.to(self._device), pen=True)
                vectors.append(tensor2numpy(_vectors))
                targets.append(_targets.numpy())
        return np.concatenate(vectors), np.concatenate(targets)
