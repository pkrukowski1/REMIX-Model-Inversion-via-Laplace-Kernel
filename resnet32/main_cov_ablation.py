# -*-coding:utf8-*-
import argparse
import os
import runpy
import sys

from inversion.cov_models import CHAIN_ORDERS, COV_TYPES


def parse_cov_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--cov_type', type=str, default='lcm', choices=COV_TYPES + ('flat_lcm',),
                        help="flat_lcm: one LCM over every BatchNorm layer's whole flattened input map "
                             "(continual_runner/flat_prior.py) instead of one over its channels")
    parser.add_argument('--cov_rank', type=int, default=2,
                        help='lowrank: rank k (C(k+1) parameters; k=2 matches the LCM\'s 3C)')
    parser.add_argument('--cov_block', type=int, default=8,
                        help='blockdiag: block size b (C(b-1)/2 parameters; b=8 -> 3.5C)')
    parser.add_argument('--cov_edges_per_dim', type=float, default=2.0,
                        help='sparse: target number of precision edges / C (e=2 -> ~3C parameters)')
    parser.add_argument('--cov_shrinkage', type=str, default='oas',
                        help="shrinkage: 'oas' or a fixed intensity in [0, 1]")
    parser.add_argument('--cov_chains', type=int, default=2,
                        help='chains: number of Laplace chains K (K=1 is the LCM)')
    parser.add_argument('--cov_chain_order', type=str, default='own', choices=CHAIN_ORDERS,
                        help="chains: an ordering per chain ('own', (2K+1)C parameters) or one ordering with a "
                             "decay scale per chain ('shared', (K+2)C+K-1 parameters)")
    parser.add_argument('--stat_loss', type=str, default='nll', choices=['nll', 'kl'],
                        help="term weighted by alpha_frob: REMIX's NLL of the batch statistics ('nll'), or the KL "
                             "divergence of the batch Gaussian from REMIX's Gaussian ('kl', full-covariance form of "
                             "PMI's per-channel KL)")
    parser.add_argument('--class_cond', type=int, default=0,
                        help='1: per-class Gaussians instead of one merged correlation per layer '
                             '(continual_runner/class_cond.py; cov_type lcm or diag)')
    parser.add_argument('--cc_momentum', type=float, default=0.0,
                        help='class-conditional statistics: weight of the re-estimate from replayed samples of the '
                             'old classes under the current model, after every task (0 = frozen)')
    parser.add_argument('--isda_cov', type=str, default='off', choices=['off', 'none', 'diag', 'lcm', 'full'],
                        help="Stage 2 (continual_runner/isda.py): closed-form expected cross-entropy of old-class "
                             "Gaussians N(z, lambda Sigma_c) around every dreamed feature, with Sigma_c diagonal, LCM or "
                             "full ('none': the same term with Sigma_c = 0, the control; 'off': not used)")
    parser.add_argument('--isda_lambda', type=float, default=0.5,
                        help='lambda (1: an upper bound of the expected cross-entropy of N(z, Sigma_c))')
    parser.add_argument('--isda_weight', type=float, default=1.0,
                        help="weight of the propagated cross-entropy relative to each stage's cross-entropy weight")
    parser.add_argument('--target_cov', type=str, default='diag', choices=['diag', 'lcm', 'full'],
                        help="dream targets at the penultimate layer drawn with the class's correlation "
                             "(continual_runner/dream_targets.py): 'diag' = PMI (independent per dimension), 'lcm' = "
                             "an LCM fitted to the class's correlation, 'full' = the correlation itself")
    parser.add_argument('--flat_images', type=int, default=5000,
                        help="flat_lcm and --init_cov: images of each task the models are fitted on (CIFAR-100: all 5000)")
    parser.add_argument('--flat_steps', type=int, default=500,
                        help='flat_lcm and --init_cov lcm: Adam steps per layer and task')
    parser.add_argument('--flat_batch', type=int, default=128,
                        help='flat_lcm and --init_cov lcm: maps per minibatch (and as many samples of the old model)')
    parser.add_argument('--flat_lr', type=float, default=0.02, help='flat_lcm and --init_cov lcm: Adam learning rate')
    parser.add_argument('--init_cov', type=str, default='none', choices=['none', 'chan', 'diag', 'lcm'],
                        help="layer-wise inversion started from draws of a Gaussian fitted to the real block inputs "
                             "(continual_runner/dream_init.py): per channel ('chan'), per coordinate ('diag') or with a "
                             "flattened LCM correlation ('lcm'); 'none': PMI's initialisation")
    parser.add_argument('--init_kl', type=str, default='pmi', choices=['pmi', 'real'],
                        help="KL input loss of the blocks: PMI's ('pmi'), or channel by channel against the fitted "
                             "statistics of the real inputs ('real', needs --init_cov)")
    parser.add_argument('--inv_space', type=str, default='input', choices=['input', 'noise'],
                        help="--init_cov diag or lcm: invert the inputs with a fitted start in the input itself ('input', "
                             "PMI) or in the noise that drives their Gaussian ('noise': descent on eps of x = mu + L eps, "
                             "Matheron's rule for a linear block; continual_runner/dream_init.py)")
    parser.add_argument('--log_dreams', type=int, default=0,
                        help='1: log the diversity of the dreams after every generation (dream_stats.jsonl)')
    cov_args, rest = parser.parse_known_args(argv)
    if cov_args.cov_shrinkage != 'oas':
        cov_args.cov_shrinkage = float(cov_args.cov_shrinkage)
    return cov_args, rest


if __name__ == '__main__':
    cov_args, rest = parse_cov_args(sys.argv[1:])
    if cov_args.init_cov != 'none' and (cov_args.cov_type == 'flat_lcm' or cov_args.class_cond):
        raise SystemExit('--init_cov runs with the per-channel covariance models only: no --cov_type flat_lcm or '
                         '--class_cond')
    if cov_args.init_kl == 'real' and cov_args.init_cov == 'none':
        raise SystemExit('--init_kl real needs --init_cov chan, diag or lcm (the fitted statistics)')
    if cov_args.inv_space == 'noise' and cov_args.init_cov not in ('diag', 'lcm'):
        raise SystemExit('--inv_space noise needs --init_cov diag or lcm (the Gaussian whose noise is optimised)')
    if cov_args.cov_type == 'flat_lcm':
        if (cov_args.class_cond or cov_args.stat_loss != 'nll' or cov_args.log_dreams or cov_args.target_cov != 'diag'
                or cov_args.isda_cov != 'off'):
            raise SystemExit('--cov_type flat_lcm runs on its own: no --class_cond, --stat_loss kl, --log_dreams, '
                             '--target_cov or --isda_cov')
        from continual_runner import flat_prior
        flat_prior.install(cov_args)
    elif cov_args.class_cond:
        from continual_runner import class_cond
        class_cond.install(cov_args)
    else:
        from continual_runner import cov_ablation
        cov_ablation.install(cov_args)
    if cov_args.target_cov != 'diag' or cov_args.log_dreams:
        from continual_runner import dream_targets
        dream_targets.install(cov_args)
    if cov_args.isda_cov != 'off':
        from continual_runner import isda
        isda.install(cov_args)
    if cov_args.init_cov != 'none':
        from continual_runner import dream_init
        dream_init.install(cov_args)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'main_task_contrastive_cl.py')
    sys.argv = [script] + rest
    runpy.run_path(script, run_name='__main__')
