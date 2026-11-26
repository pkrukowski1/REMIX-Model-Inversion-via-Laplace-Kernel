import yaml
import argparse
from trainer import train


# The YAML config is applied *after* argparse (args.update(param)), so it silently overwrites
# command-line values. These keys are re-applied from the command line when given explicitly,
# which is what the SLURM sweeps rely on (e.g. `--seed 1994` used to be ignored: every run used
# the YAML's `seed: [1993]`). --init_cls / --increment select another task split.
CLI_OVERRIDES = ('alpha_frob', 'seed', 'prefix', 'init_cls', 'increment', 'prompt_mode', 'mask_old', 'coda_recipe',
                 'coda_backbone')


def main():
    args = setup_parser().parse_args()

    cli_args = vars(args).copy()

    with open(args.config, 'r') as stream:
        try:
            param = yaml.safe_load(stream)
        except yaml.YAMLError:
            exit(0)

    args = vars(args)
    args.update(param)

    for key in CLI_OVERRIDES:
        if cli_args.get(key) is not None:
            args[key] = cli_args[key]
    for key in ('init_cls', 'increment'):  # previous argparse defaults, for configs without these keys
        if args.get(key) is None:
            args[key] = 10
    args['coda_recipe'] = args.get('coda_recipe') or 'legacy'
    args['coda_backbone'] = args.get('coda_backbone') or 'clip'

    # trainer.train() iterates over a list of seeds; keep a single CLI seed as a one-element list.
    if not isinstance(args.get('seed'), list):
        args['seed'] = [args['seed']]
    if args.get('prefix') is None:
        args['prefix'] = ''

    apply_upper_bound(args, cli_args.get('upper_bound'))
    if args.get('first_layer') == 'full':
        # the replayed patch-embedding map inverted at full resolution (the 14 x 14 map of a 224 px image) for all of the
        # first layer's iterations, without PMI's growth from the 2 x 2 map of a 32 px image (layer_size_change: its last
        # value); with --init_cov the map also starts from its fitted Gaussian (inversion/dream_init.py)
        if int(args.get('start_block') or 0) != 1 or args['upper_bound'] != 'none':
            raise SystemExit('--first_layer full needs start_block: 1 (the inversion that replays the patch-embedding map) '
                             'and no upper bound')
        args['img_size'] = '3,224,224'
        if args.get('layer_size_change'):
            args['layer_size_change'] = str(args['layer_size_change']).split(',')[-1]
    if args['init_kl'] == 'real' and args['init_cov'] == 'none':
        raise SystemExit('--init_kl real needs --init_cov diag or lcm (the fitted statistics)')
    if args['init_map'] and (args['init_cov'] == 'none' or int(args.get('start_block') or 0) != 1):
        raise SystemExit('--init_map needs --init_cov diag or lcm and start_block: 1 (the replayed patch-embedding map)')
    if args['inv_space'] == 'noise' and args['init_cov'] == 'none':
        raise SystemExit('--inv_space noise needs --init_cov diag or lcm (the Gaussian whose noise is optimised)')
    if args['noise_anchor'] < 0 or (args['noise_anchor'] > 0 and args['inv_space'] != 'noise'):
        raise SystemExit('--noise_anchor: a non-negative weight, with --inv_space noise')
    if args['order_seed'] is not None and not args.get('shuffle'):
        raise SystemExit('--order_seed needs shuffle: true in the config')
    if args['init_cov'] != 'none':
        if args['upper_bound'] != 'none':
            raise SystemExit('--init_cov changes the inversion; the upper bounds do not invert')
        from inversion import dream_init
        dream_init.install(args)

    train(args)


def apply_upper_bound(args, mode):
    """Upper bounds for the MoE-Adapter experiments.

    joint       -- train once on all classes (a single task): no forgetting, no replay needed.
    real_replay -- identical pipeline and memory budget (`memory_per_class` per class), but the replay
                   buffer holds *real* training samples (in the same representation as the inverted
                   ones, i.e. the input of block `start_block`) instead of model-inversion samples.
                   The samples of a class are drawn once and kept.
    real_replay_fresh -- as real_replay, but the samples of every seen class are redrawn after each
                   task, like PMI's inverted buffer, which is regenerated after each task.
    """
    args.setdefault('replay_mode', 'inversion')
    args.setdefault('replay_refresh', 0)
    args['upper_bound'] = mode if mode is not None else 'none'
    if args['upper_bound'] == 'none':
        return
    args['alpha_frob'] = 0.0  # the LCM term plays no role in either bound
    if mode == 'joint':
        args['init_cls'] = args['n_classes']
        args['increment'] = args['n_classes']
    elif mode in ('real_replay', 'real_replay_fresh'):
        args['replay_mode'] = 'real'
        args['replay_refresh'] = int(mode == 'real_replay_fresh')
    else:
        raise ValueError('Unknown upper bound: {}'.format(mode))


def setup_parser():
    parser = argparse.ArgumentParser(description='Reproduce of multiple pre-trained incremental learning algorthms.')
    parser.add_argument('--config', type=str, default='',
                        help='Yaml file of settings.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Overrides the seed list in the YAML (also sets the class order when shuffle=true).')
    parser.add_argument('--prompt_mode', type=str, default=None, choices=['token', 'prefix'],
                        help='CODA-Prompt: prompts as key/value prefixes (prefix, the official code) or as tokens (token, '
                             'the default of the configs).')
    parser.add_argument('--mask_old', type=int, default=None, choices=[0, 1, 2],
                        help='CODA-Prompt with replay: 1 masks the old classes in the loss on the current data, as '
                             'CODA-Prompt does without replay; 2 also masks the new classes in the loss on the replayed '
                             'dreams (separated softmax); default 0: all seen classes once a replay buffer exists.')
    parser.add_argument('--coda_recipe', type=str, default=None, choices=['legacy', 'official'],
                        help='CODA-Prompt: official = as the official code (GT-RIPL/CODA-Prompt): its transforms, '
                             'per-epoch cosine schedule, drop_last, epochs (official_epochs) and prefix prompts; '
                             'legacy (default) = the CLIP transforms and schedule of the earlier runs.')
    parser.add_argument('--coda_backbone', type=str, default=None, choices=['clip', 'in21k'],
                        help='CODA-Prompt and VPT: in21k = the official backbone of the method in place of CLIP\'s vision '
                             'transformer (CODA-Prompt: timm vit_base_patch16_224.augreg_in21k_ft_in1k, from '
                             'weights/<name>.pth or downloaded; VPT: weights/imagenet21k_ViT-B_16.npz); needs '
                             '--coda_recipe official. Default clip.')
    parser.add_argument('--order_seed', type=int, default=None,
                        help='Seed of the class order (shuffle: true) instead of --seed: the same tasks for every seed.')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--init_lr', type=float, default=0.001)
    parser.add_argument('--tuned_epoch', type=int, default=5)
    parser.add_argument('--memory_per_class', type=int, default=20)
    parser.add_argument('--init_cls', type=int, default=None,
                        help='Overrides the YAML (classes in the first task).')
    parser.add_argument('--increment', type=int, default=None,
                        help='Overrides the YAML (classes per later task).')
    parser.add_argument('--pretrained_weight', type=str, default='laion400m_e32')
    parser.add_argument('--pool_size', type=int, default=100)
    parser.add_argument('--prompt_depth_text', type=int, default=12)
    parser.add_argument('--prompt_depth_vision', type=int, default=12)
    parser.add_argument('--n_ctx_vision', type=int, default=4)
    parser.add_argument('--n_ctx_text', type=int, default=4)
    parser.add_argument('--alpha_div', type=float, default=1)
    parser.add_argument('--gadi', action='store_true', default=False,
                        help='config on gadi machine')
    parser.add_argument('--local_path', type=str)
    parser.add_argument('--alpha_frob', type=float)
    parser.add_argument('--prefix', type=str, default=None,
                        help='Tag added to the log file name (keeps logs of different methods apart).')
    parser.add_argument('--upper_bound', type=str, default=None, choices=['none', 'joint', 'real_replay', 'real_replay_fresh'],
                        help='Run an upper bound instead of the inversion-based method.')
    parser.add_argument('--save_pseudo_samples', action='store_true', default=False, help="Save generated images to disk")
    parser.add_argument('--init_cov', type=str, default='none', choices=['none', 'diag', 'lcm'],
                        help='Start the inversion of the transformer blocks from a Gaussian fitted to the real block '
                             'inputs: per coordinate (diag) or with the LCM correlation (lcm); inversion/dream_init.py.')
    parser.add_argument('--first_layer', type=str, default=None, choices=['grow', 'full'],
                        help='The first layer of the inversion, the replayed patch-embedding map: grow (PMI, default) '
                             'starts it at 2 x 2 and grows it to 14 x 14 during its iterations; full inverts it at 14 x 14 '
                             'for all of them (for PMI too, the control), and with --init_cov starts it from its fitted '
                             'Gaussian as well.')
    parser.add_argument('--init_map', action='store_true', default=False,
                        help='--init_cov: start the replayed patch-embedding map from its fitted Gaussian too, with '
                             'PMI\'s schedule unchanged (at 2 x 2, the real maps reduced by the least-squares inverse of '
                             'PMI\'s enlargement); --first_layer full always does.')
    parser.add_argument('--inv_space', type=str, default='input', choices=['input', 'noise'],
                        help='--init_cov: invert the blocks with a fitted start in the input itself (input, PMI) or in '
                             'the noise that drives their Gaussian (noise: x = mu + L eps, descent on eps, so that an '
                             'exact fit of a linear block is a sample of the inputs given the target, Matheron\'s rule; '
                             'inversion/dream_init.py).')
    parser.add_argument('--noise_anchor', type=float, default=0.0,
                        help='--inv_space noise: weight of a pull back to the start, lambda ||eps - eps_0||^2 / 2 '
                             '(the posterior mean over starts for a target with noise of variance lambda, with a '
                             'smaller spread: exact perturb-and-MAP would also add noise to the target); 0: none.')
    parser.add_argument('--init_kl', type=str, default='pmi', choices=['pmi', 'real'],
                        help='--init_cov: PMI\'s KL input loss of the blocks with a fitted start (pmi), or every channel '
                             'compared with the fitted Gaussian\'s moments (real, as in the ResNet-32 runs).')
    parser.add_argument('--flat_images', type=int, default=2000,
                        help='--init_cov: images of each task the block-input Gaussians are fitted on')
    parser.add_argument('--flat_steps', type=int, default=500, help='--init_cov lcm: Adam steps per block and task')
    parser.add_argument('--flat_batch', type=int, default=128,
                        help='--init_cov lcm: rows per minibatch (and as many draws of the old model)')
    parser.add_argument('--flat_lr', type=float, default=0.02, help='--init_cov lcm: Adam learning rate')

    return parser


if __name__ == '__main__':
    main()
