# -*-coding:utf8-*-
"""Run by run, task by task: CLIP runs (finished or still running) against a reference method of the same setting,
seed by seed. For every run, the accuracy on all classes seen so far after each task: results.json's top1_curve when
the run has finished, otherwise the last 'CNN top1 curve' line of its SLURM log (found through run_info.txt's job).
The differences are with the reference on the same seed and task, and only where both runs saw the same class order
(results.json's class_order, or the order the log prints at the start): --ref_setting takes the reference from another
setting, e.g. the MoE-Adapter runs whose class order follows the seed (cifar), where only seed 1993 has the order of
the order-1993 runs.

  python3 tools/compare_runs.py codaprompt_official cifar_order1993 pmi_prefix_sep pmi_init_lcm_prefix_sep_noise
  python3 tools/compare_runs.py moe_adapter/rebuttal cub_order1993 pmi pmi_init_lcm_noise pmi_init_lcm_noise_real
  python3 tools/compare_runs.py moe_adapter/rebuttal cub_order1993 pmi pmi_init_lcm_noise pmi_init_lcm_pca_noise
  python3 tools/compare_runs.py moe_adapter/rebuttal cifar_order1993 pmi pmi_init_lcm_noise --ref_setting cifar
The ResNet-32 runs too (root cov_ablation, next to CLIP/): accs.pkl when finished, otherwise the log's 'accuracies after
training is' lines (one per task; their mean, the tasks being of equal size):
  python3 tools/compare_runs.py cov_ablation cifar100_10task pmi pmi-init-lcm-noise pmi-init-lcm-k4-noiseall
The seeds are those with a folder under the setting (--seeds to choose).
"""
import argparse
import ast
import glob
import json
import os
import pickle
import re

BASE = '/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/CLIP'


def curve(run_dir, logs):
    """(accuracies after each task so far, class order or None, status: done, running, no log or missing)."""
    res = os.path.join(run_dir, 'results.json')
    if os.path.exists(res):
        with open(res) as fr:
            r = json.load(fr)
        return [float(a) for a in r['top1_curve']], r.get('class_order'), 'done'
    if os.path.exists(os.path.join(run_dir, 'accs.pkl')):   # ResNet-32: the accuracy of every seen task after each task
        with open(os.path.join(run_dir, 'accs.pkl'), 'rb') as fr:
            return [sum(a) / len(a) for a in pickle.load(fr)], None, 'done'
    info = os.path.join(run_dir, 'run_info.txt')
    if not os.path.exists(info):
        return [], None, 'missing'
    with open(info) as fr:
        job = re.search(r'job: (\S+)', fr.read())
    files = glob.glob(os.path.join(logs, '*_{}.out'.format(job.group(1)))) if job else []
    if not files:
        return [], None, 'no log'
    last, order, resnet = None, None, []
    with open(files[0], errors='replace') as fr:
        for line in fr:
            if 'CNN top1 curve:' in line:
                last = line
            elif 'accuracies after training is:' in line:   # ResNet-32, one line per task
                accs = ast.literal_eval(re.sub(r'np\.\w+\(([^()]*)\)', r'\1', line.split('is:', 1)[1].strip()))
                resnet.append(sum(accs) / len(accs))
            elif order is None and re.match(r'^INFO:root:\[\d+(, \d+)+\]\s*$', line):
                order = ast.literal_eval(line.split('INFO:root:', 1)[1].strip())
    if resnet:
        return resnet, None, 'running'
    if last is None:
        return [], order, 'running'
    text = re.sub(r'np\.\w+\(([^()]*)\)', r'\1', last.split('CNN top1 curve:', 1)[1].strip())
    return [float(a) for a in ast.literal_eval(text)], order, 'running'


def row(values):
    return ' '.join('{:6.2f}'.format(v) for v in values)


def main():
    parser = argparse.ArgumentParser(description='Run-by-run comparison with a reference method.')
    parser.add_argument('root', help='results folder below CLIP/, e.g. codaprompt_official or moe_adapter/rebuttal; '
                                     'cov_ablation for the ResNet-32 runs')
    parser.add_argument('setting', help='e.g. cifar_order1993')
    parser.add_argument('reference', help='e.g. pmi_prefix_sep')
    parser.add_argument('methods', nargs='+')
    parser.add_argument('--ref_setting', default=None, help='setting of the reference (default: the same)')
    parser.add_argument('--seeds', default=None, help='default: the seeds with a folder under the setting')
    parser.add_argument('--base', default=BASE)
    args = parser.parse_args()
    root = os.path.join(args.base, args.root)
    if not os.path.isdir(root) and os.path.isdir(os.path.join(os.path.dirname(args.base), args.root)):
        root = os.path.join(os.path.dirname(args.base), args.root)   # cov_ablation, next to CLIP/
    logs, setting = os.path.join(root, 'logs'), os.path.join(root, args.setting)
    ref_setting = os.path.join(root, args.ref_setting or args.setting)
    if args.seeds is None:
        found = {os.path.basename(d)[5:] for m in args.methods for d in glob.glob(os.path.join(setting, m, 'seed_*'))}
        found |= {os.path.basename(d)[5:] for d in glob.glob(os.path.join(ref_setting, args.reference, 'seed_*'))}
        args.seeds = ' '.join(sorted(found, key=lambda s: int(s) if s.isdigit() else s))
    width = max(len(m) for m in [args.reference] + args.methods)
    deltas = {m: [] for m in args.methods}
    last = {m: [] for m in args.methods}
    print('{} / {}: accuracy (%) on all seen classes after each task; delta = method - {}{}'.format(
        args.root, args.setting, args.reference, ' of ' + args.ref_setting if args.ref_setting else ''))
    for seed in args.seeds.split():
        ref, ref_order, status = curve(os.path.join(ref_setting, args.reference, 'seed_' + seed), logs)
        print('\nseed {}'.format(seed))
        print('  {:{w}s} {:8s} {}'.format(args.reference, status, row(ref), w=width))
        for m in args.methods:
            cur, order, st = curve(os.path.join(setting, m, 'seed_' + seed), logs)
            n = min(len(cur), len(ref))
            d = [cur[i] - ref[i] for i in range(n)]
            print('  {:{w}s} {:8s} {}'.format(m, st, row(cur), w=width))
            if n and ref_order is not None and order is not None and list(order) != list(ref_order):
                print('  {:{w}s} {:8s} another class order than the reference: not compared'.format('  delta', '', w=width))
            elif n:
                print('  {:{w}s} {:8s} {}   mean {:+.2f} over {} task(s)'.format(
                    '  delta', '', ' '.join('{:+6.2f}'.format(x) for x in d), sum(d) / n, n, w=width))
                deltas[m] += d
                last[m].append(d[-1])
    print('\nover all seeds and the tasks both runs have reached:')
    for m in args.methods:
        if deltas[m]:
            print('  {:{w}s} mean delta {:+.2f} ({} seed-task pairs); at the last common task: mean {:+.2f}, {}/{} '
                  'seeds above'.format(m, sum(deltas[m]) / len(deltas[m]), len(deltas[m]),
                                       sum(last[m]) / len(last[m]), sum(x > 0 for x in last[m]), len(last[m]), w=width))
        else:
            print('  {:{w}s} nothing to compare yet'.format(m, w=width))


if __name__ == '__main__':
    main()
