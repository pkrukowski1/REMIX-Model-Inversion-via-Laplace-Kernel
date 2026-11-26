#!/bin/bash
# Held-out likelihood with the chain models (tools/heldout_likelihood.py) on the 5-task CIFAR-100 backbones:
# final models (backbone_4.pkl) of scripts/train_backbones_5task.sh, seeds 1-3, 4 parts each = 12 tasks.
# From the resnet32 directory, once those runs have finished:
#   bash scripts/submit_heldout_5task.sh
# Other backbones: CKPT_PATTERN=/path/seed_{seed}/backbone_4.pkl bash scripts/submit_heldout_5task.sh
# Summarise with: python tools/collect_heldout_likelihood.py --root <BASE_PATH>/heldout_likelihood_5task

set -eo pipefail

BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation}"
[[ -n "${CKPT_PATTERN:-}" ]] || CKPT_PATTERN="$BASE_PATH/cifar100_5task/pmi/seed_{seed}/backbone_4.pkl"
export CKPT_PATTERN
export OUT_DIR="${OUT_DIR:-$BASE_PATH/heldout_likelihood_5task}"
export GPU_GB="${GPU_GB:-40}"   # flattened stage 1 with four chains: dense float64 fits of D = 16,384

exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/submit_heldout_likelihood.sh" "$@"
