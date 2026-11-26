#!/bin/bash
# Diagonal NLL with the alpha_stat grid of REMIX: picks the alpha_stat with the best final accuracy on seed 1
# (the five sweep runs plus the alpha_stat = 0.5 run of the main ablation) and submits it on seeds 2 and 3.
# Run from the resnet32 directory once those seed-1 runs have finished:
#   bash scripts/submit_diag_alpha_final.sh

set -eo pipefail

read -r -a ALPHAS <<< "${ALPHAS:-0.01 0.05 0.1 0.25 0.5 1.0}"
BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation}"
[[ -f tools/select_cov_config.py ]] || { echo "Run this from the resnet32 directory"; exit 1; }

if [[ -n "$(command -v conda)" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate laplace_kernel_in_cl
fi

TAGS=()
for a in "${ALPHAS[@]}"; do TAGS+=("diag_a$a"); done
IDX=$(python3 tools/select_cov_config.py --root "$BASE_PATH/cifar100_10task" --seed 1 --metric final --tags "${TAGS[@]}") \
    || { echo "Submit again when those runs have finished."; exit 1; }
BEST="${ALPHAS[$IDX]}"
echo "Best alpha_stat for the diagonal NLL on seed 1: $BEST"
if [[ "$BEST" == "0.5" ]]; then
    echo "alpha_stat = 0.5 already runs on seeds 2 and 3 in the main ablation; nothing to submit."
    exit 0
fi

ALPHA="$BEST" VARIANTS=diag SEEDS="2 3" BASE_PATH="$BASE_PATH" bash scripts/submit_cov_ablation.sh "$@"
