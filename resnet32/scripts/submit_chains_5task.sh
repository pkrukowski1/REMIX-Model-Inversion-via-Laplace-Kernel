#!/bin/bash
# Sum of K = 4 Laplace chains in REMIX's likelihood term (ResNet-32, CIFAR-100 and TinyImageNet, 5 tasks). Per
# dataset, submits the tuning stage (every alpha_frob of ALPHA_GRID on the first seed) and the final stage (the best
# alpha_frob on the remaining seeds), which starts once that dataset's tuning array has ended. Other variants:
# VARIANTS="pmi lcm chains1 chains2 ..." (pmi and lcm run every seed). Run from the resnet32 directory:
#
#   bash scripts/submit_chains_5task.sh                    # both datasets, both stages: 2 x (6 + 2) = 16 runs
#   LIST_ONLY=1 bash scripts/submit_chains_5task.sh        # print the runs, submit nothing
#   STAGES=final bash scripts/submit_chains_5task.sh       # only the final stage (e.g. after failed runs)
#   ALPHA_GRID="0.05 0.1 0.25" bash scripts/submit_chains_5task.sh     # smaller grid: 2 x (3 + 2) runs
#   CHAIN_ORDER=shared bash scripts/submit_chains_5task.sh               # one shared ordering instead
#
# Extra arguments go to sbatch. Finished runs (accs.pkl present) are skipped, so the same command can be resubmitted.
# Each run gets the smallest A100 (MIG slice or whole card) with at least GPU_GB GB (default 24); GRES=gpu:<type>:1
# overrides. Summarise with:
#   python tools/collect_cov_ablation.py --root "$BASE_PATH" --out chains_5task_summary --seeds "1 2 3"

set -eo pipefail

export DATASETS="${DATASETS:-cifar100 tiny}"
export VARIANTS="${VARIANTS:-chains4}"
export SEEDS="${SEEDS:-1 2 3}"
export ALPHA_GRID="${ALPHA_GRID:-0.01 0.05 0.1 0.25 0.5 1.0}"
export CHAIN_ORDER="${CHAIN_ORDER:-own}"
export SELECT_METRIC="${SELECT_METRIC:-final}"
export BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/chains_5task}"
export CODE_DIR="${CODE_DIR:-$(pwd)}"
STAGES="${STAGES:-tune final}"
MAX_PARALLEL="${MAX_PARALLEL:-14}"
GPU_GB="${GPU_GB:-24}"

[[ -f "$CODE_DIR/main_cov_ablation.py" ]] || { echo "Run this from the resnet32 directory (or set CODE_DIR)"; exit 1; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="$SCRIPT_DIR/chains_5task.sh"
source "$SCRIPT_DIR/gpu.sh"

echo "Datasets: $DATASETS   seeds: $SEEDS (tuning on ${SEEDS%% *})   orderings: $CHAIN_ORDER   alpha_frob grid: {$ALPHA_GRID}"
echo "Results:  $BASE_PATH/<dataset>_5task/<variant>/seed_<seed>/accs.pkl"
if [[ "${LIST_ONLY:-0}" != "1" ]]; then
    GPU=$(gpu_options "$GPU_GB") || exit 1
    read -r -a GPU_OPTS <<< "$GPU"
    echo "GPU per run: $GPU (at least $GPU_GB GB)"
    mkdir -p "$BASE_PATH/logs"
fi

for ds in $DATASETS; do
    DEP=()
    for stage in $STAGES; do
        n=$(DATASETS="$ds" STAGE="$stage" COUNT_ONLY=1 bash "$JOB_SCRIPT")
        (( n > 0 )) || continue
        if [[ "$stage" == final && " $STAGES " != *" tune "* ]]; then
            echo "$ds: alpha_frob selected on seed ${SEEDS%% *}:"
            if ! DATASETS="$ds" STAGE=final SELECT_ONLY=1 bash "$JOB_SCRIPT"; then
                echo "  tuning runs of $ds are missing (listed above); not submitting its final stage"
                continue
            fi
        fi
        echo "$ds, stage $stage: $n runs"
        DATASETS="$ds" STAGE="$stage" LIST_ONLY=1 bash "$JOB_SCRIPT"
        [[ "${LIST_ONLY:-0}" == "1" ]] && continue
        id=$(sbatch --parsable --export=ALL,DATASETS="$ds",STAGE="$stage" \
                    --job-name="chains_${ds}_${stage}" \
                    --array=0-$(( n - 1 ))%"$MAX_PARALLEL" \
                    --output="$BASE_PATH/logs/%x_%A_%a.out" \
                    "${DEP[@]}" "${GPU_OPTS[@]}" "$@" "$JOB_SCRIPT")
        echo "  submitted array job ${id%%;*}${DEP:+ (${DEP[*]})}"
        DEP=(--dependency=afterany:"${id%%;*}")
    done
done
