#!/bin/bash
# PMI with the LCM start of the dreams (scripts/lcm_init.sh) on the remaining Table 1 settings: CIFAR-100 with 5 and
# 20 tasks, Tiny-ImageNet with 5, 10 and 20 tasks (CIFAR-100 with 10 tasks is pmi-init-lcm of the covariance ablation).
# Run from the resnet32 directory:
#
#   bash scripts/submit_lcm_init.sh                          # 5 settings x 5 seeds = 25 runs
#   SETTINGS="tiny:20" SEEDS="1 2" bash scripts/submit_lcm_init.sh
#   LIST_ONLY=1 bash scripts/submit_lcm_init.sh              # print the runs, submit nothing
#   MEM=48G bash scripts/submit_lcm_init.sh                  # more memory per run; extra arguments go to sbatch
#   SPACE=noise SETTINGS="cifar100:5 cifar100:10 cifar100:20 tiny:5 tiny:10 tiny:20" bash scripts/submit_lcm_init.sh
#                                                            # inversion in the LCM's noise, all six settings: 30 runs
#
# Finished runs (accs.pkl present) are skipped, so the same command can be resubmitted after failures. Each run gets
# the smallest A100 (MIG slice or whole card) with at least GPU_GB GB (default 24); GRES=gpu:<type>:1 overrides.
# All runs are submitted at once; MAX_PARALLEL=<n> limits how many run at the same time.

set -eo pipefail

export SETTINGS="${SETTINGS:-cifar100:5 cifar100:20 tiny:5 tiny:10 tiny:20}"
export SEEDS="${SEEDS:-1 2 3 4 5}"
export VARIANT="${VARIANT:-pmi_init_lcm}"
export SPACE="${SPACE:-input}"   # noise (pmi_init_*): inversion in the noise of the fitted Gaussian (tag suffix -noise)
export EXTRA_ARGS="${EXTRA_ARGS:-}"
export BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation}"
export CODE_DIR="${CODE_DIR:-$(pwd)}"
MAX_PARALLEL="${MAX_PARALLEL:-}"   # empty: no limit on runs at once
GPU_GB="${GPU_GB:-24}"
MEM="${MEM:-32G}"

[[ -f "$CODE_DIR/main_cov_ablation.py" ]] || { echo "Run this from the resnet32 directory (or set CODE_DIR)"; exit 1; }
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_SCRIPT="$SCRIPT_DIR/lcm_init.sh"
source "$SCRIPT_DIR/gpu.sh"

N_RUNS=$(COUNT_ONLY=1 bash "$JOB_SCRIPT")
(( N_RUNS > 0 )) || { echo "Nothing to submit"; exit 1; }
echo "$VARIANT, inversion in the $SPACE: $N_RUNS runs (${MAX_PARALLEL:+max $MAX_PARALLEL at once}${MAX_PARALLEL:-all at once}), settings {$SETTINGS}, seeds {$SEEDS}"
echo "  results: $BASE_PATH/<dataset>_<tasks>task/<variant>/seed_<seed>/accs.pkl"
LIST_ONLY=1 bash "$JOB_SCRIPT"
if [[ "${LIST_ONLY:-0}" == "1" ]]; then
    exit 0
fi
GPU=$(gpu_options "$GPU_GB") || exit 1
read -r -a GPU_OPTS <<< "$GPU"
echo "GPU per run: $GPU (at least $GPU_GB GB), memory $MEM"

mkdir -p "$BASE_PATH/logs"
NAME=lcm_init
[[ "$SPACE" == noise ]] && NAME+="_noise"
JOB=$(sbatch --parsable --export=ALL \
       --job-name="$NAME" \
       --array=0-$(( N_RUNS - 1 ))${MAX_PARALLEL:+%$MAX_PARALLEL} \
       --mem="$MEM" \
       --output="$BASE_PATH/logs/%x_%A_%a.out" \
       "${GPU_OPTS[@]}" \
       "$@" \
       "$JOB_SCRIPT")
echo "Submitted array job ${JOB%%;*}."
