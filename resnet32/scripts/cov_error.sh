#!/bin/bash
#SBATCH --job-name=cov_error
#SBATCH --qos=normal
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-2
#SBATCH --output=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/logs/%x_%A_%a.out

# Accumulated error of REMIX's merged correlations, task by task (tools/cov_error.py), from the saved backbones
# of the REMIX runs of the covariance ablation (lcm_a0.5, seeds 1-3; one array task per seed). No training.
# From the resnet32 directory, once those runs have finished:
#   sbatch scripts/cov_error.sh
#   python tools/cov_error.py --summarize --out_dir /raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/cov_error
# Every run also measures the transport to the current backbone before each merge, for the grid GRID_SCALES x
# GRID_SHRINKS (default: bn data x 0 0.1 1 10; the summary selects on the first seed). To keep the earlier results,
# write to another directory:
#   OUT_DIR=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/cov_error_transport sbatch scripts/cov_error.sh

set -eo pipefail

read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
RUN_TAG="${RUN_TAG:-lcm_a0.5}"
BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation}"
OUT_DIR="${OUT_DIR:-$BASE_PATH/cov_error}"
TRANSPORT_SCALE="${TRANSPORT_SCALE:-bn}"
GRID_SCALES="${GRID_SCALES-bn data}"
GRID_SHRINKS="${GRID_SHRINKS-0 0.1 1 10}"

IDX="${SLURM_ARRAY_TASK_ID:?Submit with sbatch}"
if (( IDX >= ${#SEEDS[@]} )); then
    echo "Array index $IDX >= number of seeds ${#SEEDS[@]}; nothing to do."
    exit 0
fi
SEED="${SEEDS[$IDX]}"
RUN_DIR="$BASE_PATH/cifar100_10task/$RUN_TAG/seed_$SEED"
echo "[$IDX/${#SEEDS[@]}] $RUN_DIR -> $OUT_DIR/cov_error_seed_$SEED.json"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "  python3 -u tools/cov_error.py --run_dir $RUN_DIR --seed $SEED --out_dir $OUT_DIR --transport_scale $TRANSPORT_SCALE --grid_scales $GRID_SCALES --grid_shrinks $GRID_SHRINKS"
    exit 0
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f tools/cov_error.py ]] || { echo "Submit from the resnet32 directory"; exit 1; }
[[ -f "$RUN_DIR/backbone_9.pkl" ]] || { echo "Missing $RUN_DIR/backbone_9.pkl: that run has not finished"; exit 1; }

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate laplace_kernel_in_cl

python3 -u tools/cov_error.py --run_dir "$RUN_DIR" --seed "$SEED" --out_dir "$OUT_DIR" --transport_scale "$TRANSPORT_SCALE" \
    --grid_scales $GRID_SCALES --grid_shrinks $GRID_SHRINKS
