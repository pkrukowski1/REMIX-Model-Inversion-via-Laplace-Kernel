#!/bin/bash
#SBATCH --job-name=nll_scaling
#SBATCH --qos=normal
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-1
#SBATCH --output=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/nll_scaling/logs/%x_%A_%a.out

# Time and memory of the Gaussian NLL term against the feature dimension D (diagonal, LCM scan, dense
# covariance), plus one covariance-fit step: one array task per preset, flat (flattened feature maps, up to
# ResNet-34 layer1) and channel (per-channel / per-token statistics, up to D = 8192). No training.
# From the efficient_inversion directory:
#   mkdir -p /raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/nll_scaling/logs
#   sbatch benchmark_nll_scaling.sh

set -eo pipefail

PRESETS=(flat channel)
PRESET="${PRESETS[${SLURM_ARRAY_TASK_ID:?Submit with sbatch}]}"
OUT_DIR="${OUT_DIR:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/nll_scaling}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f benchmark_nll_scaling.py ]] || { echo "Submit from the efficient_inversion directory"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate laplace_kernel_in_cl

python3 -u benchmark_nll_scaling.py --preset "$PRESET" --fit --out_dir "$OUT_DIR"
