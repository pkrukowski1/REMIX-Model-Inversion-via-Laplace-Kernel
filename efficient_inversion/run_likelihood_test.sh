#!/bin/bash
#SBATCH --job-name=ll_test
#SBATCH --qos=batch
#SBATCH --partition=rtx4090_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-1
#SBATCH --output=ll_test_%A_%a.out
# Figures 4 (array task 0, ResNet-34) and 10 (task 1, ViT-B/16) on held-out images.
# From the efficient_inversion directory, with the environment of the original figures active:
#   sbatch run_likelihood_test.sh
# Results: resnet34/ and vit/ get log_likelihood_values_*_test.txt, test_summary_*.txt and the plots
# *_log_likelihood_test.pdf (and .pgf where LaTeX is installed).

set -eo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

DIRS=(resnet34 vit)
cd "${SLURM_SUBMIT_DIR:-$PWD}/${DIRS[${SLURM_ARRAY_TASK_ID:-0}]}"
python3 -u calculate_likelihood_test.py
python3 -u plot_likelihood_test.py
