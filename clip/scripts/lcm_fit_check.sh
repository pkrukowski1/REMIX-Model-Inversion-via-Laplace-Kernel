#!/bin/bash
#SBATCH --job-name=lcm_fit_check
#SBATCH --qos=normal
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=lcm_fit_check_%j.out

# Which model of the CLIP ViT's block inputs captures their correlation best (tools/lcm_fit_check.py): held-out
# likelihood on real images of the first task, no training, one GPU, under an hour. Run from the CLIP code directory:
#   sbatch scripts/lcm_fit_check.sh                                              # CIFAR-100
#   sbatch scripts/lcm_fit_check.sh --config ./configs/codaprompt/cub_inv.yaml --images 450 --heldout 150   # CUB-200
#                                                    (its first task has about 600 training images)
#   sbatch scripts/lcm_fit_check.sh --config ./configs/moe_adapter/domainnet.yaml   # DomainNet (its first 69 classes)
#   sbatch scripts/lcm_fit_check.sh --blocks 1,2,8,14                            # a few blocks, faster
# Log: lcm_fit_check_<job>.out (a table at the end); numbers: lcm_fit_check_<job>.json.

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f main.py ]] || { echo "Submit from the CLIP code directory"; exit 1; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate laplace_kernel_in_cl
python3 -u tools/lcm_fit_check.py --out "lcm_fit_check_${SLURM_JOB_ID:-local}.json" "$@"
