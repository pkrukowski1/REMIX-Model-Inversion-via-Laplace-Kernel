#!/bin/bash
#SBATCH --job-name=backbones_5task
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-2
#SBATCH --output=/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation/logs/%x_%A_%a.out
#
# PMI (alpha_frob = 0) on CIFAR-100 with 5 tasks of 20 classes, settings of task_cont_cifar100_5_task.sh, seeds 1-3,
# saving the backbone after every task. The final backbones (backbone_4.pkl) are used by
# scripts/submit_heldout_5task.sh. From the resnet32 directory: sbatch scripts/train_backbones_5task.sh

set -eo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
BASE_PATH="${BASE_PATH:-/raid/NFS_SHARE/results/patryk.krukowski/LaplaceKernelInContinualLearning/cov_ablation}"
CONDA_ENV="${CONDA_ENV-laplace_kernel_in_cl}"

IDX="${SLURM_ARRAY_TASK_ID:?Submit with sbatch}"
if (( IDX >= ${#SEEDS[@]} )); then
    echo "Array index $IDX >= number of seeds ${#SEEDS[@]}; nothing to do."
    exit 0
fi
SEED="${SEEDS[$IDX]}"
RUN_PATH="$BASE_PATH/cifar100_5task/pmi/seed_$SEED"
echo "[$IDX/${#SEEDS[@]}] PMI, CIFAR-100, 5 tasks, seed $SEED -> $RUN_PATH"

cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f main_task_contrastive_cl.py ]] || { echo "Submit from the resnet32 directory"; exit 1; }
if [[ -f "$RUN_PATH/backbone_4.pkl" ]]; then
    echo "Already finished: $RUN_PATH/backbone_4.pkl"
    exit 0
fi
rm -rf "$RUN_PATH"
mkdir -p "$RUN_PATH"

if [[ -n "${CONDA_ENV:-}" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

python3 -u main_task_contrastive_cl.py \
    --local_path="$RUN_PATH" --dataset=seq_cifar100 --data_path=/raid/NFS_SHARE/datasets --use_cuda=1 \
    --max_task=-1 --save_ckpt=1 --seed="$SEED" --init_split=0 --tasks=5 \
    --class_order_file=./class_order_cifar100.txt --batch_size=128 --base_lr=0.1 --lr_factor=0.1 \
    --lrs='1e-1,5e-2,0,0,5e-3' --momentum=0.9 --weight_decay=0.0005 --milestones='80,120' \
    --finetuning_epochs=40 --finetuning_lr=0.005 --max_epochs=200 --epochs='20,20,0,0,120' \
    --lambda_ce=0.75 --lambda_hkd=0.15 --lambda_rkd=0.5 --lambda_ft=1.5 --lambda_fkd=0 --ce_mode=local \
    --init_samples=6000 --per_task_samples=5000 --gen_batch_size=4000 --use_unslt=0 --feat_type=cont --act=leaky \
    --save_data=0 --cont_lr=1e-2 --cont_epoch=200 --cont_blocks=2 --cont_step=40 --cont_rslt=0.5 --cont_temp=1.0 \
    --inversion_lr=0.8 --train_steps=50 --tune_steps=160 --tune_lr=0.4 --alpha_pr=0.0 --alpha_rf=0.25 \
    --alpha_frob=0 --rf_factor=20.0 --layer_wise=1 --layer_batch=4000 --boost_factor=1 --search_param=0 \
    --inv_milestones='80,120' --inv_lr_rate=0.5 --inv_warmup=5

[[ -f "$RUN_PATH/backbone_4.pkl" ]] || { echo "Run ended without backbone_4.pkl"; exit 1; }
